"""Tests the QuadX obstacle avoidance env (``PyFlyt/QuadX-Obstacle-Avoidance-v0``).

Covers:
- the Gymnasium API: ``check_env``, the observation inside its space, seeded
  determinism, a new forest for a new seed, the reset options (section 1)
- the config: JSON round-trip and hash, and rejection of each invalid course
  (section 2)
- the failures, each ending the step at exactly the failure penalty: a pillar,
  the corridor walls, the ceiling; the failure over the goal bonus; the goal
  (section 3)
- the course: pillar gaps, field and corridor clearance; no pillars; the depth
  image and its conversion; the info keys (section 4)
- the registration and the unverified mark, rendering, and a scripted policy
  that reads the simulator state and flies the course (section 5)
"""

from __future__ import annotations

import itertools
import math
import warnings

import gymnasium as gym
import numpy as np
import pydantic
import pytest
from gymnasium.error import Error
from gymnasium.utils.env_checker import check_env, data_equivalence

from PyFlyt.base.types import FloatArray, Vec3
from PyFlyt.core.vehicles import CameraConfig
from PyFlyt.gym_envs.env_config import FAILURE_PENALTY
from PyFlyt.gym_envs.quadx_envs.quadx_obstacle_avoidance_env import (
    QuadXObstacleAvoidanceEnv,
    QuadXObstacleAvoidanceEnvConfig,
    depth_to_normalized,
)

SEED = 42

_SMALL_CAMERA = CameraConfig(use_gimbal=True, resolution=(16, 16))
"""A cheap camera for the tests where the image does not matter."""

CHECK_ENV_IGNORE_WARNINGS = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "For Box action spaces, we recommend using a symmetric and normalized space (range=[-1, 1] or [0, 1]). See https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html for more information.",
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is -infinity. This is probably too high.",
        "A Box observation space minimum value is infinity. This is probably too low.",
        "A Box observation space maximum value is infinity. This is probably too high.",
    ]
]


def _config() -> QuadXObstacleAvoidanceEnvConfig:
    """The default config with a small camera.

    Returns:
        QuadXObstacleAvoidanceEnvConfig: the config.
    """
    return QuadXObstacleAvoidanceEnvConfig(camera=_SMALL_CAMERA)


def _teleport(env: QuadXObstacleAvoidanceEnv, position: Vec3) -> None:
    """Moves the vehicle to `position`, level and with yaw 0.

    Args:
        env (QuadXObstacleAvoidanceEnv): the env, after a reset.
        position (Vec3): the new position.
    """
    env.aviary.client.resetBasePositionAndOrientation(
        env.aviary.drones[0].Id, position, [0.0, 0.0, 0.0, 1.0]
    )


def _check_env(env: gym.Env, request: pytest.FixtureRequest) -> None:
    """Runs Gymnasium's ``check_env`` and fails on any unexpected warning.

    Args:
        env (gym.Env): the env to check.
        request (pytest.FixtureRequest): the test's request, for ``--gui``.
    """
    with warnings.catch_warnings(record=True) as caught_warnings:
        check_env(
            env.unwrapped, skip_render_check=not request.config.getoption("--gui")
        )

    for warning_message in caught_warnings:
        assert isinstance(warning_message.message, Warning)
        if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
            raise Error(f"Unexpected warning: {warning_message.message}")


def _oracle_action(env: QuadXObstacleAvoidanceEnv) -> FloatArray:
    """A mode 6 action that flies to the goal around the pillars.

    It reads the simulator state: an attraction to the goal, plus a push away
    from and around each pillar closer than 1 m, toward the goal's side.

    Args:
        env (QuadXObstacleAvoidanceEnv): the env, flown in mode 6.

    Returns:
        FloatArray: ground-frame `vx, vy, vr, vz`.
    """
    speed, repel_range, repel_gain = 1.0, 1.0, 1.5
    position = env.aviary.state(0)[-1]
    to_goal = env.goal[:2] - position[:2]
    velocity = speed * to_goal / max(float(np.linalg.norm(to_goal)), 1e-6)
    for spec in env.aviary.config.obstacles:
        offset = position[:2] - np.array(spec.position[:2])
        surface = float(np.linalg.norm(offset)) - spec.half_extents[0]
        if surface < repel_range:
            away = offset / np.linalg.norm(offset)
            push = repel_gain * (1.0 / max(surface, 0.05) - 1.0 / repel_range)
            around = np.array([-away[1], away[0]])
            if around @ to_goal < 0.0:
                around = -around
            velocity += push * (away + around)
    norm = float(np.linalg.norm(velocity))
    if norm > speed:
        velocity *= speed / norm
    climb = 2.0 * (env.config.start_pos[2] - position[2])
    return np.array([velocity[0], velocity[1], 0.0, climb])


# ===================================================================== #
# 1. the Gymnasium API
# ===================================================================== #


@pytest.mark.slow
def test_check_env(request: pytest.FixtureRequest) -> None:
    """The env passes Gymnasium's ``check_env`` with no unexpected warning."""
    env = _config().instantiate()
    try:
        _check_env(env, request)
    finally:
        env.close()


def test_observation_is_inside_its_space() -> None:
    """The observation stays inside its space, the depth image in [0, 1]."""
    env = QuadXObstacleAvoidanceEnvConfig().instantiate()
    try:
        env.action_space.seed(SEED)
        obs, _ = env.reset(seed=SEED)
        assert env.observation_space.contains(obs)
        for _ in range(20):
            obs, *_ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
        depth = obs["depth_cam"]
        assert depth.shape == (1, 48, 64)
        assert depth.dtype == np.float32
        assert depth.min() >= 0.0 and depth.max() <= 1.0
    finally:
        env.close()


def test_seeded_episodes_are_identical() -> None:
    """Two envs reset with one seed and given one action sequence agree exactly."""
    envs = [_config().instantiate() for _ in range(2)]
    try:
        bounds = envs[0].config.action_bounds
        actions = np.random.default_rng(SEED).uniform(
            bounds.low, bounds.high, size=(20, 4)
        )
        first = [env.reset(seed=SEED) for env in envs]
        assert data_equivalence(first[0], first[1])
        assert envs[0].aviary.config.obstacles == envs[1].aviary.config.obstacles
        np.testing.assert_array_equal(envs[0].goal, envs[1].goal)
        for action in actions:
            results = [env.step(action) for env in envs]
            assert data_equivalence(results[0], results[1])
    finally:
        for env in envs:
            env.close()


def test_another_seed_samples_another_forest() -> None:
    """Seeds 1 and 2 give different pillars."""
    env = _config().instantiate()
    try:
        env.reset(seed=1)
        forest_1 = env.aviary.config.obstacles
        env.reset(seed=2)
        assert env.aviary.config.obstacles != forest_1
    finally:
        env.close()


def test_reset_rejects_an_unknown_option() -> None:
    """The env takes no reset options; an unknown key raises."""
    env = _config().instantiate()
    try:
        with pytest.raises(pydantic.ValidationError, match="bogus"):
            env.reset(options={"bogus": 1})
    finally:
        env.close()


# ===================================================================== #
# 2. the config
# ===================================================================== #


@pytest.mark.parametrize(
    "config",
    [
        QuadXObstacleAvoidanceEnvConfig(),
        QuadXObstacleAvoidanceEnvConfig(
            camera=CameraConfig(use_gimbal=True, resolution=(24, 32), FOV_degrees=70.0)
        ),
    ],
)
def test_config_round_trips_through_json(
    config: QuadXObstacleAvoidanceEnvConfig,
) -> None:
    """The config survives a JSON round-trip with its value and its hash."""
    restored = QuadXObstacleAvoidanceEnvConfig.model_validate_json(
        config.model_dump_json()
    )
    assert restored == config
    assert restored.hash == config.hash


def test_config_rejects_more_obstacles_than_cells() -> None:
    """More pillars than grid cells is rejected."""
    with pytest.raises(pydantic.ValidationError, match="num_obstacles"):
        QuadXObstacleAvoidanceEnvConfig(num_obstacles=17)


def test_config_rejects_a_cell_too_small_for_the_gap() -> None:
    """A cell that cannot hold a pillar and half the gap on each side is rejected."""
    with pytest.raises(pydantic.ValidationError, match="obstacle_cell_size"):
        QuadXObstacleAvoidanceEnvConfig(obstacle_cell_size=0.9)


def test_config_rejects_a_goal_outside_the_corridor() -> None:
    """A goal region wider than the corridor is rejected."""
    with pytest.raises(pydantic.ValidationError, match="goal_lateral_range"):
        QuadXObstacleAvoidanceEnvConfig(goal_lateral_range=2.8)


def test_config_rejects_a_start_above_the_ceiling() -> None:
    """A spawn height at or above the ceiling is rejected."""
    with pytest.raises(pydantic.ValidationError, match="ceiling_height"):
        QuadXObstacleAvoidanceEnvConfig(start_pos=(0.0, 0.0, 3.5))


def test_config_rejects_a_max_depth_beyond_the_far_plane() -> None:
    """A `max_depth` at or beyond the camera's far plane is rejected."""
    with pytest.raises(pydantic.ValidationError, match="max_depth"):
        QuadXObstacleAvoidanceEnvConfig(max_depth=300.0)


def test_config_rejects_a_dome_smaller_than_the_course() -> None:
    """A flight dome that does not contain the course is rejected."""
    with pytest.raises(pydantic.ValidationError, match="flight_dome_size"):
        QuadXObstacleAvoidanceEnvConfig(flight_dome_size=10.0)


# ===================================================================== #
# 3. failures and the goal
# ===================================================================== #


def test_obstacle_collision_step_reward_is_the_failure_penalty() -> None:
    """Flying into a pillar ends the step at exactly the failure penalty."""
    env = _config().instantiate()
    try:
        env.reset(seed=SEED)
        x, y, _ = env.aviary.config.obstacles[0].position
        _teleport(env, (x, y, env.config.start_pos[2]))
        _, reward, termination, _, info = env.step(np.zeros(4))
        assert reward == FAILURE_PENALTY
        assert termination
        assert info["collision"] and info["obstacle_collision"]
    finally:
        env.close()


def test_failure_overrides_the_goal_bonus() -> None:
    """A pillar touched in the step that reaches the goal still gives the penalty."""
    config = _config().replace(
        {
            "goal_lateral_range": 0.0,
            "goal_reach_distance": 3.0,
            "obstacle_clearance": 1.0,
            "num_obstacles": 20,
        }
    )
    env = config.instantiate()
    try:
        env.reset(seed=SEED)
        nearest = min(
            env.aviary.config.obstacles,
            key=lambda spec: float(np.linalg.norm(env.goal - np.array(spec.position))),
        )
        x, y, _ = nearest.position
        assert math.hypot(x - env.goal[0], y - env.goal[1]) < 2.5
        _teleport(env, (x, y, config.start_pos[2]))
        _, reward, termination, _, info = env.step(np.zeros(4))
        assert info["env_complete"] and info["obstacle_collision"]
        assert termination
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_leaving_the_corridor_is_a_failure() -> None:
    """Crossing a corridor wall ends the step at exactly the failure penalty."""
    env = _config().instantiate()
    try:
        env.reset(seed=SEED)
        _teleport(env, (1.0, env.config.corridor_half_width + 0.5, 1.5))
        _, reward, termination, _, info = env.step(np.zeros(4))
        assert reward == FAILURE_PENALTY
        assert termination and info["out_of_bounds"]
        assert not info["collision"]
    finally:
        env.close()


def test_flying_above_the_ceiling_is_a_failure() -> None:
    """Rising above the ceiling ends the step at exactly the failure penalty."""
    env = _config().instantiate()
    try:
        env.reset(seed=SEED)
        _teleport(env, (1.0, 0.0, env.config.ceiling_height + 0.3))
        _, reward, termination, _, info = env.step(np.zeros(4))
        assert reward == FAILURE_PENALTY
        assert termination and info["out_of_bounds"]
    finally:
        env.close()


def test_reaching_the_goal_completes_the_episode() -> None:
    """Reaching the goal terminates the episode with the goal bonus."""
    env = _config().instantiate()
    try:
        env.reset(seed=SEED)
        goal = env.goal
        _teleport(env, (float(goal[0]), float(goal[1]), float(goal[2])))
        _, reward, termination, truncation, info = env.step(np.zeros(4))
        assert termination and not truncation
        assert info["env_complete"]
        assert reward > 90.0
    finally:
        env.close()


# ===================================================================== #
# 4. the course, the depth image and the info
# ===================================================================== #


def test_forest_respects_gap_clearance_and_corridor() -> None:
    """Over 20 seeds, every pillar keeps its gap, its field and its corridor."""
    config = _config()
    env = config.instantiate()
    radius, gap = config.obstacle_radius, config.min_obstacle_gap
    sx, sy, _ = config.start_pos
    try:
        for seed in range(20):
            env.reset(seed=seed)
            centres = np.array([s.position[:2] for s in env.aviary.config.obstacles])
            assert len(centres) == config.num_obstacles
            for a, b in itertools.combinations(centres, 2):
                assert np.linalg.norm(a - b) - 2.0 * radius >= gap - 1e-9
            assert np.all(centres[:, 0] - radius >= sx + config.obstacle_clearance)
            assert np.all(
                centres[:, 0] + radius
                <= sx + config.goal_distance - config.obstacle_clearance
            )
            wall_clearance = config.corridor_half_width - np.abs(centres[:, 1] - sy)
            assert np.all(wall_clearance - radius >= gap / 2.0 - 1e-9)
    finally:
        env.close()


def test_zero_obstacles_runs_an_episode() -> None:
    """With no pillars the env spawns no obstacle and steps normally."""
    env = _config().replace({"num_obstacles": 0}).instantiate()
    try:
        env.reset(seed=SEED)
        assert env.aviary.obstacle_ids == []
        assert env.aviary.config.obstacles == ()
        for _ in range(10):
            env.step(np.zeros(4))
    finally:
        env.close()


def test_depth_image_measures_the_distance_to_a_pillar() -> None:
    """The centre pixel reads the distance to a pillar 1 m ahead."""
    config = QuadXObstacleAvoidanceEnvConfig(
        num_obstacles=1, camera=CameraConfig(use_gimbal=True, resolution=(15, 15))
    )
    env = config.instantiate()
    try:
        env.reset(seed=SEED)
        x, y, _ = env.aviary.config.obstacles[0].position
        _teleport(env, (x - 1.0, y, config.start_pos[2]))
        obs, *_ = env.step(np.zeros(4))
        expected = (1.0 - config.obstacle_radius) / config.max_depth
        assert obs["depth_cam"][0, 7, 7] == pytest.approx(expected, abs=0.01)
    finally:
        env.close()


def test_depth_to_normalized_saturates() -> None:
    """The far plane maps to 1.0; a 5 m depth maps to 0.5 over 10 m."""
    near, far, depth = 0.1, 255.0, 5.0
    buffer_value = far * (depth - near) / (depth * (far - near))
    buffer = np.array([[1.0, buffer_value]], dtype=np.float32)
    normalized = depth_to_normalized(buffer, max_depth=10.0)
    assert normalized.dtype == np.float32
    assert normalized[0, 0] == 1.0
    assert normalized[0, 1] == pytest.approx(0.5, abs=1e-5)


def test_info_keys_exist_from_reset() -> None:
    """Every info key exists at reset and after a step."""
    keys = {
        "out_of_bounds",
        "env_complete",
        "collision",
        "obstacle_collision",
        "distance_to_goal",
    }
    env = _config().instantiate()
    try:
        _, info = env.reset(seed=SEED)
        assert set(info) == keys
        *_, info = env.step(np.zeros(4))
        assert set(info) == keys
    finally:
        env.close()


# ===================================================================== #
# 5. registration, rendering and a scripted flight
# ===================================================================== #


def test_registered_id_makes_the_env_and_is_unverified() -> None:
    """The registered id makes this env, and the id is marked unverified."""
    from PyFlyt.gym_envs import UNVERIFIED_ENV_IDS

    env_id = "PyFlyt/QuadX-Obstacle-Avoidance-v0"
    env = gym.make(env_id, config=_config())
    try:
        assert isinstance(env.unwrapped, QuadXObstacleAvoidanceEnv)
        assert env_id in UNVERIFIED_ENV_IDS
    finally:
        env.close()


def test_rgb_array_render_is_rgb() -> None:
    """An ``rgb_array`` frame is a (480, 480, 3) uint8 image."""
    env = _config().instantiate(render_mode="rgb_array")
    try:
        env.reset(seed=SEED)
        frame = env.render()
        assert frame.shape == (480, 480, 3)
        assert frame.dtype == np.uint8
    finally:
        env.close()


@pytest.mark.slow
def test_scripted_oracle_reaches_the_goal() -> None:
    """A scripted policy that reads the pillars completes 4 of 5 courses or more."""
    env = _config().replace({"flight_mode": 6}).instantiate()
    completed = 0
    try:
        for seed in range(5):
            env.reset(seed=seed)
            termination, truncation = False, False
            while not (termination or truncation):
                _, _, termination, truncation, _ = env.step(_oracle_action(env))
            completed += env.info.env_complete
    finally:
        env.close()
    assert completed >= 4
