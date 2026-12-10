"""Tests for `PyFlyt/Multirotor-Waypoints-v0`, the waypoints task over a pool of multirotors.

Covers:
    1. The Gymnasium API: ``check_env``, seeded determinism, the frame draw.
    2. The pool: the observation is in its space for every vehicle of the
       pool, the sampled vehicle is randomized, a scripted policy completes
       the task.
    3. Termination and reward: a crash gives exactly the failure penalty,
       also over a reached waypoint; the last waypoint ends the episode by
       termination.
    4. The config: JSON round trip with its hash, and each rejected field.
    5. Reset options, the flatten wrapper, ``rgb_array`` rendering and the
       action bounds of every built-in flight mode.
"""

from __future__ import annotations

import warnings

import numpy as np
import pydantic
import pytest
from gymnasium.error import Error
from gymnasium.utils.env_checker import check_env, data_equivalence
from tiers import slow_except

from PyFlyt.base import Randomizer, ScaledConfig
from PyFlyt.base.types import FloatArray
from PyFlyt.core.vehicles import MultirotorConfig
from PyFlyt.core.vehicles.presets import HEX_X, QUADX_CF2X
from PyFlyt.gym_envs.env_config import FAILURE_PENALTY
from PyFlyt.gym_envs.quadx_envs.multirotor_waypoints_env import (
    MORPHOLOGY_FRAMES,
    MultirotorWaypointsEnv,
    MultirotorWaypointsEnvConfig,
)
from PyFlyt.gym_envs.quadx_envs.quadx_waypoints_env import QuadXWaypointsEnvConfig
from PyFlyt.gym_envs.utils.flatten_waypoint_env import FlattenWaypointEnv
from PyFlyt.gym_envs.utils.waypoint_handler import WaypointHandlerConfig

SEED = 42

ROTOR_COUNTS = [4, 6, 8, 8, 6]
"""The rotor count of each entry of the default pool, in `frame_index` order."""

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
"""The `check_env` warnings that every PyFlyt env raises by design."""


def _make_env(
    config: None | MultirotorWaypointsEnvConfig = None,
) -> MultirotorWaypointsEnv:
    """Builds a headless env from a config.

    Args:
        config (None | MultirotorWaypointsEnvConfig): the config; ``None`` is
            the default config.

    Returns:
        MultirotorWaypointsEnv: the env, not yet reset.
    """
    return MultirotorWaypointsEnv(config)


def _scripted_action(env: MultirotorWaypointsEnv) -> FloatArray:
    """The flight mode 7 setpoint that flies straight to the next waypoint.

    Args:
        env (MultirotorWaypointsEnv): an env with `flight_mode=7`.

    Returns:
        FloatArray: x, y, yaw, z of the next waypoint (yaw 0).
    """
    target = env.waypoints.targets[0]
    return np.array([target[0], target[1], 0.0, target[2]])


# ===================================================================== #
# 1. the Gymnasium API
# ===================================================================== #


@pytest.mark.slow
def test_check_env() -> None:
    """The default config passes Gymnasium's `check_env` (render check skipped)."""
    env = _make_env()
    try:
        with warnings.catch_warnings(record=True) as caught:
            check_env(env, skip_render_check=True)
        for warning_message in caught:
            assert isinstance(warning_message.message, Warning)
            if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
                raise Error(f"Unexpected warning: {warning_message.message}")
    finally:
        env.close()


def test_seeded_determinism() -> None:
    """The same seed gives the same vehicle, the same observations and rewards."""
    env_1 = _make_env()
    env_2 = _make_env()
    try:
        obs_1, info_1 = env_1.reset(seed=SEED)
        obs_2, info_2 = env_2.reset(seed=SEED)
        assert info_1["frame_index"] == info_2["frame_index"]
        assert env_1.aviary.drones[0].config == env_2.aviary.drones[0].config
        assert data_equivalence(obs_1, obs_2)
        assert data_equivalence(info_1, info_2)
        env_1.action_space.seed(SEED)
        for _ in range(50):
            action = env_1.action_space.sample()
            obs_1, reward_1, term_1, trunc_1, info_1 = env_1.step(action)
            obs_2, reward_2, term_2, trunc_2, info_2 = env_2.step(action)
            assert data_equivalence(obs_1, obs_2)
            assert reward_1 == reward_2
            assert term_1 == term_2 and trunc_1 == trunc_2
            assert data_equivalence(info_1, info_2)
            if term_1 or trunc_1:
                break
    finally:
        env_1.close()
        env_2.close()


def test_seed_changes_the_frame() -> None:
    """Over 20 seeds the uniform draw picks at least 3 different vehicles."""
    env = _make_env()
    try:
        seen = {env.reset(seed=seed)[1]["frame_index"] for seed in range(20)}
        assert len(seen) >= 3
        assert seen <= set(range(len(MORPHOLOGY_FRAMES)))
    finally:
        env.close()


# ===================================================================== #
# 2. the pool of vehicles
# ===================================================================== #


@pytest.mark.parametrize("frame_index", slow_except(range(5), [0, 2]))
def test_observation_is_in_space_for_every_frame(frame_index: int) -> None:
    """Every vehicle of the pool gives a (25,) attitude, zero-padded, in the space."""
    env = _make_env()
    try:
        obs, info = env.reset(seed=SEED, options={"frame_index": frame_index})
        assert info["frame_index"] == frame_index
        vehicle = env.aviary.drones[0].config
        assert isinstance(vehicle, MultirotorConfig)
        assert len(vehicle.rotors.rotors) == ROTOR_COUNTS[frame_index]
        for _ in range(10):
            assert obs in env.observation_space
            assert obs["attitude"].shape == (25,)
            padding = 8 - ROTOR_COUNTS[frame_index]
            if padding > 0:
                np.testing.assert_array_equal(
                    obs["attitude"][-padding:], np.zeros(padding)
                )
            obs, _, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.5]))
    finally:
        env.close()


def test_sampled_frame_is_randomized() -> None:
    """The vehicle of an episode is a sample of its `Randomizer`, not the base."""
    frame = Randomizer[MultirotorConfig](
        base=HEX_X,
        rules={"rotors.rotors.*.thrust_coef": ScaledConfig(low=0.5, high=0.6)},
    )
    env = _make_env(MultirotorWaypointsEnvConfig(frames=(frame,)))
    try:
        _, info = env.reset(seed=SEED)
        assert info["frame_index"] == 0
        sampled = env.aviary.drones[0].config
        assert isinstance(sampled, MultirotorConfig)
        base_coef = HEX_X.rotors.rotors[0].thrust_coef
        assert sampled.rotors.rotors[0].thrust_coef < 0.6 * base_coef + 1e-12
        assert sampled.rotors.rotors[0].thrust_coef >= 0.5 * base_coef - 1e-12
    finally:
        env.close()


@pytest.mark.slow
@pytest.mark.parametrize("frame_index", range(5))
def test_scripted_policy_reaches_waypoints(frame_index: int) -> None:
    """A flight mode 7 policy aimed at the next waypoint reaches waypoints on every vehicle."""
    env = _make_env(MultirotorWaypointsEnvConfig(flight_mode=7))
    try:
        reached = 0
        for seed in range(3):
            env.reset(seed=seed, options={"frame_index": frame_index})
            termination, truncation = False, False
            info: dict[str, bool | int | float] = {}
            while not (termination or truncation):
                _, _, termination, truncation, info = env.step(_scripted_action(env))
            reached += int(info["num_targets_reached"])
        assert reached >= 9
    finally:
        env.close()


# ===================================================================== #
# 3. termination and reward
# ===================================================================== #


def test_failure_step_reward_is_the_failure_penalty() -> None:
    """A step that ends in a crash returns exactly the failure penalty."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
        )
        _, reward, termination, _, info = env.step(np.zeros(4))
        assert termination and info["collision"]
        assert env.failure_penalty == FAILURE_PENALTY
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_crash_penalty_survives_a_reached_waypoint() -> None:
    """A crash on top of a waypoint keeps the penalty; the waypoint still counts."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]
        )
        env.waypoints.targets[0] = np.zeros(3)
        _, reward, termination, _, info = env.step(np.zeros(4))
        assert termination and info["collision"]
        assert info["num_targets_reached"] == 1
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_last_waypoint_terminates_as_success() -> None:
    """Reaching the last waypoint terminates (not truncates) with reward 100."""
    config = MultirotorWaypointsEnvConfig(
        waypoints=WaypointHandlerConfig(num_targets=1)
    )
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        env.waypoints.targets[0] = env.aviary.state(0)[-1].copy()
        _, reward, termination, truncation, info = env.step(
            np.array([0.0, 0.0, 0.0, 0.4])
        )
        assert termination and not truncation
        assert info["env_complete"]
        assert not info["collision"] and not info["out_of_bounds"]
        assert info["num_targets_reached"] == 1
        assert reward == 100.0
    finally:
        env.close()


# ===================================================================== #
# 4. the config
# ===================================================================== #


@pytest.mark.parametrize(
    "config",
    [
        MultirotorWaypointsEnvConfig(),
        MultirotorWaypointsEnvConfig(
            frames=(MORPHOLOGY_FRAMES[2],), flight_mode=7, sparse_reward=True
        ),
    ],
    ids=["default", "one_frame"],
)
def test_config_json_round_trip(config: MultirotorWaypointsEnvConfig) -> None:
    """The config survives a JSON round trip with its value and its hash."""
    restored = MultirotorWaypointsEnvConfig.model_validate_json(
        config.model_dump_json()
    )
    assert restored == config
    assert restored.hash == config.hash
    assert type(restored.frames[0].base) is MultirotorConfig


def test_config_defaults() -> None:
    """The default pool is the five presets; the spaces come from the largest."""
    config = MultirotorWaypointsEnvConfig()
    assert config.frames == MORPHOLOGY_FRAMES
    assert [len(f.base.rotors.rotors) for f in config.frames] == ROTOR_COUNTS
    assert config.vehicle == QUADX_CF2X
    assert config.auxiliary_dim == 8
    assert config.max_steps == 600
    assert config.env_step_ratio == 4


def test_config_rejects_empty_frames() -> None:
    """An empty pool is rejected."""
    with pytest.raises(pydantic.ValidationError, match="frames"):
        MultirotorWaypointsEnvConfig(frames=())


def test_config_rejects_mixed_control_hz() -> None:
    """Vehicles with different control rates are rejected."""
    fast = Randomizer[MultirotorConfig](
        base=HEX_X.replace({"control_hz": 240}), rules={}
    )
    with pytest.raises(pydantic.ValidationError, match="control_hz"):
        MultirotorWaypointsEnvConfig(frames=(MORPHOLOGY_FRAMES[0], fast))


@pytest.mark.parametrize("flight_mode", [-1, 8])
def test_config_rejects_flight_mode(flight_mode: int) -> None:
    """Mode -1 (one pwm per rotor) and a mode that is not built in are rejected."""
    with pytest.raises(pydantic.ValidationError, match="flight_mode"):
        MultirotorWaypointsEnvConfig(flight_mode=flight_mode)


def test_config_rejects_a_frame_pose() -> None:
    """A spawn pose on a vehicle of the pool is rejected."""
    posed = Randomizer[MultirotorConfig](
        base=HEX_X.with_pose(start_pos=(1.0, 0.0, 1.0)), rules={}
    )
    with pytest.raises(pydantic.ValidationError, match="start_pos"):
        MultirotorWaypointsEnvConfig(frames=(posed,))


def test_config_rejects_randomizer() -> None:
    """The inherited `randomizer` is not used, so setting it is rejected."""
    with pytest.raises(pydantic.ValidationError, match="randomizer"):
        MultirotorWaypointsEnvConfig(randomizer=MORPHOLOGY_FRAMES[0])


def test_config_rejects_drone_config() -> None:
    """The inherited `drone_config` is not used, so changing it is rejected."""
    with pytest.raises(pydantic.ValidationError, match="drone_config"):
        MultirotorWaypointsEnvConfig(drone_config=HEX_X)


def test_env_rejects_another_config_type() -> None:
    """The env takes only its own config class, not a `QuadXWaypointsEnvConfig`."""
    config: object = QuadXWaypointsEnvConfig()
    with pytest.raises(TypeError, match="MultirotorWaypointsEnvConfig"):
        MultirotorWaypointsEnv(config=config)  # pyright: ignore[reportArgumentType]


# ===================================================================== #
# 5. reset options, wrappers, rendering, action bounds
# ===================================================================== #


def test_reset_rejects_bad_options() -> None:
    """An unknown key, a non-int index and an index outside `frames` raise."""
    env = _make_env()
    try:
        with pytest.raises(pydantic.ValidationError, match="frame_idx"):
            env.reset(seed=SEED, options={"frame_idx": 0})
        with pytest.raises(pydantic.ValidationError, match="frame_index"):
            env.reset(seed=SEED, options={"frame_index": "1"})
        with pytest.raises(ValueError, match="frame_index"):
            env.reset(seed=SEED, options={"frame_index": 5})
    finally:
        env.close()


def test_flatten_env_wraps_it() -> None:
    """`FlattenWaypointEnv` flattens the observation to (25 + 2 * 3,)."""
    env = FlattenWaypointEnv(_make_env(), context_length=2)
    try:
        obs, _ = env.reset(seed=SEED)
        assert obs.shape == (31,)
        assert obs.shape == env.observation_space.shape
    finally:
        env.close()


def test_rgb_array_render() -> None:
    """An `rgb_array` frame of the octorotor is a (height, width, 3) uint8 image."""
    env = MultirotorWaypointsEnvConfig(render_resolution=(32, 48)).instantiate(
        render_mode="rgb_array"
    )
    try:
        env.reset(seed=SEED, options={"frame_index": 2})
        frame = env.render()
        assert frame.dtype == np.uint8
        assert frame.shape == (32, 48, 3)
    finally:
        env.close()


@pytest.mark.parametrize("flight_mode", range(8))
def test_action_space_is_finite_for_every_builtin_mode(flight_mode: int) -> None:
    """Every built-in mode has a finite 4-value action, the same for every vehicle."""
    config = MultirotorWaypointsEnvConfig(flight_mode=flight_mode)
    bounds = config.action_bounds
    assert len(bounds.low) == len(bounds.high) == 4
    assert np.all(np.isfinite(bounds.low)) and np.all(np.isfinite(bounds.high))
