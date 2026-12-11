"""Tests the relay-scout PettingZoo env: an airship relay and quadrotor scouts.

Covers:
- the PettingZoo API, seeded determinism, the spaces and a reseeded replay
  (section 1)
- the config: the default fleet, the JSON round trip, the rejection of bad
  fields and of a config of another env (section 2)
- the roles: one action and observation space per role, the seeded targets,
  and a randomizer that samples the scouts only (section 3)
- failures and the team: a crash gives exactly the failure penalty, and a
  failed relay ends the team (section 4)
- scoring and reward: only a linked scout scores, the last score completes the
  task, the dense term telescopes to the potential, a reset leaves no events,
  and the sparse reward is zero without events (section 5)
- a scripted team completes the default task (section 6)
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pydantic
import pytest
from pettingzoo.test import parallel_api_test
from pettingzoo.test.seed_test import check_environment_deterministic_parallel
from tiers import slow_except

from PyFlyt.base import Randomizer, ScaledConfig
from PyFlyt.base.types import FloatArray
from PyFlyt.core.vehicles import Airship, AirshipConfig, Multirotor
from PyFlyt.core.vehicles.presets import AIRSHIP_DEFAULT, QUADX_CF2X
from PyFlyt.env_base import FAILURE_PENALTY
from PyFlyt.pettingzoo_envs import MAQuadXHoverEnvConfig
from PyFlyt.pettingzoo_envs.mixed_envs.ma_relay_scout_env import (
    RELAY_ID,
    MARelayScoutEnv,
    MARelayScoutEnvConfig,
)

SEED = 42

_CONFIGS: list[MARelayScoutEnvConfig] = [
    MARelayScoutEnvConfig(angle_representation=angle, sparse_reward=sparse)
    for angle in ("quaternion", "euler")
    for sparse in (False, True)
]

CHECK_ENV_IGNORE_WARNINGS = [
    "Agent's minimum observation space value is -infinity. This is probably too low.",
    "Agent's maximum observation space value is infinity. This is probably too high",
]


def _make_env(config: MARelayScoutEnvConfig) -> MARelayScoutEnv:
    """Instantiates the env of a config, headless.

    Args:
        config (MARelayScoutEnvConfig): the env config.

    Returns:
        MARelayScoutEnv: the env.
    """
    return config.instantiate()


def _teleport(env: MARelayScoutEnv, agent_id: int, pos: FloatArray) -> None:
    """Moves the vehicle of an agent to a position, at rest and level.

    Args:
        env (MARelayScoutEnv): the env.
        agent_id (int): the agent id.
        pos (FloatArray): the new (3,) position.
    """
    client = env.aviary.client
    drone_id = env.aviary.drones[agent_id].Id
    client.resetBasePositionAndOrientation(drone_id, pos.tolist(), [0.0, 0.0, 0.0, 1.0])
    client.resetBaseVelocity(drone_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])


def _hold_actions(env: MARelayScoutEnv) -> dict[str, FloatArray]:
    """Actions that hold every vehicle where it is (default scout mode 4).

    Args:
        env (MARelayScoutEnv): the env.

    Returns:
        dict[str, FloatArray]: the actions of the live agents.
    """
    height = env.config.scout_spawn_height
    actions: dict[str, FloatArray] = {}
    for agent in env.agents:
        if env.agent_name_mapping[agent] == RELAY_ID:
            actions[agent] = np.zeros(3)
        else:
            actions[agent] = np.array([0.0, 0.0, 0.0, height])
    return actions


def _scripted_actions(env: MARelayScoutEnv) -> dict[str, FloatArray]:
    """The scripted team: the relay flies to the nearest open target.

    The relay steers to the nearest unscored target and holds its spawn
    height. Scout ``uav_1`` flies to that target once the target is within
    `link_range - 1` m of the relay; otherwise both scouts hold 2 m beside
    the relay. Needs the default scout flight mode 4.

    Args:
        env (MARelayScoutEnv): the env.

    Returns:
        dict[str, FloatArray]: the actions of the live agents.
    """
    cfg = env.config
    states = [env.aviary.state(i) for i in range(env.num_possible_agents)]
    relay_pos = states[RELAY_ID][3]
    relay_yaw = states[RELAY_ID][1][2]
    open_ids = np.flatnonzero(~env.visited)
    if open_ids.size == 0:
        return _hold_actions(env)
    nearest = open_ids[
        np.argmin(np.linalg.norm(env.targets[open_ids, :2] - relay_pos[:2], axis=1))
    ]
    target = env.targets[nearest]

    delta = target[:2] - relay_pos[:2]
    distance = float(np.linalg.norm(delta))
    heading_error = (math.atan2(delta[1], delta[0]) - relay_yaw + math.pi) % (
        2 * math.pi
    ) - math.pi
    forward = float(np.clip(0.08 * distance, 0, 0.3) * max(math.cos(heading_error), 0))
    yaw = float(np.clip(0.8 * heading_error - 0.5 * states[RELAY_ID][0][2], -0.5, 0.5))
    climb = float(
        np.clip(
            0.6 * (cfg.relay_spawn_height - relay_pos[2])
            - 1.0 * states[RELAY_ID][2][2],
            -1,
            1,
        )
    )
    if forward < 0.05:
        forward = max(forward, 0.1 * abs(climb))

    actions: dict[str, FloatArray] = {}
    for agent in env.agents:
        agent_id = env.agent_name_mapping[agent]
        if agent_id == RELAY_ID:
            actions[agent] = np.array([forward, yaw, climb])
            continue
        scout_pos = states[agent_id][3]
        scout_yaw = states[agent_id][1][2]
        in_reach = np.linalg.norm(target - relay_pos) < cfg.link_range - 1.0
        if agent_id == 1 and in_reach:
            goal = target[:2]
        else:
            side = 2.0 if agent_id == 1 else -2.0
            goal = relay_pos[:2] + np.array([0.0, side])
        velocity = goal - scout_pos[:2]
        speed = float(np.linalg.norm(velocity))
        if speed > 0.3:
            velocity = velocity * min(1.0, 2.0 / speed)
        else:
            velocity = velocity * 1.5
        c, s = math.cos(scout_yaw), math.sin(scout_yaw)
        u = c * velocity[0] + s * velocity[1]
        v = -s * velocity[0] + c * velocity[1]
        bound = cfg.max_setpoint_velocity
        actions[agent] = np.array(
            [
                float(np.clip(u, -bound, bound)),
                float(np.clip(v, -bound, bound)),
                float(np.clip(-0.5 * scout_yaw, -math.pi, math.pi)),
                cfg.target_height,
            ]
        )
    return actions


def _rollout(env: MARelayScoutEnv, seed: int, steps: int) -> list[FloatArray]:
    """Resets under a seed and rolls out seeded random actions.

    Args:
        env (MARelayScoutEnv): the env.
        seed (int): the seed of the reset and of the actions.
        steps (int): the number of agent steps.

    Returns:
        list[FloatArray]: per call to ``reset`` and ``step``, the observations
            of the live agents followed by their rewards.
    """
    np_random = np.random.default_rng(seed)
    observations, _ = env.reset(seed=seed)
    trace = [np.concatenate(list(observations.values()))]
    for _ in range(steps):
        if not env.agents:
            break
        actions = {
            agent: np_random.uniform(
                env.action_space(agent).low, env.action_space(agent).high
            )
            for agent in env.agents
        }
        observations, rewards, _, _, _ = env.step(actions)
        trace.append(
            np.concatenate(
                list(observations.values()) + [np.array(list(rewards.values()))]
            )
        )
    return trace


# ===================================================================== #
# 1. the PettingZoo API
# ===================================================================== #


@pytest.mark.parametrize("config", slow_except(_CONFIGS, {0}))
def test_parallel_api(config: MARelayScoutEnvConfig) -> None:
    """The env passes PettingZoo's parallel API test with only the space warnings."""
    env = _make_env(config)
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            parallel_api_test(env, num_cycles=1000)
        for warning_message in caught_warnings:
            assert isinstance(warning_message.message, Warning)
            if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
                raise AssertionError(f"Unexpected warning: {warning_message.message}")
    finally:
        env.close()


@pytest.mark.parametrize("config", slow_except(_CONFIGS, {0}))
def test_seeding(config: MARelayScoutEnvConfig) -> None:
    """Two envs seeded alike run the same episode."""
    env1 = _make_env(config)
    env2 = _make_env(config)
    try:
        check_environment_deterministic_parallel(env1, env2, num_cycles=10000)
    finally:
        env1.close()
        env2.close()


@pytest.mark.slow
def test_observation_action_space() -> None:
    """Every observation and action of a seeded random episode is in its space."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        observations, _ = env.reset(seed=SEED)
        for agent, observation in observations.items():
            assert env.observation_space(agent).contains(observation)
        np_random = np.random.default_rng(SEED)
        while env.agents:
            actions = {
                agent: np_random.uniform(
                    env.action_space(agent).low, env.action_space(agent).high
                )
                for agent in env.agents
            }
            observations, *_ = env.step(actions)
            for agent, action in actions.items():
                assert env.action_space(agent).contains(action)
            for agent, observation in observations.items():
                assert env.observation_space(agent).contains(observation)
    finally:
        env.close()


def test_reseeding_repeats_the_episode() -> None:
    """Seed A, seed B, then seed A again replays the first episode bitwise."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        first = _rollout(env, SEED, 30)
        _rollout(env, SEED + 1, 30)
        third = _rollout(env, SEED, 30)
        assert len(first) == len(third)
        for a, b in zip(first, third):
            np.testing.assert_array_equal(a, b)
    finally:
        env.close()


# ===================================================================== #
# 2. the config
# ===================================================================== #


def test_default_config_builds_one_relay_and_two_scouts() -> None:
    """The default env flies one airship relay and two quadrotor scouts."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        assert env.possible_agents == ["uav_0", "uav_1", "uav_2"]
        assert env.metadata["name"] == "ma_relay_scout_v0"
        env.reset(seed=SEED)
        drones = env.aviary.drones
        assert isinstance(drones[0], Airship)
        assert all(isinstance(drone, Multirotor) for drone in drones[1:])
        assert env.flight_modes == [0, 4, 4]
        assert [drone.mode for drone in drones] == [0, 4, 4]
    finally:
        env.close()


@pytest.mark.parametrize(
    "config",
    [
        MARelayScoutEnvConfig(),
        MARelayScoutEnvConfig(
            num_scouts=3,
            num_targets=6,
            link_range=6.0,
            angle_representation="euler",
            vehicle_pool=(
                Randomizer(
                    base=QUADX_CF2X,
                    rules={"rotors.rotors.*.max_rpm": ScaledConfig(low=0.9, high=1.1)},
                ),
            ),
        ),
    ],
)
def test_config_round_trip(config: MARelayScoutEnvConfig) -> None:
    """The config survives a JSON round trip with its value, hash and classes."""
    restored = MARelayScoutEnvConfig.model_validate_json(config.model_dump_json())
    assert restored == config
    assert restored.hash == config.hash
    assert type(restored.relay_config) is AirshipConfig


_BAD_FIELDS: list[tuple[dict[str, object], str]] = [
    (
        {"relay_config": AIRSHIP_DEFAULT.with_pose(start_pos=(0.0, 0.0, 3.0))},
        "relay_config.start_pos",
    ),
    (
        {"relay_config": AIRSHIP_DEFAULT.replace({"control_hz": 60})},
        "control_hz",
    ),
    ({"target_min_radius": 16.0}, "target_min_radius"),
    ({"target_max_radius": 30.0}, "flight_dome_size"),
    ({"flight_mode": 42}, "flight_mode"),
    ({"num_scouts": 12, "scout_spawn_radius": 0.5}, "scout_spawn_radius"),
]


@pytest.mark.parametrize(("overrides", "match"), _BAD_FIELDS)
def test_config_rejects_bad_fields(overrides: dict[str, object], match: str) -> None:
    """A bad field fails validation with a message that names it."""
    with pytest.raises(pydantic.ValidationError, match=match):
        MARelayScoutEnvConfig().replace(overrides)


def test_env_rejects_a_config_of_the_wrong_type() -> None:
    """The config of another env raises a TypeError at construction."""
    with pytest.raises(TypeError, match="MARelayScoutEnvConfig"):
        MARelayScoutEnv(MAQuadXHoverEnvConfig())  # pyright: ignore[reportArgumentType]


# ===================================================================== #
# 3. the roles
# ===================================================================== #


def test_agents_have_their_role_spaces() -> None:
    """The relay and the scouts have their own action and observation spaces."""
    config = MARelayScoutEnvConfig(
        num_scouts=3, num_targets=5, angle_representation="euler"
    )
    env = _make_env(config)
    try:
        relay_space = env.action_space("uav_0")
        assert relay_space.shape == (3,)
        np.testing.assert_array_equal(relay_space.low, -np.ones(3))
        np.testing.assert_array_equal(relay_space.high, np.ones(3))
        for agent in env.possible_agents[1:]:
            space = env.action_space(agent)
            np.testing.assert_array_equal(space.low, config.action_bounds.low)
            np.testing.assert_array_equal(space.high, config.action_bounds.high)
        assert env.observation_space("uav_0").shape == (12 + 6 + 3 + 15 + 20,)
        assert env.observation_space("uav_1").shape == (
            12 + 4 + 4 + 3 + 3 + 1 + 8 + 20,
        )
        observations, _ = env.reset(seed=SEED)
        for agent, observation in observations.items():
            assert observation.shape == env.observation_space(agent).shape
    finally:
        env.close()


def test_targets_are_drawn_from_the_env_generator() -> None:
    """The same seed draws the same targets, on the configured ring and height."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        env.reset(seed=SEED)
        first = env.targets.copy()
        env.reset(seed=SEED + 1)
        other = env.targets.copy()
        env.reset(seed=SEED)
        np.testing.assert_array_equal(env.targets, first)
        assert not np.array_equal(first, other)
        for targets in (first, other):
            radii = np.linalg.norm(targets[:, :2], axis=1)
            assert np.all((radii >= 5.0) & (radii <= 15.0))
            np.testing.assert_array_equal(targets[:, 2], 1.5)
    finally:
        env.close()


def test_randomizer_samples_scouts_only() -> None:
    """A randomizer changes every scout's vehicle and never the relay."""
    randomizer = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.*.max_rpm": ScaledConfig(low=0.5, high=1.5)},
    )
    config = MARelayScoutEnvConfig(vehicle_pool=(randomizer,))
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        drones = env.aviary.drones
        expected_relay = config.relay_config.with_pose(
            start_pos=(0.0, 0.0, config.relay_spawn_height),
            start_orn_euler=(0.0, 0.0, 0.0),
        )
        assert drones[0].config == expected_relay
        assert drones[1].config != drones[2].config
    finally:
        env.close()


# ===================================================================== #
# 4. failures and the team
# ===================================================================== #


def test_failure_step_reward_is_the_failure_penalty() -> None:
    """A scout that hits the floor gets exactly the failure penalty; the others do not."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        env.reset(seed=SEED)
        _teleport(env, 1, np.array([1.5, 0.0, 0.0]))
        _, rewards, terminations, _, infos = env.step(_hold_actions(env))
        assert rewards["uav_1"] == FAILURE_PENALTY
        assert infos["uav_1"]["collision"]
        assert terminations["uav_1"]
        for agent in ("uav_0", "uav_2"):
            assert rewards[agent] != FAILURE_PENALTY
            assert not terminations[agent]
        assert env.agents == ["uav_0", "uav_2"]
    finally:
        env.close()


def test_relay_failure_ends_the_team() -> None:
    """A relay out of the dome fails, and every scout ends with `team_lost`."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        env.reset(seed=SEED)
        _teleport(env, RELAY_ID, np.array([30.0, 0.0, 4.0]))
        _, rewards, terminations, _, infos = env.step(_hold_actions(env))
        assert rewards["uav_0"] == FAILURE_PENALTY
        assert infos["uav_0"]["out_of_bounds"]
        assert not infos["uav_0"]["team_lost"]
        for agent in ("uav_1", "uav_2"):
            assert terminations[agent]
            assert infos[agent]["team_lost"]
            assert rewards[agent] != FAILURE_PENALTY
        assert env.agents == []
    finally:
        env.close()


# ===================================================================== #
# 5. scoring and reward
# ===================================================================== #


def test_linked_scout_scores_and_unlinked_does_not() -> None:
    """A scout on a target scores it only within `link_range` of the relay."""
    config = MARelayScoutEnvConfig(sparse_reward=True)
    env = _make_env(config)
    try:
        # linked: the relay above the target
        env.reset(seed=SEED)
        target = env.targets[0]
        _teleport(env, RELAY_ID, np.array([target[0], target[1], 4.0]))
        _teleport(env, 1, target.copy())
        _, rewards, _, _, infos = env.step(_hold_actions(env))
        assert all(reward == 100.0 for reward in rewards.values())
        assert all(info["num_targets_reached"] == 1 for info in infos.values())

        # unlinked: the relay more than `link_range` + 1 m from the target
        env.reset(seed=SEED)
        target = env.targets[0]
        direction = target[:2] / np.linalg.norm(target[:2])
        relay_xy = target[:2] - direction * (config.link_range + 2.0)
        _teleport(env, RELAY_ID, np.array([relay_xy[0], relay_xy[1], 4.0]))
        _teleport(env, 1, target.copy())
        _, rewards, _, _, infos = env.step(_hold_actions(env))
        assert np.linalg.norm(env.aviary.state(RELAY_ID)[-1] - target) > (
            config.link_range + 1.0
        )
        assert not env.linked[1]
        assert all(reward == 0.0 for reward in rewards.values())
        assert all(info["num_targets_reached"] == 0 for info in infos.values())
    finally:
        env.close()


def test_scoring_every_target_ends_with_env_complete() -> None:
    """Scoring the last target terminates every agent with `env_complete`."""
    env = _make_env(MARelayScoutEnvConfig(sparse_reward=True, num_targets=1))
    try:
        env.reset(seed=SEED)
        target = env.targets[0]
        _teleport(env, RELAY_ID, np.array([target[0], target[1], 4.0]))
        _teleport(env, 1, target.copy())
        _, rewards, terminations, _, infos = env.step(_hold_actions(env))
        assert all(terminations.values())
        assert all(info["env_complete"] for info in infos.values())
        assert all(reward == 100.0 for reward in rewards.values())
        assert env.agents == []
    finally:
        env.close()


def test_dense_reward_telescopes_to_the_potential() -> None:
    """With no event, the dense rewards sum to the change of the team potential."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        env.reset(seed=SEED)
        before = env.team_potential()
        total = 0.0
        for _ in range(20):
            _, rewards, terminations, _, _ = env.step(_hold_actions(env))
            assert not any(terminations.values())
            total += rewards["uav_0"]
        assert not env.visited.any()
        assert total == pytest.approx(env.team_potential() - before, abs=1e-9)
        assert total != 0.0
    finally:
        env.close()


def test_reset_leaves_no_step_events() -> None:
    """After a reset no event is pending and every scout observes itself linked."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        observations, infos = env.reset(seed=SEED)
        assert env.step_new_visits == 0
        assert not env.step_collided.any()
        assert not env.step_out_of_bounds.any()
        assert not env.visited.any()
        assert env.potential_prev == env.team_potential()
        # the linked flag of a scout follows its attitude, auxiliary state,
        # previous action, relay offset and relay velocity
        linked_index = env.config.attitude_dim + 4 + 4 + 3 + 3
        for agent in ("uav_1", "uav_2"):
            assert observations[agent][linked_index] == 1.0
            assert infos[agent]["num_linked_scouts"] == 2
    finally:
        env.close()


def test_sparse_reward_is_zero_without_events() -> None:
    """With sparse reward, a step with no event gives every agent zero."""
    env = _make_env(MARelayScoutEnvConfig(sparse_reward=True))
    try:
        env.reset(seed=SEED)
        _, rewards, _, _, _ = env.step(_hold_actions(env))
        assert all(reward == 0.0 for reward in rewards.values())
    finally:
        env.close()


# ===================================================================== #
# 6. a scripted team
# ===================================================================== #


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scripted_team_completes_the_default_task(seed: int) -> None:
    """The scripted team scores every target with no failure before truncation."""
    env = _make_env(MARelayScoutEnvConfig())
    try:
        env.reset(seed=seed)
        infos: dict[str, dict[str, bool | int | float]] = {}
        truncations: dict[str, bool] = {}
        while env.agents:
            _, _, _, truncations, infos = env.step(_scripted_actions(env))
        assert not any(truncations.values())
        for info in infos.values():
            assert info["env_complete"]
            assert not info["collision"]
            assert not info["out_of_bounds"]
    finally:
        env.close()
