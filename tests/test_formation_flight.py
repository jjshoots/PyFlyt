"""Tests for the multi-agent QuadX formation flight env, `MAQuadXFormationEnv`.

Covers:
    1. The PettingZoo API, seeding, spaces and the config round-trip.
    2. Config validation and the env's type check.
    3. Failures: a crash and leaving the dome give exactly the failure penalty.
    4. Waypoints: a reached waypoint pays every agent and advances; the last
       one terminates every agent with `env_complete`.
    5. Reward terms: the progress term telescopes, a culled agent gives no
       progress spike, the slot error is relative to the live centre, and the
       sparse reward has no dense term.
    6. Info keys, and a scripted policy that completes the task.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test
from pettingzoo.test.seed_test import check_environment_deterministic_parallel
from pydantic import ValidationError

from PyFlyt.base.types import FloatArray
from PyFlyt.env_base.env_config import FAILURE_PENALTY
from PyFlyt.env_base.utils.waypoint_handler import WaypointHandlerConfig
from PyFlyt.pettingzoo_envs import MAQuadXHoverEnvConfig
from PyFlyt.pettingzoo_envs.ma_base_env import AgentInfos
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_formation_env import (
    MAQuadXFormationEnv,
    MAQuadXFormationEnvConfig,
)

SEED = 42

# can be edited depending on gymnasium version
CHECK_ENV_IGNORE_WARNINGS = [
    "Agent's minimum observation space value is -infinity. This is probably too low.",
    "Agent's maximum observation space value is infinity. This is probably too high",
]

INFO_KEYS = {
    "out_of_bounds",
    "env_complete",
    "collision",
    "num_targets_reached",
    "slot_error",
    "centre_distance",
}

THREE_AGENTS = ((-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (0.0, 1.0, 1.0))


def _make_env(config: MAQuadXFormationEnvConfig) -> MAQuadXFormationEnv:
    """Instantiates the env of a config, headless.

    Args:
        config (MAQuadXFormationEnvConfig): the env config.

    Returns:
        MAQuadXFormationEnv: the env.
    """
    return config.instantiate()


def _hold_slots(env: MAQuadXFormationEnv, centre: FloatArray) -> dict[str, FloatArray]:
    """Flight mode 7 actions that put each live agent at its slot around a centre.

    Args:
        env (MAQuadXFormationEnv): the env, in flight mode 7.
        centre (FloatArray): (3,) the commanded formation centre.

    Returns:
        dict[str, FloatArray]: the `x, y, yaw, z` action of every live agent.
    """
    actions: dict[str, FloatArray] = {}
    for agent in env.agents:
        slot = centre + env.slot_offsets[env.agent_name_mapping[agent]]
        actions[agent] = np.array([slot[0], slot[1], 0.0, slot[2]])
    return actions


def _place_formation(env: MAQuadXFormationEnv, centre: FloatArray) -> None:
    """Teleports each live vehicle to its slot around a centre, then measures.

    Args:
        env (MAQuadXFormationEnv): the env, after a reset.
        centre (FloatArray): (3,) the formation centre.
    """
    for agent in env.agents:
        agent_id = env.agent_name_mapping[agent]
        drone = env.aviary.drones[agent_id]
        env.aviary.client.resetBasePositionAndOrientation(
            drone.Id, centre + env.slot_offsets[agent_id], [0.0, 0.0, 0.0, 1.0]
        )
        drone.update_state()
    env.update_states()


def _zero_actions(env: MAQuadXFormationEnv) -> dict[str, FloatArray]:
    """A zero action for every live agent.

    Args:
        env (MAQuadXFormationEnv): the env.

    Returns:
        dict[str, FloatArray]: the actions.
    """
    return {agent: np.zeros(env.action_space(agent).shape) for agent in env.agents}


def _random_actions(
    env: MAQuadXFormationEnv, rng: np.random.Generator
) -> dict[str, FloatArray]:
    """A uniform random action in the action space of every live agent.

    Args:
        env (MAQuadXFormationEnv): the env.
        rng (np.random.Generator): the generator to draw from.

    Returns:
        dict[str, FloatArray]: the actions.
    """
    actions: dict[str, FloatArray] = {}
    for agent in env.agents:
        space = env.action_space(agent)
        actions[agent] = rng.uniform(space.low, space.high)
    return actions


# ===================================================================== #
# 1. the PettingZoo API, seeding, spaces, round-trip
# ===================================================================== #


def test_parallel_api() -> None:
    """The env passes PettingZoo's `parallel_api_test`, unpatched."""
    env = _make_env(MAQuadXFormationEnvConfig())
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            parallel_api_test(env, num_cycles=1000)

        for warning_message in caught_warnings:
            assert isinstance(warning_message.message, Warning)
            if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
                raise AssertionError(f"Unexpected warning: {warning_message.message}")
    finally:
        env.close()


def test_seeding() -> None:
    """Two envs execute the same way."""
    env1 = _make_env(MAQuadXFormationEnvConfig())
    env2 = _make_env(MAQuadXFormationEnvConfig())
    try:
        check_environment_deterministic_parallel(env1, env2, num_cycles=10000)
    finally:
        env1.close()
        env2.close()


def test_reseeding_repeats_the_episode() -> None:
    """The same seed repeats the waypoints and the observations; another does not."""
    env = _make_env(MAQuadXFormationEnvConfig())
    try:
        runs: list[tuple[FloatArray, list[FloatArray]]] = []
        for _ in range(2):
            observations, _ = env.reset(seed=SEED)
            targets = env.waypoints.targets.copy()
            sequence = [observations["uav_0"]]
            rng = np.random.default_rng(SEED)
            for _ in range(30):
                if "uav_0" not in env.agents:
                    break
                observations, *_ = env.step(_random_actions(env, rng))
                sequence.append(observations["uav_0"])
            runs.append((targets, sequence))

        np.testing.assert_array_equal(runs[0][0], runs[1][0])
        assert len(runs[0][1]) == len(runs[1][1])
        for first, second in zip(runs[0][1], runs[1][1]):
            np.testing.assert_array_equal(first, second)

        env.reset(seed=SEED + 1)
        assert not np.array_equal(env.waypoints.targets, runs[0][0])
    finally:
        env.close()


@pytest.mark.parametrize(
    "angle_representation, size", [("quaternion", 45), ("euler", 44)]
)
def test_observations_stay_in_space(angle_representation: str, size: int) -> None:
    """Every observation and action is in its space until the episode ends."""
    config = MAQuadXFormationEnvConfig.model_validate(
        {"angle_representation": angle_representation}
    )
    env = _make_env(config)
    try:
        rng = np.random.default_rng(SEED)
        observations, _ = env.reset(seed=SEED)
        while env.agents:
            for agent, observation in observations.items():
                assert observation.shape == (size,)
                assert env.observation_space(agent).contains(observation)
            actions = _random_actions(env, rng)
            for agent, action in actions.items():
                assert env.action_space(agent).contains(action)
            observations, *_ = env.step(actions)
    finally:
        env.close()


def test_observation_size_follows_the_agent_count() -> None:
    """Three agents give 13 + 8 + 6 + 2 * 6 = 39 values per observation."""
    config = MAQuadXFormationEnvConfig(
        start_pos=THREE_AGENTS, start_orn=((0.0, 0.0, 0.0),) * 3
    )
    env = _make_env(config)
    try:
        observations, _ = env.reset(seed=SEED)
        assert len(observations) == 3
        for agent, observation in observations.items():
            assert observation.shape == (39,)
            assert env.observation_space(agent).shape == (39,)
    finally:
        env.close()


@pytest.mark.parametrize(
    "config",
    [
        MAQuadXFormationEnvConfig(),
        MAQuadXFormationEnvConfig(
            start_pos=THREE_AGENTS,
            start_orn=((0.0, 0.0, 0.0),) * 3,
            sparse_reward=True,
        ),
    ],
)
def test_config_round_trip(config: MAQuadXFormationEnvConfig) -> None:
    """The config survives a JSON round-trip with its value and its hash."""
    restored = MAQuadXFormationEnvConfig.model_validate_json(config.model_dump_json())
    assert type(restored) is MAQuadXFormationEnvConfig
    assert restored == config
    assert restored.hash == config.hash


def test_default_construction_and_instantiate() -> None:
    """The env builds from no config and from `instantiate` alike."""
    env1 = MAQuadXFormationEnv()
    env2 = MAQuadXFormationEnvConfig().instantiate()
    try:
        assert type(env1) is type(env2) is MAQuadXFormationEnv
        assert env1.metadata["name"] == "ma_quadx_formation_v0"
        assert env1.possible_agents == ["uav_0", "uav_1", "uav_2", "uav_3"]
        assert MAQuadXFormationEnv.results_per_substep is False
        assert env1.config == env2.config
    finally:
        env1.close()
        env2.close()


# ===================================================================== #
# 2. config validation
# ===================================================================== #


@pytest.mark.parametrize(
    "fields, match",
    [
        (
            {"start_pos": ((0.0, 0.0, 1.0),), "start_orn": ((0.0, 0.0, 0.0),)},
            "start_pos",
        ),
        (
            {"waypoints": WaypointHandlerConfig(use_yaw_targets=True, min_height=1.0)},
            "use_yaw_targets",
        ),
        ({"waypoint_dome_size": 9.0}, "waypoint_dome_size"),
        ({"waypoints": WaypointHandlerConfig(min_height=0.2)}, "min_height"),
        ({"bogus": 1}, "bogus"),
        ({"sparse_reward": "yes"}, "sparse_reward"),
        ({"progress_weight": -1.0}, "progress_weight"),
    ],
)
def test_config_rejects_bad_fields(fields: dict[str, object], match: str) -> None:
    """Each bad field raises a `ValidationError` that names it."""
    with pytest.raises(ValidationError, match=match):
        MAQuadXFormationEnvConfig.model_validate(fields)


def test_env_rejects_a_config_of_the_wrong_type() -> None:
    """The env takes only its own config class."""
    with pytest.raises(TypeError, match="MAQuadXFormationEnvConfig"):
        MAQuadXFormationEnv(MAQuadXHoverEnvConfig())  # pyright: ignore[reportArgumentType]


# ===================================================================== #
# 3. failures
# ===================================================================== #


def test_failure_step_reward_is_the_failure_penalty() -> None:
    """A crash ends that agent's step at exactly the failure penalty."""
    env = _make_env(MAQuadXFormationEnvConfig())
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
        )
        _, rewards, terminations, _, infos = env.step(_zero_actions(env))
        assert rewards["uav_0"] == FAILURE_PENALTY
        assert terminations["uav_0"]
        assert infos["uav_0"]["collision"]
        assert "uav_0" not in env.agents
        assert env.agents == ["uav_1", "uav_2", "uav_3"]
        for agent in env.agents:
            assert rewards[agent] != FAILURE_PENALTY
    finally:
        env.close()


def test_leaving_the_dome_is_a_failure() -> None:
    """A vehicle outside the flight dome fails at exactly the failure penalty."""
    env = _make_env(MAQuadXFormationEnvConfig())
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[1].Id, [11.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]
        )
        _, rewards, terminations, _, infos = env.step(_zero_actions(env))
        assert infos["uav_1"]["out_of_bounds"]
        assert terminations["uav_1"]
        assert rewards["uav_1"] == FAILURE_PENALTY
    finally:
        env.close()


def test_contact_in_an_early_control_step_is_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A contact gone before the last control step of the agent step still fails.

    `Aviary.step` clears `contact_array` on every control step, so the env
    latches it; the contact is written only after the first control step.
    """
    env = _make_env(MAQuadXFormationEnvConfig())
    try:
        env.reset(seed=SEED)
        assert env.env_step_ratio > 1
        aviary = env.aviary
        original_step = aviary.step
        calls = [0]

        def step_with_transient_contact() -> None:
            original_step()
            calls[0] += 1
            if calls[0] == 1:
                drone_id = aviary.drones[0].Id
                aviary.contact_array[drone_id, aviary.planeId] = True
                aviary.contact_array[aviary.planeId, drone_id] = True

        monkeypatch.setattr(aviary, "step", step_with_transient_contact)
        _, rewards, terminations, _, infos = env.step(_zero_actions(env))
        assert calls[0] == env.env_step_ratio
        assert infos["uav_0"]["collision"]
        assert terminations["uav_0"]
        assert rewards["uav_0"] == FAILURE_PENALTY
        for agent in env.agents:
            assert not infos[agent]["collision"]
    finally:
        env.close()


# ===================================================================== #
# 4. waypoints
# ===================================================================== #


def test_reaching_a_waypoint_pays_every_agent_and_advances() -> None:
    """The centre at a waypoint pays the bonus to each agent and moves the target on."""
    config = MAQuadXFormationEnvConfig(
        flight_mode=7, slot_error_weight=0.0, progress_weight=0.0
    )
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        target = env.waypoints.targets[0].copy()
        _place_formation(env, target)
        _, rewards, terminations, _, infos = env.step(_hold_slots(env, target))
        for agent in env.possible_agents:
            assert rewards[agent] == config.waypoint_bonus
            assert not terminations[agent]
            assert infos[agent]["num_targets_reached"] == 1
        assert len(env.waypoints.targets) == 3
        assert env.previous_centre_distance == env.centre_distance
    finally:
        env.close()


def test_last_waypoint_terminates_with_env_complete() -> None:
    """The last waypoint terminates every live agent with `env_complete`."""
    config = MAQuadXFormationEnvConfig(
        flight_mode=7,
        waypoints=WaypointHandlerConfig(
            num_targets=1, goal_reach_distance=0.5, min_height=1.0
        ),
    )
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        target = env.waypoints.targets[0].copy()
        _place_formation(env, target)
        _, _, terminations, truncations, infos = env.step(_hold_slots(env, target))
        assert all(terminations.values())
        assert not any(truncations.values())
        assert all(info["env_complete"] for info in infos.values())
        assert env.agents == []
    finally:
        env.close()


# ===================================================================== #
# 5. reward terms
# ===================================================================== #


def test_progress_reward_telescopes() -> None:
    """The summed progress term is the weight times the net change in distance."""
    config = MAQuadXFormationEnvConfig(
        flight_mode=7, slot_error_weight=0.0, waypoint_bonus=0.0
    )
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        start_distance = env.centre_distance
        centre = env.centre.copy()
        total = 0.0
        for _ in range(20):
            _, rewards, *_ = env.step(_hold_slots(env, centre))
            total += rewards["uav_0"]
        assert env.waypoints.num_targets_reached == 0
        assert total == pytest.approx(
            config.progress_weight * (start_distance - env.centre_distance), abs=1e-9
        )
    finally:
        env.close()


def test_culling_an_agent_gives_no_progress_spike() -> None:
    """After a cull the centre is over the live agents and the progress is re-anchored."""
    config = MAQuadXFormationEnvConfig(
        flight_mode=7, slot_error_weight=0.0, waypoint_bonus=0.0
    )
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        centre = env.centre.copy()
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
        )
        env.step(_hold_slots(env, centre))
        assert env.agents == ["uav_1", "uav_2", "uav_3"]
        expected = np.mean(env.positions[1:] - env.slot_offsets[1:], axis=0)
        np.testing.assert_allclose(env.centre, expected, atol=1e-12)
        assert env.previous_centre_distance == env.centre_distance

        _, rewards, *_ = env.step(_hold_slots(env, centre))
        for agent in env.agents:
            assert abs(rewards[agent]) < 0.05
    finally:
        env.close()


def test_slot_error_is_relative_to_the_live_centre() -> None:
    """The slot error does not depend on where the formation is, only on its shape."""
    env = _make_env(MAQuadXFormationEnvConfig())
    try:
        env.reset(seed=SEED)
        centre = np.array([0.7, -1.3, 2.5])
        _place_formation(env, centre)
        assert np.all(env.slot_errors < 1e-9)

        shifted = centre + env.slot_offsets[0] + np.array([0.3, 0.0, 0.0])
        drone = env.aviary.drones[0]
        env.aviary.client.resetBasePositionAndOrientation(
            drone.Id, shifted, [0.0, 0.0, 0.0, 1.0]
        )
        drone.update_state()
        env.update_states()
        assert env.slot_errors[0] == pytest.approx(0.225, abs=1e-6)
        for agent_id in (1, 2, 3):
            assert env.slot_errors[agent_id] == pytest.approx(0.075, abs=1e-6)
    finally:
        env.close()


def test_sparse_reward_has_no_dense_terms() -> None:
    """With `sparse_reward`, holding the slots away from a waypoint earns 0."""
    env = _make_env(MAQuadXFormationEnvConfig(flight_mode=7, sparse_reward=True))
    try:
        env.reset(seed=SEED)
        centre = env.centre.copy()
        for _ in range(10):
            _, rewards, *_ = env.step(_hold_slots(env, centre))
            assert all(reward == 0.0 for reward in rewards.values())
    finally:
        env.close()


# ===================================================================== #
# 6. info keys and a scripted policy
# ===================================================================== #


def test_info_keys_and_unknown_reset_option() -> None:
    """The info has the six keys, measured at reset and after a step; unknown options are ignored."""
    env = _make_env(MAQuadXFormationEnvConfig())
    try:
        _, infos = env.reset(seed=SEED, options={"bogus": 1})
        for info in infos.values():
            assert set(info) == INFO_KEYS
            # measured on the settled fleet, not left at the defaults
            assert info["slot_error"] < 1e-3
            assert info["centre_distance"] == env.centre_distance > 0.0
        *_, infos = env.step(_zero_actions(env))
        for info in infos.values():
            assert set(info) == INFO_KEYS
    finally:
        env.close()


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scripted_formation_flight_completes(seed: int) -> None:
    """A carrot at 1.5 m/s leads the formation through every waypoint, in shape."""
    config = MAQuadXFormationEnvConfig(flight_mode=7)
    env = _make_env(config)
    try:
        env.reset(seed=seed)
        command = env.centre.copy()
        step_size = 1.5 / config.agent_hz
        infos: AgentInfos = {}
        truncated = False
        while env.agents:
            delta = env.waypoints.targets[0] - command
            distance = max(float(np.linalg.norm(delta)), 1e-9)
            command = command + delta * min(1.0, step_size / distance)
            _, _, _, truncations, infos = env.step(_hold_slots(env, command))
            truncated |= any(truncations.values())
            for info in infos.values():
                assert not info["collision"]
                assert not info["out_of_bounds"]
                assert isinstance(info["slot_error"], float)
                assert info["slot_error"] < 0.1
        assert not truncated
        assert len(infos) == 4
        assert all(info["env_complete"] for info in infos.values())
    finally:
        env.close()
