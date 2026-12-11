"""Tests the multi-agent QuadX pursuit-evasion env.

Covers:
- the PettingZoo API: ``parallel_api_test``, seeded determinism, observations
  and actions inside their spaces (section 1)
- the config: round trip, the agent count, rejection of bad fields and of a
  config of the wrong type (section 2)
- the spawn: seeded sampling that follows the config (section 3)
- the game: failure penalty, opponents down, capture, dense reward,
  truncation, info keys, compute-once results (section 4)
- flyability: scripted pursuers capture a hovering evader, and every vehicle
  can hold its spawn height (section 5)
"""

from __future__ import annotations

import warnings

import numpy as np
import pydantic
import pytest
from pettingzoo.test import parallel_api_test
from pettingzoo.test.seed_test import check_environment_deterministic_parallel

from PyFlyt.base.types import FloatArray
from PyFlyt.env_base import FAILURE_PENALTY
from PyFlyt.pettingzoo_envs import MAQuadXHoverEnvConfig
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_pursuit_evasion_env import (
    EVADER_ID,
    MAQuadXPursuitEvasionEnv,
    MAQuadXPursuitEvasionEnvConfig,
)

SEED = 42

# PettingZoo warns about the unbounded observation spaces; nothing else may warn
_KNOWN_WARNINGS = {
    "Agent's minimum observation space value is -infinity. This is probably too low.",
    "Agent's maximum observation space value is infinity. This is probably too high",
}

_INFO_KEYS = {
    "out_of_bounds",
    "env_complete",
    "collision",
    "captured",
    "opponents_down",
    "evader_distance",
}


def _make_env(
    config: None | MAQuadXPursuitEvasionEnvConfig = None,
) -> MAQuadXPursuitEvasionEnv:
    """Builds the env, headless, from a config or the default.

    Args:
        config (None | MAQuadXPursuitEvasionEnvConfig): the config; ``None``
            is the default.

    Returns:
        MAQuadXPursuitEvasionEnv: the env.
    """
    return MAQuadXPursuitEvasionEnv(config)


def _zero_actions(env: MAQuadXPursuitEvasionEnv) -> dict[str, FloatArray]:
    """A zero action for every live agent.

    Args:
        env (MAQuadXPursuitEvasionEnv): the env.

    Returns:
        dict[str, FloatArray]: the actions, keyed by agent name.
    """
    return {agent: np.zeros(env.action_space(agent).shape) for agent in env.agents}


def _hold_height(z: float, target: float) -> float:
    """The clipped P law that holds a height in flight mode 6.

    Args:
        z (float): the height of the vehicle, m.
        target (float): the height to hold, m.

    Returns:
        float: the vertical velocity setpoint, m/s.
    """
    return float(np.clip(1.5 * (target - z), -2.0, 2.0))


def _pure_pursuit_actions(env: MAQuadXPursuitEvasionEnv) -> dict[str, FloatArray]:
    """Pursuers fly at full speed at the evader; the evader holds 2 m.

    Args:
        env (MAQuadXPursuitEvasionEnv): the env.

    Returns:
        dict[str, FloatArray]: the actions, keyed by agent name.
    """
    speed = env.config.max_setpoint_velocity
    evader = env.aviary.state(EVADER_ID)[3]
    actions: dict[str, FloatArray] = {}
    for agent in env.agents:
        agent_id = env.agent_name_mapping[agent]
        if agent_id == EVADER_ID:
            actions[agent] = np.array([0.0, 0.0, 0.0, _hold_height(evader[2], 2.0)])
            continue
        offset = evader - env.aviary.state(agent_id)[3]
        velocity = speed * offset / max(float(np.linalg.norm(offset)), 1e-6)
        actions[agent] = np.array([velocity[0], velocity[1], 0.0, velocity[2]])
    return actions


def _rollout_observations(seed: int, steps: int) -> list[FloatArray]:
    """Observations of a short rollout with seeded random actions.

    Args:
        seed (int): the seed of the env and of the actions.
        steps (int): the number of agent steps.

    Returns:
        list[FloatArray]: every observation of every agent, in order.
    """
    env = _make_env()
    try:
        observations, _ = env.reset(seed=seed)
        trace = [observations[agent] for agent in sorted(observations)]
        np_random = np.random.default_rng(seed)
        for _ in range(steps):
            if not env.agents:
                break
            actions = {
                agent: np_random.uniform(
                    env.action_space(agent).low, env.action_space(agent).high
                )
                for agent in env.agents
            }
            observations, _, _, _, _ = env.step(actions)
            trace.extend(observations[agent] for agent in sorted(observations))
        return trace
    finally:
        env.close()


def _check_spaces(env: MAQuadXPursuitEvasionEnv, max_steps: None | int) -> None:
    """Steps seeded random actions and checks every observation and action.

    Args:
        env (MAQuadXPursuitEvasionEnv): the env.
        max_steps (None | int): the number of agent steps, or ``None`` to run
            until every agent is done.
    """
    observations, _ = env.reset(seed=SEED)
    for agent, observation in observations.items():
        assert env.observation_space(agent).contains(observation)
    np_random = np.random.default_rng(SEED)
    step = 0
    while env.agents and (max_steps is None or step < max_steps):
        actions = {
            agent: np_random.uniform(
                env.action_space(agent).low, env.action_space(agent).high
            )
            for agent in env.agents
        }
        for agent, action in actions.items():
            assert env.action_space(agent).contains(action)
        observations, _, _, _, _ = env.step(actions)
        for agent, observation in observations.items():
            assert env.observation_space(agent).contains(observation)
        step += 1


# ===================================================================== #
# 1. the PettingZoo API
# ===================================================================== #


def test_parallel_api() -> None:
    """The env passes PettingZoo's ``parallel_api_test`` with no new warning."""
    env = _make_env()
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            parallel_api_test(env, num_cycles=1000)
        for warning_message in caught_warnings:
            assert isinstance(warning_message.message, Warning)
            if warning_message.message.args[0] not in _KNOWN_WARNINGS:
                raise AssertionError(f"Unexpected warning: {warning_message.message}")
    finally:
        env.close()


def test_seeding() -> None:
    """Two envs under one seed execute the same way."""
    env1 = _make_env()
    env2 = _make_env()
    try:
        check_environment_deterministic_parallel(env1, env2, num_cycles=10000)
    finally:
        env1.close()
        env2.close()


def test_reset_under_a_seed_repeats_the_episode() -> None:
    """A seeded rollout repeats bitwise; another seed gives another episode."""
    first = _rollout_observations(SEED, 12)
    second = _rollout_observations(SEED, 12)
    other = _rollout_observations(SEED + 1, 12)
    assert len(first) == len(second)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[0], other[0])


@pytest.mark.parametrize(
    "angle_representation, size", [("euler", 35), ("quaternion", 36)]
)
def test_observations_stay_in_the_space(angle_representation: str, size: int) -> None:
    """60 agent steps of random actions stay inside the spaces."""
    env = _make_env(
        MAQuadXPursuitEvasionEnvConfig.model_validate(
            {"angle_representation": angle_representation}
        )
    )
    try:
        assert env.observation_space("uav_0").shape == (size,)
        _check_spaces(env, max_steps=60)
    finally:
        env.close()


def test_full_episode_stays_in_the_space() -> None:
    """A full episode of random actions stays inside the spaces."""
    env = _make_env()
    try:
        _check_spaces(env, max_steps=None)
    finally:
        env.close()


# ===================================================================== #
# 2. the config
# ===================================================================== #


def test_config_round_trip() -> None:
    """The config round-trips through Python and JSON with its hash."""
    config = MAQuadXPursuitEvasionEnvConfig(num_pursuers=3, sparse_reward=True)
    from_json = MAQuadXPursuitEvasionEnvConfig.model_validate_json(
        config.model_dump_json()
    )
    from_python = MAQuadXPursuitEvasionEnvConfig.model_validate(config.model_dump())
    for restored in (from_json, from_python):
        assert type(restored) is MAQuadXPursuitEvasionEnvConfig
        assert restored == config
        assert restored.hash == config.hash


def test_default_config_sets_the_agents() -> None:
    """The default game has 3 agents; `num_pursuers=4` gives 5."""
    env = _make_env()
    try:
        assert env.possible_agents == ["uav_0", "uav_1", "uav_2"]
    finally:
        env.close()
    assert MAQuadXPursuitEvasionEnvConfig(num_pursuers=4).num_agents == 5


def test_config_rejects_bad_fields() -> None:
    """Each invalid field raises a validation error that names it."""
    with pytest.raises(pydantic.ValidationError, match="spawn_min_height"):
        MAQuadXPursuitEvasionEnvConfig(spawn_min_height=3.0, spawn_max_height=2.0)
    with pytest.raises(pydantic.ValidationError, match="capture_radius"):
        MAQuadXPursuitEvasionEnvConfig(capture_radius=3.0)
    with pytest.raises(pydantic.ValidationError, match="flight_dome_size"):
        MAQuadXPursuitEvasionEnvConfig(pursuer_spawn_radius=5.5)
    with pytest.raises(pydantic.ValidationError, match="start_pos"):
        MAQuadXPursuitEvasionEnvConfig.model_validate(
            {"start_pos": ((0.0, 0.0, 1.0),) * 4}
        )
    with pytest.raises(pydantic.ValidationError, match="not_a_field"):
        MAQuadXPursuitEvasionEnvConfig.model_validate({"not_a_field": 1})
    with pytest.raises(pydantic.ValidationError, match="sparse_reward"):
        MAQuadXPursuitEvasionEnvConfig.model_validate({"sparse_reward": 1})


def test_env_rejects_a_config_of_the_wrong_type() -> None:
    """The env raises on the config of another env."""
    with pytest.raises(TypeError, match="MAQuadXPursuitEvasionEnvConfig"):
        MAQuadXPursuitEvasionEnv(
            MAQuadXHoverEnvConfig()  # pyright: ignore[reportArgumentType]
        )


# ===================================================================== #
# 3. the spawn
# ===================================================================== #


def test_spawn_follows_the_config_and_the_generator() -> None:
    """Pursuers on the ring, the evader in the disc, heights in range, seeded."""
    config = MAQuadXPursuitEvasionEnvConfig(num_pursuers=3)
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        first = env.start_pos.copy()
        horizontal = np.linalg.norm(first[:, :2], axis=-1)
        np.testing.assert_allclose(
            horizontal[1:], config.pursuer_spawn_radius, atol=1e-9
        )
        assert horizontal[EVADER_ID] <= config.evader_spawn_radius
        assert np.all(first[:, 2] >= config.spawn_min_height)
        assert np.all(first[:, 2] <= config.spawn_max_height)
        np.testing.assert_array_equal(env.start_orn, np.zeros((4, 3)))

        env.reset(seed=SEED)
        np.testing.assert_array_equal(env.start_pos, first)
        env.reset(seed=SEED + 1)
        assert not np.array_equal(env.start_pos, first)
    finally:
        env.close()


# ===================================================================== #
# 4. the game
# ===================================================================== #


def test_failure_step_reward_is_the_failure_penalty() -> None:
    """An evader in the floor gets exactly the penalty; the pursuers stop."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[EVADER_ID].Id, [0.0, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
        )
        _, rewards, terminations, truncations, infos = env.step(_zero_actions(env))
        assert rewards["uav_0"] == FAILURE_PENALTY
        assert infos["uav_0"]["collision"]
        assert terminations["uav_0"]
        for agent in ("uav_1", "uav_2"):
            assert terminations[agent]
            assert not truncations[agent]
            assert infos[agent]["opponents_down"]
            assert not infos[agent]["captured"]
            assert rewards[agent] != FAILURE_PENALTY
        assert env.agents == []
    finally:
        env.close()


def test_all_pursuers_down_ends_the_evader_episode() -> None:
    """When every pursuer fails, the evader terminates without the penalty."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        for agent_id, x in ((1, 2.0), (2, -2.0)):
            env.aviary.client.resetBasePositionAndOrientation(
                env.aviary.drones[agent_id].Id, [x, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
            )
        _, rewards, terminations, _, infos = env.step(_zero_actions(env))
        for agent in ("uav_1", "uav_2"):
            assert rewards[agent] == FAILURE_PENALTY
            assert infos[agent]["collision"]
        assert terminations["uav_0"]
        assert infos["uav_0"]["opponents_down"]
        assert not infos["uav_0"]["collision"]
        assert rewards["uav_0"] != FAILURE_PENALTY
    finally:
        env.close()


def test_capture_ends_the_game_with_the_capture_rewards() -> None:
    """A pursuer beside the evader ends the game with the sparse capture rewards."""
    config = MAQuadXPursuitEvasionEnvConfig(sparse_reward=True)
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        evader = env.aviary.state(EVADER_ID)[3]
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[1].Id,
            [evader[0] + 0.3, evader[1], evader[2]],
            [0.0, 0.0, 0.0, 1.0],
        )
        _, rewards, terminations, _, infos = env.step(_zero_actions(env))
        for agent in ("uav_0", "uav_1", "uav_2"):
            assert terminations[agent]
            assert infos[agent]["captured"]
            assert not infos[agent]["collision"]
        assert rewards["uav_0"] == -config.capture_reward
        assert rewards["uav_1"] == config.capture_reward
        assert rewards["uav_2"] == config.capture_reward
        assert env.agents == []
    finally:
        env.close()


def test_dense_reward_signs_and_scale() -> None:
    """Pursuers pay their distance to the evader; the evader earns the nearest."""
    config = MAQuadXPursuitEvasionEnvConfig()
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        _, rewards, _, _, infos = env.step(_zero_actions(env))
        scale = config.distance_reward_weight / config.flight_dome_size
        distances = []
        for agent in ("uav_1", "uav_2"):
            distance = infos[agent]["evader_distance"]
            assert distance > config.capture_radius
            distances.append(distance)
            assert rewards[agent] == pytest.approx(-scale * distance)
        assert infos["uav_0"]["evader_distance"] == pytest.approx(min(distances))
        assert rewards["uav_0"] == pytest.approx(scale * min(distances))
    finally:
        env.close()


def test_truncation_at_the_step_limit() -> None:
    """Every agent is truncated, not terminated, after `max_steps` agent steps."""
    env = _make_env(MAQuadXPursuitEvasionEnvConfig(max_duration_seconds=0.5))
    try:
        env.reset(seed=SEED)
        steps = 0
        truncations: dict[str, bool] = {}
        while env.agents:
            _, _, terminations, truncations, _ = env.step(_zero_actions(env))
            steps += 1
            assert not any(terminations.values())
        # the `max_steps`-th step is the last
        assert steps == env.max_steps
        assert all(truncations.values())
        assert len(truncations) == 3
    finally:
        env.close()


def test_info_keys() -> None:
    """Every info key exists from the reset on."""
    env = _make_env()
    try:
        _, infos = env.reset(seed=SEED)
        for info in infos.values():
            assert set(info) == _INFO_KEYS
        _, _, _, _, infos = env.step(_zero_actions(env))
        for info in infos.values():
            assert set(info) == _INFO_KEYS
            assert not info["env_complete"]
    finally:
        env.close()


def test_results_are_computed_once_per_agent_step() -> None:
    """The env computes results once, after the physics loop (R9)."""
    assert MAQuadXPursuitEvasionEnv.results_per_substep is False


# ===================================================================== #
# 5. flyability
# ===================================================================== #


def test_scripted_pursuers_capture_a_hovering_evader() -> None:
    """Pure pursuit captures a hovering evader within 5 s, with no failure."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        infos = {}
        for _ in range(200):
            if not env.agents:
                break
            _, _, _, _, infos = env.step(_pure_pursuit_actions(env))
        assert env.agents == []
        for info in infos.values():
            assert info["captured"]
            assert not info["collision"]
            assert not info["out_of_bounds"]
    finally:
        env.close()


def test_hover_from_spawn_is_flyable() -> None:
    """Every vehicle holds its spawn height for 3 s with a clipped P law."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        targets = env.start_pos[:, 2].copy()
        for _ in range(120):
            actions = {
                agent: np.array(
                    [
                        0.0,
                        0.0,
                        0.0,
                        _hold_height(
                            env.aviary.state(env.agent_name_mapping[agent])[3][2],
                            targets[env.agent_name_mapping[agent]],
                        ),
                    ]
                )
                for agent in env.agents
            }
            _, _, terminations, truncations, _ = env.step(actions)
            assert not any(terminations.values())
            assert not any(truncations.values())
        heights = np.array([state[3][2] for state in env.aviary.all_states])
        np.testing.assert_allclose(heights, targets, atol=0.3)
    finally:
        env.close()
