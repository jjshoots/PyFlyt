"""Tests the PyFlyt PettingZoo envs: the PettingZoo API, the configs and the payloads.

Covers:
- every env passes PettingZoo's ``parallel_api_test``, is deterministic under a
  seed, and stays inside its spaces (section 1)
- one config per env: default construction, ``instantiate``, round-trip, and
  rejection of bad fields (section 2)
- typed payloads: the shape and keys of the dumped per-agent info, and the
  parsing of reset options (section 3)
- the fleet: seeded spawn sampling and per-agent domain randomization
  (section 4)
- behaviours the owner ruled on (2026-12-10), one regression test each
  (section 5)
- the shared hooks and sizes of the base: env wind, any rotor count, per-agent
  action spaces, auxiliary sizes and flight modes, powered fixed-wings only
  (section 6)
- the hooks that return config write no task state, R21 (section 7)
"""

from __future__ import annotations

import itertools
import warnings
from typing import get_args

import numpy as np
import pydantic
import pytest
from gymnasium import spaces
from pettingzoo.test import parallel_api_test
from pettingzoo.test.seed_test import check_environment_deterministic_parallel
from pydantic import Field
from tiers import slow_except

from PyFlyt.base import Randomizer, ScaledConfig
from PyFlyt.base.types import FloatArray, FrozenSequence
from PyFlyt.core.vehicles import CameraConfig, DroneConfig, MultirotorConfig
from PyFlyt.core.vehicles.presets import AIRSHIP_DEFAULT, GLIDER, HEX_X, QUADX_CF2X
from PyFlyt.core.wind import ConstantWindConfig
from PyFlyt.env_base import FAILURE_PENALTY
from PyFlyt.env_base.action_bounds import quadx_action_bounds
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.pettingzoo_envs import (
    DogfightEnvInfo,
    MAEnvConfig,
    MAFixedwingDogfightEnv,
    MAFixedwingDogfightEnvConfig,
    MAQuadXFormationEnv,
    MAQuadXFormationEnvConfig,
    MAQuadXHoverEnv,
    MAQuadXHoverEnvConfig,
    MAQuadXPursuitEvasionEnv,
    MAQuadXPursuitEvasionEnvConfig,
    MAQuadXSlungLoadEnv,
    MAQuadXSlungLoadEnvConfig,
    MARelayScoutEnv,
    MARelayScoutEnvConfig,
)
from PyFlyt.pettingzoo_envs.ma_base_env import MAPyFlytBaseEnv, MARenderMode, as_vec3
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_base_env import quadx_action_space

SEED = 42

AnyMAEnv = (
    MAQuadXHoverEnv
    | MAFixedwingDogfightEnv
    | MAQuadXFormationEnv
    | MAQuadXPursuitEvasionEnv
    | MAQuadXSlungLoadEnv
    | MARelayScoutEnv
)

_QUADX_HOVER_CONFIGS: list[MAEnvConfig[DroneConfig]] = [
    MAQuadXHoverEnvConfig(
        angle_representation=angle_representation, sparse_reward=sparse_reward
    )
    for angle_representation, sparse_reward in itertools.product(
        ("euler", "quaternion"), (True, False)
    )
]

_FIXEDWING_DOGFIGHT_CONFIGS: list[MAEnvConfig[DroneConfig]] = [
    MAFixedwingDogfightEnvConfig(
        team_size=team_size,
        assisted_flight=assisted_flight,
        sparse_reward=sparse_reward,
        flatten_observation=flatten_observation,
    )
    for team_size, assisted_flight, sparse_reward, flatten_observation in (
        itertools.product((1, 2, 3), (True, False), (True, False), (True, False))
    )
]

# all env configs
_ALL_ENV_CONFIGS = _QUADX_HOVER_CONFIGS + _FIXEDWING_DOGFIGHT_CONFIGS

# fast tier: the first quadx hover config, plus the first dogfight config for
# the cheaper tests
_HOVER_FAST = {0}
_HOVER_AND_DOGFIGHT_FAST = {0, len(_QUADX_HOVER_CONFIGS)}
# fast tier of the space check: also a non-default dogfight, two per team with
# dense rewards and dict observations
_DOGFIGHT_DICT_OBS = len(_QUADX_HOVER_CONFIGS) + _FIXEDWING_DOGFIGHT_CONFIGS.index(
    MAFixedwingDogfightEnvConfig(
        team_size=2,
        assisted_flight=True,
        sparse_reward=False,
        flatten_observation=False,
    )
)
_SPACE_CHECK_FAST = _HOVER_AND_DOGFIGHT_FAST | {_DOGFIGHT_DICT_OBS}

# the default config, the env class and the per-agent info keys of every env
_BASE_INFO_KEYS = {"out_of_bounds", "env_complete", "collision"}
_ENVS: list[tuple[MAEnvConfig[DroneConfig], type[AnyMAEnv], set[str]]] = [
    (MAQuadXHoverEnvConfig(), MAQuadXHoverEnv, _BASE_INFO_KEYS),
    (
        MAFixedwingDogfightEnvConfig(),
        MAFixedwingDogfightEnv,
        _BASE_INFO_KEYS | {"health", "received_hits", "dead", "team_win"},
    ),
    # the unverified envs (`UNVERIFIED_ENVS`)
    (
        MAQuadXFormationEnvConfig(),
        MAQuadXFormationEnv,
        _BASE_INFO_KEYS | {"centre_distance", "num_targets_reached", "slot_error"},
    ),
    (
        MAQuadXPursuitEvasionEnvConfig(),
        MAQuadXPursuitEvasionEnv,
        _BASE_INFO_KEYS | {"captured", "evader_distance", "opponents_down"},
    ),
    (
        MAQuadXSlungLoadEnvConfig(),
        MAQuadXSlungLoadEnv,
        _BASE_INFO_KEYS | {"distance_to_goal", "payload_collision"},
    ),
    (
        MARelayScoutEnvConfig(),
        MARelayScoutEnv,
        _BASE_INFO_KEYS | {"num_linked_scouts", "num_targets_reached", "team_lost"},
    ),
]
_ENV_INDICES = list(range(len(_ENVS)))

# can be edited depending on gymnasium version
CHECK_ENV_IGNORE_WARNINGS = [
    "Agent's minimum observation space value is -infinity. This is probably too low.",
    "Agent's maximum observation space value is infinity. This is probably too high",
]


def _make_env(config: MAEnvConfig[DroneConfig]) -> AnyMAEnv:
    """Instantiates the env of a config, headless.

    Args:
        config (MAEnvConfig[DroneConfig]): the env config.

    Returns:
        AnyMAEnv: the env.
    """
    env = config.instantiate()
    assert isinstance(env, get_args(AnyMAEnv))
    return env


def _sample_actions(
    env: AnyMAEnv, np_random: np.random.Generator
) -> dict[str, np.ndarray]:
    """Samples one action per live agent from a seeded generator.

    Args:
        env (AnyMAEnv): the env.
        np_random (np.random.Generator): the generator to draw from.

    Returns:
        dict[str, np.ndarray]: the actions, keyed by agent name.
    """
    return {
        agent: np_random.uniform(
            env.action_space(agent).low, env.action_space(agent).high
        )
        for agent in env.agents
    }


def _rollout(env: AnyMAEnv, seed: int, steps: int) -> list[np.ndarray]:
    """Resets under a seed and rolls out seeded actions.

    Args:
        env (AnyMAEnv): the env.
        seed (int): the seed of the reset and of the actions.
        steps (int): the number of agent steps.

    Returns:
        list[np.ndarray]: per call to ``reset`` and ``step``, the flattened
            observations of the live agents followed by their rewards.
    """

    def flatten(observations: dict[str, object]) -> list[np.ndarray]:
        """Flattens the observations of all agents to a list of vectors.

        Args:
            observations (dict[str, object]): observations by agent name.

        Returns:
            list[np.ndarray]: one or more vectors per agent.
        """
        flat: list[np.ndarray] = []
        for observation in observations.values():
            parts = (
                observation.values() if isinstance(observation, dict) else [observation]
            )
            flat.extend(np.asarray(part, dtype=np.float64).ravel() for part in parts)
        return flat

    np_random = np.random.default_rng(seed)
    observations, _ = env.reset(seed=seed)
    trace = [np.concatenate(flatten(dict(observations)))]
    for _ in range(steps):
        if not env.agents:
            break
        observations, rewards, _, _, _ = env.step(_sample_actions(env, np_random))
        trace.append(
            np.concatenate(
                flatten(dict(observations)) + [np.array(list(rewards.values()))]
            )
        )
    return trace


# ===================================================================== #
# 1. the PettingZoo API
# ===================================================================== #


@pytest.mark.parametrize("config", slow_except(_ALL_ENV_CONFIGS, _HOVER_FAST))
def test_parallel_api(config: MAEnvConfig[DroneConfig]) -> None:
    """Check that environment pass the pettingzoo api_test, unpatched."""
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


@pytest.mark.parametrize(
    "config", slow_except(_ALL_ENV_CONFIGS, _HOVER_AND_DOGFIGHT_FAST)
)
def test_seeding(config: MAEnvConfig[DroneConfig]) -> None:
    """Check that two environments execute the same way."""
    env1 = _make_env(config)
    env2 = _make_env(config)
    try:
        check_environment_deterministic_parallel(env1, env2, num_cycles=10000)
    finally:
        env1.close()
        env2.close()


@pytest.mark.parametrize("config", slow_except(_ALL_ENV_CONFIGS, _SPACE_CHECK_FAST))
def test_observation_action_space(config: MAEnvConfig[DroneConfig]) -> None:
    """Tests that the observation returned by the environment throughout the lifecycle is in the observation space."""
    env = _make_env(config)
    try:
        observations, _ = env.reset(seed=SEED)
        for k, v in observations.items():
            assert env.observation_space(k).contains(v)

        np_random = np.random.default_rng(SEED)
        while env.agents:
            actions = _sample_actions(env, np_random)
            observations, *_ = env.step(actions)

            # check actions and observations
            for k, v in actions.items():
                assert env.action_space(k).contains(v)
            for k, v in observations.items():
                assert env.observation_space(k).contains(v)
    finally:
        env.close()


@pytest.mark.parametrize("env_index", _ENV_INDICES)
def test_reseeding_one_env_repeats_the_episode(env_index: int) -> None:
    """A reset under the same seed replays the episode, whatever came before.

    Regression guard: the action buffers used to survive a reset, so the first
    observations of an episode carried the last actions of the previous one.
    """
    env = _make_env(_ENVS[env_index][0])
    try:
        first = _rollout(env, SEED, 12)
        _rollout(env, SEED + 1, 5)
        second = _rollout(env, SEED, 12)
        other = _rollout(env, SEED + 1, 12)
    finally:
        env.close()

    assert len(first) == len(second) == 13
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert all(np.all(np.isfinite(a)) for a in first)
    assert any(not np.array_equal(a, b) for a, b in zip(first, other))


def test_render_modes_is_a_list() -> None:
    """`metadata["render_modes"]` lists the modes; "human" is the only one."""
    for _, env_type, _ in _ENVS:
        assert env_type.metadata["render_modes"] == ["human"]
    assert MAPyFlytBaseEnv.metadata["render_modes"] == ["human"]


def test_invalid_render_mode_is_rejected() -> None:
    """A render mode outside the env's metadata raises at construction."""
    with pytest.raises(ValueError, match="Invalid render mode"):
        # the type admits "human" only, so pyright flags what the runtime rejects
        MAQuadXHoverEnv(render_mode="rgb_array")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="Invalid render mode"):
        MAFixedwingDogfightEnvConfig().instantiate(render_mode="rgb_array")  # pyright: ignore[reportArgumentType]


def test_step_before_reset_is_rejected() -> None:
    """An env that was never reset has no simulation, and says so."""
    env = MAQuadXHoverEnvConfig().instantiate()
    with pytest.raises(RuntimeError, match="call `reset\\(\\)` first"):
        env.step({"uav_0": np.zeros((4,))})
    env.close()


def test_actions_of_finished_agents_are_ignored() -> None:
    """An action for an agent that is done, or unknown to the episode, is dropped."""
    env = MAQuadXHoverEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        env.agents = ["uav_0", "uav_1"]
        action = np.array([0.1, 0.2, 0.3, 0.4])
        observations, *_ = env.step({agent: action for agent in env.possible_agents})

        assert set(observations) == {"uav_0", "uav_1"}
        np.testing.assert_array_equal(env.current_actions[:2], [action, action])
        np.testing.assert_array_equal(env.current_actions[2:], 0.0)
    finally:
        env.close()


# ===================================================================== #
# 2. configs
# ===================================================================== #


@pytest.mark.parametrize("env_index", _ENV_INDICES)
def test_default_config_construction(env_index: int) -> None:
    """Without a config an env builds itself from its default config."""
    default, env_type, _ = _ENVS[env_index]
    env = env_type()
    try:
        assert env.config == default
        assert env.config is not default
        assert env.render_mode is None
        assert env.possible_agents == [
            f"uav_{i}" for i in range(env.num_possible_agents)
        ]
        assert env.num_possible_agents >= 2
        assert env.agents == []
    finally:
        env.close()


@pytest.mark.parametrize("env_index", _ENV_INDICES)
def test_config_instantiate(env_index: int) -> None:
    """`config.instantiate()` returns the env of the config, built from it."""
    default, env_type, _ = _ENVS[env_index]
    config = default.replace({"max_duration_seconds": 1.0, "agent_hz": 60})
    env = _make_env(config)
    try:
        assert type(env) is env_type
        assert env.config is config
        assert env.render_mode is None
        assert env.max_steps == 60
        assert env.env_step_ratio == 2

        direct = env_type(config)  # pyright: ignore[reportArgumentType]
        assert direct.observation_space("uav_0") == env.observation_space("uav_0")
        assert direct.action_space("uav_0") == env.action_space("uav_0")
        direct.close()

        observations, _ = env.reset(seed=SEED)
        assert list(observations) == env.possible_agents == env.agents
    finally:
        env.close()


@pytest.mark.parametrize("env_index", _ENV_INDICES)
def test_config_round_trip(env_index: int) -> None:
    """An env config survives a dump and a reload, hash included."""
    default = _ENVS[env_index][0]
    config = default.replace({"agent_hz": 60, "flight_dome_size": 123.0})

    restored = type(default).model_validate(config.model_dump())

    assert type(restored) is type(default)
    assert restored == config
    assert restored.hash == config.hash
    assert restored.hash != default.hash


@pytest.mark.parametrize("env_index", _ENV_INDICES)
def test_config_rejects_an_unknown_field(env_index: int) -> None:
    """A field the config does not declare raises instead of being dropped."""
    with pytest.raises(pydantic.ValidationError, match="render_mode"):
        _ENVS[env_index][0].replace({"render_mode": "human"})


def test_config_rejects_a_lax_bool() -> None:
    """A flag is a strict bool: an int is not coerced."""
    with pytest.raises(pydantic.ValidationError, match="sparse_reward"):
        MAQuadXHoverEnvConfig(sparse_reward=1)  # pyright: ignore[reportArgumentType]
    with pytest.raises(pydantic.ValidationError, match="assisted_flight"):
        MAFixedwingDogfightEnvConfig(assisted_flight=0)  # pyright: ignore[reportArgumentType]


def test_config_rejects_an_agent_hz_that_does_not_divide_control_hz() -> None:
    """The agent rate must roundly divide the vehicle's control rate."""
    with pytest.raises(pydantic.ValidationError, match="`agent_hz` \\(50\\)"):
        MAQuadXHoverEnvConfig(agent_hz=50)
    with pytest.raises(pydantic.ValidationError, match="`agent_hz` \\(50\\)"):
        MAFixedwingDogfightEnvConfig(agent_hz=50)


def test_config_rejects_a_camera_fps() -> None:
    """The env derives the camera rate from `agent_hz`; setting it is an error."""
    with pytest.raises(pydantic.ValidationError, match="camera.fps"):
        MAFixedwingDogfightEnvConfig(camera=CameraConfig(fps=30))


def test_quadx_config_start_poses_set_the_agents() -> None:
    """One agent spawns per start position, each at its own pose."""
    config = MAQuadXHoverEnvConfig(
        start_pos=[(0.0, 0.0, 1.0), (0.0, 2.0, 2.0)],
        start_orn=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)],
    )
    assert config.num_agents == 2

    env = config.instantiate()
    try:
        observations, _ = env.reset(seed=SEED)
        assert list(observations) == ["uav_0", "uav_1"]
        np.testing.assert_array_equal(env.start_pos, config.start_pos)
        for agent_id, drone in enumerate(env.aviary.config.drones):
            assert drone.start_pos == config.start_pos[agent_id]
            assert drone.start_orn_euler == config.start_orn[agent_id]
        # the observation ends with the agent's own hover point
        np.testing.assert_array_equal(observations["uav_1"][-3:], (0.0, 2.0, 2.0))
    finally:
        env.close()


def test_quadx_config_rejects_mismatched_start_poses() -> None:
    """Every start position needs its start orientation, and there must be one."""
    with pytest.raises(pydantic.ValidationError, match="`start_orn` \\(4 entries\\)"):
        MAQuadXHoverEnvConfig(start_pos=[(0.0, 0.0, 1.0), (0.0, 2.0, 1.0)])
    with pytest.raises(pydantic.ValidationError, match="start_pos"):
        MAQuadXHoverEnvConfig(start_pos=[], start_orn=[])
    with pytest.raises(pydantic.ValidationError, match="start_pos"):
        MAQuadXHoverEnvConfig(
            start_pos=[(0.0, 0.0)],  # pyright: ignore[reportArgumentType]
            start_orn=[(0.0, 0.0, 0.0)],
        )


def test_dogfight_config_team_size_sets_the_agents() -> None:
    """Two teams of `team_size` fly; the action widens without flight assistance."""
    config = MAFixedwingDogfightEnvConfig(team_size=3, assisted_flight=False)
    assert config.num_agents == 6

    env = config.instantiate()
    try:
        assert len(env.possible_agents) == 6
        assert env.action_space("uav_0").shape == (6,)
        assert MAFixedwingDogfightEnv().action_space("uav_0").shape == (4,)
    finally:
        env.close()


def test_dogfight_config_rejects_bad_fields() -> None:
    """Inverted spawn ranges, weights outside [0, 1] and quaternions are rejected."""
    with pytest.raises(pydantic.ValidationError, match="spawn_min_radius"):
        MAFixedwingDogfightEnvConfig(spawn_min_radius=60.0, spawn_max_radius=50.0)
    with pytest.raises(pydantic.ValidationError, match="spawn_min_height"):
        MAFixedwingDogfightEnvConfig(spawn_min_height=60.0, spawn_max_height=50.0)
    with pytest.raises(pydantic.ValidationError, match="aggressiveness"):
        MAFixedwingDogfightEnvConfig(aggressiveness=1.5)
    with pytest.raises(pydantic.ValidationError, match="cooperativeness"):
        MAFixedwingDogfightEnvConfig(cooperativeness=-0.1)
    with pytest.raises(pydantic.ValidationError, match="team_size"):
        MAFixedwingDogfightEnvConfig(team_size=0)
    with pytest.raises(pydantic.ValidationError, match="angle_representation"):
        MAFixedwingDogfightEnvConfig(angle_representation="quaternion")


def test_env_rejects_a_config_of_the_wrong_type() -> None:
    """A dict or another env's config raises a TypeError naming the config class."""
    for config in ({"sparse_reward": True}, MAFixedwingDogfightEnvConfig()):
        with pytest.raises(TypeError, match="`config` must be a MAQuadXHoverEnvConfig"):
            MAQuadXHoverEnv(config=config)  # pyright: ignore[reportArgumentType]


def test_env_config_rejects_an_unsupported_flight_mode() -> None:
    """A flight mode the vehicle lacks fails at construction, naming `flight_mode`."""
    with pytest.raises(pydantic.ValidationError, match="`flight_mode`"):
        MAQuadXHoverEnvConfig(flight_mode=42)


def test_render_mode_type_matches_the_runtime_check() -> None:
    """The PettingZoo render mode type admits exactly the modes the env accepts."""
    assert set(get_args(MARenderMode)) == set(MAQuadXHoverEnv.metadata["render_modes"])
    with pytest.raises(ValueError, match="Invalid render mode"):
        MAQuadXHoverEnv(render_mode="rgb_array")  # pyright: ignore[reportArgumentType]


# ===================================================================== #
# 3. typed payloads: per-agent info and reset options
# ===================================================================== #


@pytest.mark.parametrize("env_index", _ENV_INDICES)
def test_info_dump_shape(env_index: int) -> None:
    """`reset` and `step` return one plain info dict per agent, dumped from the model."""
    config, _, info_keys = _ENVS[env_index]
    env = _make_env(config)
    try:
        _, reset_infos = env.reset(seed=SEED)
        actions = _sample_actions(env, np.random.default_rng(SEED))
        _, rewards, terminations, truncations, step_infos = env.step(actions)

        assert list(reset_infos) == list(step_infos) == env.possible_agents
        for agent in env.possible_agents:
            reset_info, step_info = reset_infos[agent], step_infos[agent]
            assert type(reset_info) is dict and type(step_info) is dict
            assert set(reset_info) == set(step_info) == info_keys
            # the model declares every key; a task may measure some at reset
            assert set(env.info_type().to_info()) == info_keys
            assert all(type(v) in (bool, int, float) for v in reset_info.values())
            # each call dumps a new dict: a caller's copy is never mutated later
            assert step_info is not reset_info
            # results cross the boundary as plain Python values
            assert type(rewards[agent]) is float
            assert type(terminations[agent]) is bool
            assert type(truncations[agent]) is bool
            assert all(type(v) in (bool, int, float) for v in step_info.values())
    finally:
        env.close()


@pytest.mark.parametrize("env_index", _ENV_INDICES)
def test_reset_info_is_measured_not_default(env_index: int) -> None:
    """The info of `reset` holds the measures of the settled state, not the defaults.

    The per-agent results hook runs in `step` only; run once more on the reset
    state, it reports the same info as `reset` did.
    """
    env = _make_env(_ENVS[env_index][0])
    try:
        _, reset_infos = env.reset(seed=SEED)
        for agent in env.agents:
            env.compute_term_trunc_reward_by_id(env.agent_name_mapping[agent])
        assert env.dump_infos() == reset_infos
    finally:
        env.close()


def test_info_reports_a_collision() -> None:
    """Without thrust every QuadX drops: `collision` flips and the agent is culled."""
    env = MAQuadXHoverEnvConfig(sparse_reward=True).instantiate()
    try:
        env.reset(seed=SEED)
        rewards, terminations, infos = {}, {}, {}
        for _ in range(200):
            actions = {agent: np.zeros((4,)) for agent in env.agents}
            _, rewards, terminations, _, infos = env.step(actions)
            if any(terminations.values()):
                break
        crashed = [agent for agent, terminated in terminations.items() if terminated]

        assert crashed
        for agent in crashed:
            assert infos[agent] == {
                "out_of_bounds": False,
                "env_complete": False,
                "collision": True,
            }
            assert rewards[agent] == FAILURE_PENALTY
            assert agent not in env.agents
    finally:
        env.close()


def test_dogfight_info_reports_out_of_bounds() -> None:
    """Leaving the flight dome ends the agent with zero health and a fixed penalty."""
    env = MAFixedwingDogfightEnvConfig(flight_dome_size=60.0).instantiate()
    try:
        env.reset(seed=SEED)
        rewards, terminations, infos = {}, {}, {}
        for _ in range(200):
            actions = {agent: np.zeros((4,)) for agent in env.agents}
            _, rewards, terminations, _, infos = env.step(actions)
            if any(terminations.values()):
                break
        out = [agent for agent, info in infos.items() if info["out_of_bounds"]]

        assert out
        for agent in out:
            assert terminations[agent]
            assert infos[agent]["health"] == 0.0
            assert rewards[agent] == -1000.0
    finally:
        env.close()


def test_info_rejects_an_unknown_field() -> None:
    """The info model has a fixed set of fields: a new key cannot be written."""
    info = DogfightEnvInfo()
    assert info.to_info() == {
        "out_of_bounds": False,
        "env_complete": False,
        "collision": False,
        "health": 1.0,
        "received_hits": 0,
        "dead": False,
        "team_win": False,
    }
    with pytest.raises(pydantic.ValidationError, match="crashed"):
        info.crashed = True  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(pydantic.ValidationError, match="dead"):
        info.dead = 1  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("env_index", _ENV_INDICES)
def test_reset_ignores_an_unknown_option(env_index: int) -> None:
    """At the PettingZoo boundary an undeclared reset option is ignored."""
    env = _make_env(_ENVS[env_index][0])
    try:
        # PettingZoo's own `parallel_api_test` probes with this option
        env.reset(seed=SEED, options={"options": 1})
        assert env.agents == env.possible_agents
        env.reset(seed=SEED, options={})
        env.reset(seed=SEED, options=None)
        env.reset(seed=SEED)
    finally:
        env.close()


# ===================================================================== #
# 4. the fleet: spawn sampling and domain randomization
# ===================================================================== #


def test_dogfight_spawn_follows_the_configured_bounds() -> None:
    """Aircraft spawn within the radius bounds and, separately, the height bounds.

    Regression guard: the spawn height used to be drawn from the radius bounds,
    so `spawn_min_height` and `spawn_max_height` had no effect.
    """
    config = MAFixedwingDogfightEnvConfig(
        team_size=3,
        spawn_min_radius=10.0,
        spawn_max_radius=50.0,
        spawn_min_height=100.0,
        spawn_max_height=120.0,
    )
    env = config.instantiate()
    try:
        for seed in range(5):
            env.reset(seed=seed)
            radius = np.linalg.norm(env.start_pos[:, :2], axis=-1)
            height = env.start_pos[:, 2]
            assert np.all((radius >= 10.0) & (radius <= 50.0))
            assert np.all((height >= 100.0) & (height <= 120.0))
            assert len(set(height)) == 6
            for agent_id, drone in enumerate(env.aviary.config.drones):
                np.testing.assert_array_equal(drone.start_pos, env.start_pos[agent_id])
    finally:
        env.close()


def test_dogfight_spawn_is_drawn_from_the_env_generator() -> None:
    """The spawn poses come from the env's one seeded generator."""
    env = MAFixedwingDogfightEnv()
    try:
        env.reset(seed=SEED)
        first_pos, first_orn = env.start_pos.copy(), env.start_orn.copy()
        assert env.aviary.np_random is env.np_random

        # unseeded: keeps drawing from the same generator, so the poses move on
        env.reset()
        assert not np.array_equal(env.start_pos, first_pos)

        env.reset(seed=SEED)
        np.testing.assert_array_equal(env.start_pos, first_pos)
        np.testing.assert_array_equal(env.start_orn, first_orn)

        env.reset(seed=SEED + 1)
        assert not np.array_equal(env.start_pos, first_pos)
    finally:
        env.close()


def test_randomizer_samples_one_vehicle_per_agent() -> None:
    """Each agent flies its own draw of the randomized vehicle, seeded by the reset."""
    randomizer = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.*.thrust_coef": ScaledConfig(low=0.5, high=1.5)},
    )
    env = MAQuadXHoverEnvConfig(vehicle_pool=(randomizer,)).instantiate()
    try:
        env.reset(seed=SEED)
        first = [drone.hash for drone in env.aviary.config.drones]
        env.reset(seed=SEED)
        second = [drone.hash for drone in env.aviary.config.drones]
    finally:
        env.close()

    assert len(set(first)) == 4
    assert first == second


# ===================================================================== #
# 5. behaviours the owner ruled on (2026-12-10)
# ===================================================================== #


def test_dogfight_team_win_needs_every_opponent_down() -> None:
    """One downed opponent out of two does not win the episode for anyone."""
    env = MAFixedwingDogfightEnvConfig(team_size=2).instantiate()
    try:
        env.reset(seed=SEED)
        # agents 0 and 1 are one team, 2 and 3 the other; down agent 2 only
        assert env.team_flag.tolist() == [False, False, True, True]
        env.healths[:] = [1.0, 1.0, 0.0, 1.0]
        env._compute_term_trunc_rew_info()
        assert [info.team_win for info in env.accumulated_infos] == [False] * 4
        assert env.accumulated_terminations.tolist() == [False, False, True, False]
    finally:
        env.close()


def test_dogfight_unassisted_flight_sets_the_raw_actuator_mode() -> None:
    """Without assisted flight the aircraft take raw per-actuator commands."""
    env = MAFixedwingDogfightEnvConfig(assisted_flight=False).instantiate()
    try:
        env.reset(seed=SEED)
        assert env.action_space("uav_0").shape == (6,)
        assert [drone.mode for drone in env.aviary.drones] == [-1] * 4
    finally:
        env.close()


def test_quadx_action_bounds_follow_the_flight_mode() -> None:
    """The bounds come from the shared table: pwm in mode -1, finite in mode 7."""
    pwm_mode = MAQuadXHoverEnvConfig(flight_mode=-1).instantiate()
    position_mode = MAQuadXHoverEnvConfig(flight_mode=7).instantiate()
    try:
        np.testing.assert_array_equal(pwm_mode.action_space("uav_0").low, np.zeros(4))
        # mode 7 is (x, y, yaw, z), bounded by the 10 m dome of the default config
        np.testing.assert_array_equal(
            position_mode.action_space("uav_0").high, [10.0, 10.0, np.pi, 10.0]
        )
    finally:
        pwm_mode.close()
        position_mode.close()


@pytest.mark.parametrize("flight_mode", range(-1, 8))
def test_quadx_action_space_is_finite(flight_mode: int) -> None:
    """Every built-in mode of the QuadX env has a finite action space."""
    env = MAQuadXHoverEnvConfig(flight_mode=flight_mode).instantiate()
    try:
        assert np.isfinite(env.action_space("uav_0").low).all()
        assert np.isfinite(env.action_space("uav_0").high).all()
    finally:
        env.close()


def test_quadx_config_validates_the_action_bounds() -> None:
    """A position mode needs a finite dome; the velocity limit is finite and positive."""
    with pytest.raises(ValueError, match="Set `flight_dome_size`"):
        MAQuadXHoverEnvConfig(flight_mode=7, flight_dome_size=np.inf)
    with pytest.raises(ValueError, match="greater than 0"):
        MAQuadXHoverEnvConfig(max_setpoint_velocity=0.0)
    with pytest.raises(ValueError, match="must be finite"):
        MAQuadXHoverEnvConfig(max_setpoint_velocity=np.inf)


@pytest.mark.parametrize(
    "config, penalty",
    [
        (MAQuadXHoverEnvConfig(), FAILURE_PENALTY),
        (MAFixedwingDogfightEnvConfig(), -1000.0),
    ],
)
def test_failure_step_reward_is_the_failure_penalty(
    config: MAEnvConfig[DroneConfig], penalty: float
) -> None:
    """An agent whose step ends in a crash gets exactly its env's failure penalty.

    The vehicle of `uav_0` is put into the floor, so the agent step ends the
    episode of that agent as a failure. The dogfight keeps its own penalty.
    """
    env = config.instantiate()
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
        )
        actions = {
            agent: np.zeros(env.action_space(agent).shape) for agent in env.agents
        }
        _, rewards, terminations, _, infos = env.step(actions)
        assert terminations["uav_0"]
        assert infos["uav_0"]["collision"]
        assert env.failure_penalty == penalty
        assert rewards["uav_0"] == penalty
    finally:
        env.close()


@pytest.mark.parametrize("env_index", slow_except(_ENV_INDICES, {0, 1}))
def test_episode_truncates_on_the_max_steps_th_step(env_index: int) -> None:
    """An episode that does not end earlier truncates on step `max_steps` exactly.

    The episode lasts `max_duration_seconds` times `agent_hz` agent steps: the
    `max_steps`-th call to ``step`` is the first that truncates, and it
    truncates every agent.
    """
    config = _ENVS[env_index][0]
    env = config.replace({"max_duration_seconds": 3.5 / config.agent_hz}).instantiate()
    try:
        assert env.max_steps == 3
        env.reset(seed=SEED)
        agents = list(env.agents)
        for step in range(1, env.max_steps + 1):
            actions = {
                agent: np.zeros(env.action_space(agent).shape) for agent in env.agents
            }
            _, _, terminations, truncations, _ = env.step(actions)
            assert list(truncations) == agents
            assert not any(terminations.values())
            assert all(truncations.values()) == (step == env.max_steps)
            assert any(truncations.values()) == (step == env.max_steps)
        assert not env.agents
    finally:
        env.close()


def test_dogfight_first_step_carries_no_reward_from_the_reset() -> None:
    """Nothing is accumulated for an agent before its first step."""
    env = MAFixedwingDogfightEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        np.testing.assert_array_equal(
            env.accumulated_rewards, np.zeros(env.num_possible_agents)
        )
    finally:
        env.close()


# ===================================================================== #
# 6. shared hooks and sizes of the base
# ===================================================================== #


class _MixedFleetConfig(MAEnvConfig[MultirotorConfig]):
    """Config of a two-agent test fleet: an airship and a quad."""

    vehicle_pool: FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]] = (
        Field(default=(QUADX_CF2X,), min_length=1, validate_default=True)
    )
    flight_dome_size: float = 10.0

    @property
    def num_agents(self) -> int:
        """Number of agents.

        Returns:
            int: two.
        """
        return 2

    def instantiate(self) -> _MixedFleetEnv:
        """Builds the fleet with the airship and the quad action spaces.

        Returns:
            _MixedFleetEnv: the env.
        """
        return _MixedFleetEnv(_mixed_action_spaces())


class _MixedFleetEnv(MAPyFlytBaseEnv[FloatArray, _MixedFleetConfig, AircraftEnvInfo]):
    """A test fleet: agent 0 flies the airship, agent 1 the quad."""

    def __init__(self, action_spaces: list[spaces.Box]) -> None:
        """Builds the fleet with one action space per agent given.

        Args:
            action_spaces (list[spaces.Box]): the action space of each agent.
        """
        super().__init__(
            config=_MixedFleetConfig(),
            render_mode=None,
            info_type=AircraftEnvInfo,
            action_spaces=action_spaces,
            auxiliary_dims=[6, 4],
            flight_modes=[0, 0],
        )

    def observation_space(self, agent: str) -> spaces.Box:
        """The combined space of the agent.

        Args:
            agent (str): the agent name.

        Returns:
            spaces.Box: the space.
        """
        return self.combined_spaces[self.agent_name_mapping[agent]]

    def spawn_poses(self) -> tuple[FloatArray, FloatArray]:
        """Two vehicles side by side.

        Returns:
            tuple[FloatArray, FloatArray]: positions and orientations.
        """
        return np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 1.0]]), np.zeros((2, 3))

    def sample_drone_config(self, agent_id: int) -> DroneConfig:
        """The airship for agent 0, the quad for agent 1.

        Args:
            agent_id (int): the agent id.

        Returns:
            DroneConfig: the vehicle.
        """
        return AIRSHIP_DEFAULT if agent_id == 0 else self.config.vehicle

    def compute_observation_by_id(self, agent_id: int) -> FloatArray:
        """A zero observation.

        Args:
            agent_id (int): the agent id.

        Returns:
            FloatArray: zeros of the agent's combined size.
        """
        return np.zeros(self.combined_spaces[agent_id].shape)

    def compute_term_trunc_reward_by_id(
        self, agent_id: int
    ) -> tuple[bool, bool, float]:
        """Nothing ends and nothing is rewarded.

        Args:
            agent_id (int): the agent id.

        Returns:
            tuple[bool, bool, float]: no termination, no truncation, zero.
        """
        return False, False, 0.0


def _mixed_action_spaces() -> list[spaces.Box]:
    """The airship mode-0 space and the quad mode-0 space.

    Returns:
        list[spaces.Box]: one action space per agent.
    """
    quad = quadx_action_space(quadx_action_bounds(0, 10.0, 3.0, (), 4))
    return [spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float64), quad]


def test_ma_env_config_wind_reaches_the_aviary() -> None:
    """A fixed `wind` blows on the whole fleet."""
    wind = ConstantWindConfig(velocity=(1.0, 0.0, 0.0))
    env = MAQuadXHoverEnvConfig(wind=wind).instantiate()
    try:
        env.reset(seed=SEED)
        assert env.aviary.config.wind == wind
        assert env.aviary.wind_field is not None
    finally:
        env.close()


def test_ma_env_config_defaults_to_still_air() -> None:
    """With no wind configured, the fleet's simulation has no wind field."""
    env = MAQuadXHoverEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        assert env.aviary.config.wind is None
        assert env.aviary.wind_field is None
    finally:
        env.close()


@pytest.mark.slow
def test_ma_quadx_env_takes_any_multirotor() -> None:
    """A hexacopter fleet has six auxiliary values per agent and passes the API test."""
    config = MAQuadXHoverEnvConfig(
        vehicle_pool=(HEX_X,),
        start_pos=((-1.0, 0.0, 1.0), (1.0, 0.0, 1.0)),
        start_orn=((0.0, 0.0, 0.0),) * 2,
    )
    assert config.auxiliary_dim == 6
    env = config.instantiate()
    try:
        assert env.auxiliary_spaces[0].shape == (6,)
        parallel_api_test(env, num_cycles=50)
    finally:
        env.close()


def test_ma_quadx_mode_minus_one_has_one_pwm_per_rotor() -> None:
    """In flight mode -1, a hexacopter agent commands six rotors."""
    config = MAQuadXHoverEnvConfig(
        vehicle_pool=(HEX_X,),
        flight_mode=-1,
        start_pos=((0.0, 0.0, 1.0),),
        start_orn=((0.0, 0.0, 0.0),),
    )
    env = config.instantiate()
    try:
        observations, _ = env.reset(seed=SEED)
        assert env.action_space("uav_0").shape == (6,)
        assert env.observation_space("uav_0").contains(observations["uav_0"])
        env.step({"uav_0": np.zeros(6)})
    finally:
        env.close()


def test_base_rejects_per_agent_lists_of_the_wrong_length() -> None:
    """Every per-agent sequence must hold one entry per agent."""
    with pytest.raises(ValueError, match="action_spaces"):
        _MixedFleetEnv(_mixed_action_spaces()[:1])


def test_uniform_fleet_keeps_one_action_size() -> None:
    """A uniform fleet has one action size, one flight mode, equal spaces."""
    env = MAQuadXHoverEnvConfig().instantiate()
    try:
        assert env.action_dims == [4] * 4
        assert env.action_dim == 4
        assert env.flight_modes == [0] * 4
        first = env.action_space(env.possible_agents[0])
        assert all(env.action_space(a) == first for a in env.possible_agents)
    finally:
        env.close()


def test_mixed_fleet_takes_one_action_shape_per_agent() -> None:
    """Each agent of a mixed fleet gets exactly its own action size."""
    env = _MixedFleetEnv(_mixed_action_spaces())
    try:
        env.reset(seed=SEED)
        assert env.action_space("uav_0").shape == (3,)
        assert env.action_space("uav_1").shape == (4,)
        env.step({"uav_0": np.full(3, 0.5), "uav_1": np.zeros(4)})
        env.step({"uav_0": np.full(3, 0.5), "uav_1": np.zeros(4)})
        assert env.current_actions.shape == (2, 4)
        assert env.current_actions[0, 3] == 0.0
        assert env.aviary.drones[0].setpoint.shape == (3,)
        assert env.past_action_by_id(0).shape == (3,)
        np.testing.assert_array_equal(env.past_action_by_id(0), np.full(3, 0.5))
    finally:
        env.close()


def test_dogfight_rejects_a_glider() -> None:
    """The dogfight flies powered aircraft only."""
    with pytest.raises(pydantic.ValidationError, match="rotors"):
        MAFixedwingDogfightEnvConfig(vehicle_pool=(GLIDER,))


# ===================================================================== #
# 7. the config hooks are pure (owner ruling R21, 2026-12-11)
# ===================================================================== #


@pytest.mark.parametrize(
    "config", slow_except([config for config, _, _ in _ENVS], [0, 1])
)
def test_config_hooks_write_no_task_state(config: MAEnvConfig[DroneConfig]) -> None:
    """A hook that returns config writes no env attribute and no info field.

    Task state is set in `reset_task`; the hooks only return their value.
    """
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        attributes = dict(vars(env))
        infos = [info.model_dump() for info in env.infos]

        start_pos, start_orn = env.spawn_poses()
        for agent_id in range(env.num_possible_agents):
            vehicle = env.sample_drone_config(agent_id).with_pose(
                start_pos=as_vec3(start_pos[agent_id]),
                start_orn_euler=as_vec3(start_orn[agent_id]),
            )
            env.configure_drone(agent_id, vehicle)
        env.sample_wind_config()

        assert vars(env).keys() == attributes.keys()
        for name, value in attributes.items():
            assert vars(env)[name] is value, name
        assert [info.model_dump() for info in env.infos] == infos
    finally:
        env.close()
