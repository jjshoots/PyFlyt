"""Tests the rope tether handler and the multi-agent QuadX slung-load env.

Covers:
- `TetherHandlerConfig`: round-trip, rejection of bad fields (section 1)
- `TetherHandler`: a non-colliding tether that goes slack, never stretches
  beyond its length, rejects ends too far apart and keeps states finite
  (section 2)
- `MAQuadXSlungLoadEnv`: the PettingZoo API, seeded determinism, spaces,
  config, round-trip and validators (section 3)
- payloads: info keys and the `goal` reset option (section 4)
- reward and end: team failures at exactly the failure penalty, failure over
  success, latched contacts, success, the progress term, truncation and a
  scripted carry that reaches the goal (section 5)
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pydantic
import pytest
from pettingzoo.test import parallel_api_test
from pettingzoo.test.seed_test import check_environment_deterministic_parallel

from PyFlyt.base.types import FloatArray
from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.gym_envs import FAILURE_PENALTY
from PyFlyt.gym_envs.utils.tether_handler import TetherHandler, TetherHandlerConfig
from PyFlyt.pz_envs import MAQuadXHoverEnvConfig
from PyFlyt.pz_envs.quadx_envs.ma_quadx_slung_load_env import (
    MAQuadXSlungLoadEnv,
    MAQuadXSlungLoadEnvConfig,
)

SEED = 42

_IGNORED_WARNINGS = (
    "Agent's minimum observation space value is -infinity. This is probably too low.",
    "Agent's maximum observation space value is infinity. This is probably too high",
)

_INFO_KEYS = {
    "out_of_bounds",
    "env_complete",
    "collision",
    "payload_collision",
    "distance_to_goal",
}


def _make_aviary() -> tuple[Aviary, int]:
    """Builds a vehicle holding (0, 0, 2) in mode 7 and a free 10 g sphere below it.

    Returns:
        tuple[Aviary, int]: the simulation and the body id of the sphere.
    """
    aviary = AviaryConfig(
        drones=[QUADX_CF2X.with_pose(start_pos=(0.0, 0.0, 2.0))], render=False
    ).instantiate(np_random=np.random.default_rng(SEED))
    client = aviary.client
    sphere_id: int = client.createMultiBody(
        baseMass=0.01,
        baseCollisionShapeIndex=client.createCollisionShape(
            client.GEOM_SPHERE, radius=0.02
        ),
        basePosition=(0.0, 0.0, 1.6),
    )
    aviary.set_mode(7)
    aviary.set_setpoint(0, np.array([0.0, 0.0, 0.0, 2.0]))
    return aviary, sphere_id


def _attach(aviary: Aviary, sphere_id: int) -> tuple[TetherHandler, int]:
    """Attaches the sphere to the vehicle with a default tether.

    Args:
        aviary (Aviary): the simulation of `_make_aviary`.
        sphere_id (int): the body id of the sphere.

    Returns:
        tuple[TetherHandler, int]: the handler and the tether's body id.
    """
    tethers = TetherHandlerConfig().instantiate()
    tethers.reset(aviary)
    tether_id = tethers.attach(aviary.drones[0].Id, sphere_id)
    aviary.register_all_new_bodies()
    return tethers, tether_id


def _make_env(
    config: None | MAQuadXSlungLoadEnvConfig = None,
) -> MAQuadXSlungLoadEnv:
    """Builds the env headless.

    Args:
        config (None | MAQuadXSlungLoadEnvConfig): the config; ``None`` is the
            default.

    Returns:
        MAQuadXSlungLoadEnv: the env.
    """
    return (config or MAQuadXSlungLoadEnvConfig()).instantiate()


def _sample_actions(
    env: MAQuadXSlungLoadEnv, rng: np.random.Generator
) -> dict[str, FloatArray]:
    """Draws one uniform action per live agent from a seeded generator.

    Args:
        env (MAQuadXSlungLoadEnv): the env.
        rng (np.random.Generator): the generator.

    Returns:
        dict[str, FloatArray]: the actions, keyed by agent name.
    """
    actions: dict[str, FloatArray] = {}
    for agent in env.agents:
        space = env.action_space(agent)
        actions[agent] = rng.uniform(space.low, space.high)
    return actions


def _carry_actions(env: MAQuadXSlungLoadEnv) -> dict[str, FloatArray]:
    """The scripted mode-6 carry law: each vehicle flies to its slot above the goal.

    Args:
        env (MAQuadXSlungLoadEnv): the env, in flight mode 6.

    Returns:
        dict[str, FloatArray]: the actions, keyed by agent name.
    """
    config = env.config
    starts = np.array(config.start_pos)
    centroid = starts.mean(axis=0)
    drop = centroid[2] - config.payload_start_pos[2]
    actions: dict[str, FloatArray] = {}
    for agent in env.agents:
        i = env.agent_name_mapping[agent]
        target = (
            env.goal
            + (starts[i] - centroid) * np.array([1.0, 1.0, 0.0])
            + np.array([0.0, 0.0, drop])
        )
        error = target - env.aviary.state(i)[3]
        vx, vy = np.clip(1.0 * error[:2] - 0.3 * env.payload_vel[:2], -1.0, 1.0)
        vz = np.clip(1.0 * error[2] + 0.3, -1.0, 1.0)  # bias for the sag of vz
        actions[agent] = np.array([vx, vy, 0.0, vz])
    return actions


def _zero_actions(env: MAQuadXSlungLoadEnv) -> dict[str, FloatArray]:
    """A zero action for every live agent.

    Args:
        env (MAQuadXSlungLoadEnv): the env.

    Returns:
        dict[str, FloatArray]: the actions, keyed by agent name.
    """
    return {agent: np.zeros((4,)) for agent in env.agents}


# ===================================================================== #
# 1. the tether config
# ===================================================================== #


def test_tether_config_round_trip() -> None:
    """A tether config survives a Python and a JSON round-trip with its hash."""
    config = TetherHandlerConfig(length=0.7, mass=0.002, child_offset=(0.0, 0.0, 0.1))
    restored = TetherHandlerConfig.model_validate(config.model_dump())
    assert restored == config
    assert restored.hash == config.hash
    from_json = TetherHandlerConfig.model_validate_json(config.model_dump_json())
    assert from_json == config
    assert from_json.hash == config.hash


def test_tether_config_rejects_bad_fields() -> None:
    """A non-positive length or mass and an unknown field raise."""
    with pytest.raises(pydantic.ValidationError, match="length"):
        TetherHandlerConfig(length=0.0)
    with pytest.raises(pydantic.ValidationError, match="mass"):
        TetherHandlerConfig(mass=-1.0)
    with pytest.raises(pydantic.ValidationError, match="stiffness"):
        TetherHandlerConfig.model_validate({"stiffness": 1.0})


# ===================================================================== #
# 2. the tether handler
# ===================================================================== #


def test_attach_spawns_a_non_colliding_tether() -> None:
    """The tether touches nothing over 1 s, and the handler counts it."""
    aviary, sphere_id = _make_aviary()
    try:
        tethers, tether_id = _attach(aviary, sphere_id)
        assert tethers.num_tethers == 1
        for _ in range(120):
            aviary.step()
            assert not aviary.contact_array[tether_id].any()
    finally:
        aviary.disconnect()


def test_tether_never_stretches_beyond_length() -> None:
    """A sphere on a 0.5 m tether hangs taut and never goes farther than 0.5 m."""
    aviary, sphere_id = _make_aviary()
    try:
        tethers, _ = _attach(aviary, sphere_id)
        length = tethers.config.length
        max_distance = 0.0
        for _ in range(240):
            aviary.step()
            max_distance = max(max_distance, float(tethers.end_distances().max()))
        assert max_distance <= length + 0.01
        sphere_z = aviary.client.getBasePositionAndOrientation(sphere_id)[0][2]
        assert sphere_z < aviary.state(0)[3][2] - 0.45
    finally:
        aviary.disconnect()


def test_tether_goes_slack() -> None:
    """A sphere moved to 0.2 m below the vehicle leaves the tether shorter than its length."""
    aviary, sphere_id = _make_aviary()
    try:
        tethers, _ = _attach(aviary, sphere_id)
        for _ in range(20):
            aviary.step()
        drone_pos = aviary.state(0)[3]
        aviary.client.resetBasePositionAndOrientation(
            sphere_id, drone_pos - np.array([0.0, 0.0, 0.2]), (0.0, 0.0, 0.0, 1.0)
        )
        aviary.step()
        assert tethers.end_distances()[0] < tethers.config.length - 0.1
    finally:
        aviary.disconnect()


def test_attach_rejects_ends_too_far_apart() -> None:
    """Ends 1.0 m apart on a 0.5 m tether raise, naming the length."""
    aviary, sphere_id = _make_aviary()
    try:
        aviary.client.resetBasePositionAndOrientation(
            sphere_id, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)
        )
        tethers = TetherHandlerConfig().instantiate()
        tethers.reset(aviary)
        with pytest.raises(ValueError, match="length"):
            tethers.attach(aviary.drones[0].Id, sphere_id)
        assert tethers.num_tethers == 0
    finally:
        aviary.disconnect()


def test_attach_before_reset_raises() -> None:
    """A handler with no simulation refuses to attach."""
    tethers = TetherHandlerConfig().instantiate()
    with pytest.raises(RuntimeError, match="reset"):
        tethers.attach(0, 1)


def test_states_stay_finite() -> None:
    """Over 2 s with a tether, the vehicle state and its pwm stay finite."""
    aviary, sphere_id = _make_aviary()
    try:
        _attach(aviary, sphere_id)
        for _ in range(240):
            aviary.step()
            assert np.isfinite(aviary.state(0)).all()
            assert np.isfinite(aviary.aux_state(0)).all()
    finally:
        aviary.disconnect()


# ===================================================================== #
# 3. the env: API, determinism, spaces and config
# ===================================================================== #


def _check_parallel_api(config: MAQuadXSlungLoadEnvConfig) -> None:
    """Runs PettingZoo's parallel API test; only the infinity warnings are allowed.

    Args:
        config (MAQuadXSlungLoadEnvConfig): the config to test.
    """
    env = _make_env(config)
    try:
        with warnings.catch_warnings(record=True) as caught:
            parallel_api_test(env, num_cycles=1000)
        for warning in caught:
            assert isinstance(warning.message, Warning)
            if warning.message.args[0] not in _IGNORED_WARNINGS:
                raise AssertionError(f"Unexpected warning: {warning.message}")
    finally:
        env.close()


def test_parallel_api() -> None:
    """The default env passes PettingZoo's parallel API test."""
    _check_parallel_api(MAQuadXSlungLoadEnvConfig())


@pytest.mark.parametrize(
    "config",
    [
        MAQuadXSlungLoadEnvConfig(angle_representation="quaternion"),
        MAQuadXSlungLoadEnvConfig(sparse_reward=True),
        MAQuadXSlungLoadEnvConfig(
            start_pos=tuple(
                (
                    0.3 * math.cos(2.0 * math.pi * k / 3.0),
                    0.3 * math.sin(2.0 * math.pi * k / 3.0),
                    1.5,
                )
                for k in range(3)
            ),
            start_orn=((0.0, 0.0, 0.0),) * 3,
        ),
        MAQuadXSlungLoadEnvConfig(flight_mode=7),
    ],
    ids=["quaternion", "sparse", "three_agents", "mode_7"],
)
def test_parallel_api_variants(config: MAQuadXSlungLoadEnvConfig) -> None:
    """The variant configs pass PettingZoo's parallel API test."""
    _check_parallel_api(config)


def test_seeding_is_deterministic() -> None:
    """Two envs with the same seed run the same way."""
    env1, env2 = _make_env(), _make_env()
    try:
        check_environment_deterministic_parallel(env1, env2, num_cycles=1000)
    finally:
        env1.close()
        env2.close()


def test_same_seed_same_goal_and_trace() -> None:
    """A seed fixes the goal and the trace; another seed gives another goal."""
    env = _make_env()
    try:
        traces: list[list[FloatArray]] = []
        goals: list[FloatArray] = []
        for _ in range(2):
            env.reset(seed=SEED)
            goals.append(env.goal.copy())
            rng = np.random.default_rng(SEED)
            trace: list[FloatArray] = []
            for _ in range(12):
                if not env.agents:
                    break
                observations, rewards, *_ = env.step(_sample_actions(env, rng))
                trace.extend(observations.values())
                trace.append(np.array(list(rewards.values())))
            traces.append(trace)
        np.testing.assert_array_equal(goals[0], goals[1])
        assert len(traces[0]) == len(traces[1])
        for first, second in zip(*traces):
            np.testing.assert_array_equal(first, second)

        env.reset(seed=SEED + 1)
        assert not np.array_equal(env.goal, goals[0])
    finally:
        env.close()


def test_observations_in_space() -> None:
    """Observations stay in the space through one seeded random episode."""
    env = _make_env()
    try:
        observations, _ = env.reset(seed=SEED)
        assert env.observation_space("uav_0").shape == (35,)
        for agent, observation in observations.items():
            assert env.observation_space(agent).contains(observation)
        rng = np.random.default_rng(SEED)
        while env.agents:
            observations, *_ = env.step(_sample_actions(env, rng))
            for agent, observation in observations.items():
                assert env.observation_space(agent).contains(observation)
    finally:
        env.close()


def test_quaternion_observation_size() -> None:
    """A quaternion observation is one value longer."""
    env = _make_env(MAQuadXSlungLoadEnvConfig(angle_representation="quaternion"))
    try:
        observations, _ = env.reset(seed=SEED)
        assert env.observation_space("uav_0").shape == (36,)
        assert observations["uav_0"].shape == (36,)
    finally:
        env.close()


def test_action_space_is_finite() -> None:
    """The default action space is the finite mode-6 space."""
    env = _make_env()
    try:
        space = env.action_space("uav_0")
        assert np.isfinite(space.low).all() and np.isfinite(space.high).all()
        np.testing.assert_allclose(space.low, (-1.0, -1.0, -math.pi, -1.0))
        np.testing.assert_allclose(space.high, (1.0, 1.0, math.pi, 1.0))
    finally:
        env.close()


def test_default_config_construction() -> None:
    """The env builds from no config and from the config's `instantiate`."""
    env = MAQuadXSlungLoadEnv()
    other = MAQuadXSlungLoadEnvConfig().instantiate()
    try:
        assert env.config == MAQuadXSlungLoadEnvConfig()
        assert env.possible_agents == ["uav_0", "uav_1"]
        assert env.render_mode is None
        assert env.metadata["name"] == "ma_quadx_slung_load_v0"
        assert type(other) is MAQuadXSlungLoadEnv
    finally:
        env.close()
        other.close()


def test_config_round_trip() -> None:
    """A changed config survives a Python and a JSON round-trip with its hash."""
    default = MAQuadXSlungLoadEnvConfig()
    config = default.replace(
        {"payload_mass": 0.02, "tether": default.tether.replace({"length": 0.6})}
    )
    restored = MAQuadXSlungLoadEnvConfig.model_validate(config.model_dump())
    from_json = MAQuadXSlungLoadEnvConfig.model_validate_json(config.model_dump_json())
    for copy in (restored, from_json):
        assert copy == config
        assert copy.hash == config.hash
    assert config.hash != default.hash


def test_payload_start_pos() -> None:
    """The payload spawns below the centroid, where the tethers reach."""
    config = MAQuadXSlungLoadEnvConfig()
    x, y, z = config.payload_start_pos
    assert (x, y) == (0.0, 0.0)
    assert z == pytest.approx(1.5 - math.sqrt(0.5**2 - 0.3**2))


def test_config_rejects_unreachable_tether() -> None:
    """A vehicle too far from the centroid for its tether raises."""
    with pytest.raises(pydantic.ValidationError, match="tether.length"):
        MAQuadXSlungLoadEnvConfig(start_pos=((-0.6, 0.0, 1.5), (0.6, 0.0, 1.5)))


def test_config_rejects_payload_below_floor() -> None:
    """Vehicles so low that the payload spawns in the floor raise."""
    with pytest.raises(pydantic.ValidationError, match="payload_radius"):
        MAQuadXSlungLoadEnvConfig(start_pos=((-0.3, 0.0, 0.3), (0.3, 0.0, 0.3)))


def test_config_rejects_bad_goal_region() -> None:
    """An empty, out-of-dome or underground goal region raises."""
    with pytest.raises(pydantic.ValidationError, match="goal_min_distance"):
        MAQuadXSlungLoadEnvConfig(goal_min_distance=2.0, goal_max_distance=1.0)
    with pytest.raises(pydantic.ValidationError, match="flight_dome_size"):
        MAQuadXSlungLoadEnvConfig(flight_dome_size=2.0)
    with pytest.raises(pydantic.ValidationError, match="goal_min_height"):
        MAQuadXSlungLoadEnvConfig(goal_min_height=0.01)


def test_config_rejects_non_env_config() -> None:
    """Another env's config raises a TypeError naming the expected class."""
    with pytest.raises(TypeError, match="MAQuadXSlungLoadEnvConfig"):
        MAQuadXSlungLoadEnv(config=MAQuadXHoverEnvConfig())  # pyright: ignore[reportArgumentType] -- the wrong type is the test


# ===================================================================== #
# 4. payloads
# ===================================================================== #


def test_info_keys_are_fixed() -> None:
    """Reset and step infos have exactly the task's keys for every agent."""
    env = _make_env()
    try:
        _, infos = env.reset(seed=SEED)
        assert set(infos) == {"uav_0", "uav_1"}
        for info in infos.values():
            assert set(info) == _INFO_KEYS
            assert info["distance_to_goal"] == pytest.approx(env.distance)
        *_, infos = env.step(_zero_actions(env))
        for info in infos.values():
            assert set(info) == _INFO_KEYS
    finally:
        env.close()


def test_reset_option_pins_goal() -> None:
    """`goal` pins the goal; an unknown key is ignored; a bad value raises."""
    env = _make_env()
    try:
        env.reset(seed=SEED, options={"goal": (1.0, 1.0, 1.0)})
        np.testing.assert_array_equal(env.goal, (1.0, 1.0, 1.0))
        env.reset(seed=SEED, options={"goal": (1.0, 1.0, 1.0), "unknown": 3})
        np.testing.assert_array_equal(env.goal, (1.0, 1.0, 1.0))
        with pytest.raises(pydantic.ValidationError, match="goal"):
            env.reset(seed=SEED, options={"goal": "x"})
    finally:
        env.close()


# ===================================================================== #
# 5. reward and end
# ===================================================================== #


def test_payload_floor_contact_is_a_team_failure() -> None:
    """The payload on the floor ends every agent at exactly the failure penalty."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        x, y, _ = env.payload_pos
        env.aviary.client.resetBasePositionAndOrientation(
            env.payload_id,
            (x, y, env.config.payload_radius * 0.5),
            (0.0, 0.0, 0.0, 1.0),
        )
        _, rewards, terminations, truncations, infos = env.step(_zero_actions(env))
        assert all(terminations.values())
        assert not any(truncations.values())
        assert all(reward == FAILURE_PENALTY for reward in rewards.values())
        assert all(info["payload_collision"] for info in infos.values())
        assert env.agents == []
    finally:
        env.close()


def test_vehicle_collision_is_a_team_failure() -> None:
    """Two vehicles that touch end every agent at exactly the failure penalty."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[1].Id,
            env.aviary.state(0)[3] + np.array([0.0, 0.0, 0.02]),
            (0.0, 0.0, 0.0, 1.0),
        )
        _, rewards, terminations, _, infos = env.step(_zero_actions(env))
        assert all(terminations.values())
        assert all(reward == FAILURE_PENALTY for reward in rewards.values())
        assert all(info["collision"] for info in infos.values())
    finally:
        env.close()


def test_failure_overrides_success() -> None:
    """With the payload at a still goal, a vehicle collision still gives the penalty."""
    env = _make_env()
    try:
        env.reset(seed=SEED, options={"goal": env.config.payload_start_pos})
        assert env.distance < env.config.goal_reach_distance
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[1].Id,
            env.aviary.state(0)[3] + np.array([0.0, 0.0, 0.02]),
            (0.0, 0.0, 0.0, 1.0),
        )
        _, rewards, terminations, _, infos = env.step(_zero_actions(env))
        assert all(terminations.values())
        assert all(reward == FAILURE_PENALTY for reward in rewards.values())
        assert not any(info["env_complete"] for info in infos.values())
    finally:
        env.close()


def test_contact_in_an_early_control_step_is_kept() -> None:
    """A contact seen in one control step stays latched until `post_step`."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        aviary = env.aviary
        aviary.contact_array[env.payload_id, aviary.planeId] = True
        env.update_states()
        aviary.contact_array &= False
        env.update_states()
        assert env.payload_contact
        env.post_step()
        assert not env.payload_contact
    finally:
        env.close()


def test_success_terminates_every_agent_with_bonus() -> None:
    """The payload still at its goal ends every agent with the bonus."""
    env = _make_env()
    try:
        env.reset(seed=SEED, options={"goal": env.config.payload_start_pos})
        _, rewards, terminations, truncations, infos = env.step(_zero_actions(env))
        assert all(info["env_complete"] for info in infos.values())
        assert all(terminations.values())
        assert not any(truncations.values())
        assert all(reward >= 99.0 for reward in rewards.values())
        assert env.agents == []
    finally:
        env.close()


def test_dense_reward_is_progress() -> None:
    """The dense reward is 10 times the decrease of the payload's distance."""
    env = _make_env()
    try:
        _, infos = env.reset(seed=SEED)
        previous = infos["uav_0"]["distance_to_goal"]
        for _ in range(3):
            _, rewards, _, _, infos = env.step(_carry_actions(env))
            distance = infos["uav_0"]["distance_to_goal"]
            for agent in ("uav_0", "uav_1"):
                assert rewards[agent] == pytest.approx(
                    10.0 * (previous - distance), abs=1e-9
                )
            previous = distance
    finally:
        env.close()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scripted_carry_reaches_goal(seed: int) -> None:
    """The scripted carry law brings the payload to the goal within 15 s."""
    env = _make_env()
    try:
        env.reset(seed=seed)
        infos = {}
        steps = 0
        while env.agents and steps < 15 * env.config.agent_hz:
            *_, infos = env.step(_carry_actions(env))
            steps += 1
        info = infos["uav_0"]
        assert info["env_complete"]
        assert not (
            info["collision"] or info["payload_collision"] or info["out_of_bounds"]
        )
    finally:
        env.close()


def test_truncation_after_max_duration() -> None:
    """With a 1 s limit and a far goal, every agent is truncated at step 42.

    The base truncates once the step count before the step exceeds
    `max_steps` (40), which is the 42nd step.
    """
    env = _make_env(MAQuadXSlungLoadEnvConfig(max_duration_seconds=1.0))
    try:
        env.reset(seed=SEED, options={"goal": (2.0, 0.0, 1.0)})
        steps = 0
        truncations: dict[str, bool] = {}
        while env.agents:
            _, _, terminations, truncations, _ = env.step(_carry_actions(env))
            steps += 1
            assert not any(terminations.values())
        assert steps == 42
        assert all(truncations.values())
    finally:
        env.close()
