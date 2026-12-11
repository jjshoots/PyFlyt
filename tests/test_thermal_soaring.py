"""Tests the thermal wind field and the Fixedwing thermal soaring env.

Covers:

- ``ThermalWindConfig``: its family round trip, the updraft profile, the sum
  of several thermals, the fade below the ceiling, no dependence on time, zero
  net flux, invalid fields, and the lift a glider feels;
- ``FixedwingThermalSoaringEnv``: ``check_env``, seeded determinism, one
  thermal field per seed, the config JSON round trip, the spaces, the failure
  penalty (also over an energy gain), the energy reward, the updraft probes,
  ``env_complete``, the info keys, reset options, the config validators;
- flight sanity: a scripted circle climbs in a thermal and strikes the ground
  in still air (slow).
"""

from __future__ import annotations

import warnings

import numpy as np
import pydantic
import pytest
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env, data_equivalence

from PyFlyt.base import Randomizer
from PyFlyt.core.simulation import AnyWindFieldConfig, AviaryConfig
from PyFlyt.core.vehicles.presets import FIXEDWING_DEFAULT, GLIDER
from PyFlyt.core.wind import (
    ConstantWindConfig,
    ThermalSpec,
    ThermalWind,
    ThermalWindConfig,
    WindFieldConfig,
)
from PyFlyt.env_base.env_config import FAILURE_PENALTY
from PyFlyt.gymnasium_envs.fixedwing_envs.fixedwing_thermal_soaring_env import (
    FixedwingThermalSoaringEnv,
    FixedwingThermalSoaringEnvConfig,
)

SEED = 42

_CHECK_ENV_IGNORE = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is infinity. This is probably too high.",
    ]
]

_INFO_KEYS = {
    "out_of_bounds",
    "env_complete",
    "collision",
    "ground_strike",
    "altitude_gain",
}

_FAR = (5000.0, 5000.0)
"""A thermal centre out of reach: the glider flies in still air."""


def _thermal_wind(
    center: tuple[float, float] = (0.0, 0.0),
    radius: float = 50.0,
    core: float = 4.0,
    ceiling: float = 1000.0,
    fade_depth: float = 30.0,
) -> ThermalWind:
    """Builds a live field of one thermal.

    Args:
        center (tuple[float, float]): the thermal axis.
        radius (float): the thermal radius.
        core (float): the core updraft.
        ceiling (float): the ceiling of the field.
        fade_depth (float): the fade depth of the field.

    Returns:
        ThermalWind: the live field.
    """
    return ThermalWindConfig(
        thermals=(ThermalSpec(center=center, radius=radius, core_velocity=core),),
        ceiling=ceiling,
        fade_depth=fade_depth,
    ).instantiate(np.random.default_rng(SEED))


def _fixed_thermals(
    center: tuple[float, float], radius: float, core: float
) -> Randomizer[AnyWindFieldConfig]:
    """Builds a wind randomizer that always gives the same one thermal.

    Args:
        center (tuple[float, float]): the thermal axis.
        radius (float): the thermal radius.
        core (float): the core updraft.

    Returns:
        Randomizer[AnyWindFieldConfig]: a randomizer with no rules.
    """
    spec = ThermalSpec(center=center, radius=radius, core_velocity=core)
    return Randomizer[AnyWindFieldConfig](
        base=ThermalWindConfig(thermals=(spec,)), rules={}
    )


def _config(fields: dict[str, object]) -> FixedwingThermalSoaringEnvConfig:
    """Builds the default env config with some fields changed.

    Args:
        fields (dict[str, object]): the fields to change.

    Returns:
        FixedwingThermalSoaringEnvConfig: the config.
    """
    return FixedwingThermalSoaringEnvConfig().replace(fields)


def _energy_height(env: FixedwingThermalSoaringEnv) -> float:
    """Reads the energy height of the glider from the simulation.

    Args:
        env (FixedwingThermalSoaringEnv): a reset env.

    Returns:
        float: ``z + |v|^2 / (2 g)``.
    """
    _, _, lin_vel, lin_pos = env.aviary.state(0)
    return env.energy_height(lin_vel, lin_pos)


def _teleport(
    env: FixedwingThermalSoaringEnv, height: float, velocity: None | list[float]
) -> None:
    """Moves the glider to a height, optionally with a new velocity.

    Args:
        env (FixedwingThermalSoaringEnv): a reset env.
        height (float): the new altitude.
        velocity (None | list[float]): the new linear velocity, or ``None``
            to keep it.
    """
    client = env.aviary.client
    drone_id = env.aviary.drones[0].Id
    position, orientation = client.getBasePositionAndOrientation(drone_id)
    client.resetBasePositionAndOrientation(
        drone_id, [position[0], position[1], height], orientation
    )
    if velocity is not None:
        client.resetBaseVelocity(drone_id, velocity, [0.0, 0.0, 0.0])


def _circle(env: FixedwingThermalSoaringEnv, steps: int) -> tuple[int, bool]:
    """Flies a constant-bank circle with a bank-hold law.

    Args:
        env (FixedwingThermalSoaringEnv): an env with Euler observations.
        steps (int): the most agent steps to fly.

    Returns:
        tuple[int, bool]: the steps flown, and whether the episode terminated.
    """
    observation, _ = env.reset(seed=SEED)
    for step in range(steps):
        roll, roll_rate = observation[3], observation[0]
        action = np.array(
            [np.clip(2.0 * (0.5 - roll) - 0.3 * roll_rate, -1.0, 1.0), -0.45, 0.0]
        )
        observation, _, termination, truncation, _ = env.step(action)
        if termination or truncation:
            return step + 1, termination
    return steps, False


# ===================================================================== #
# 1. the thermal wind field
# ===================================================================== #


def test_thermal_wind_round_trips_through_its_family() -> None:
    """The config resolves through its family and through an AviaryConfig."""
    config = ThermalWindConfig(
        thermals=(
            ThermalSpec(center=(10.0, -5.0), radius=60.0, core_velocity=3.0),
            ThermalSpec(center=(-40.0, 20.0), radius=90.0, core_velocity=5.0),
        ),
        ceiling=250.0,
        fade_depth=20.0,
    )
    assert config.variant == "thermal_wind"

    restored = WindFieldConfig.resolve(config.model_dump())
    assert type(restored) is ThermalWindConfig
    assert restored == config
    assert restored.hash == config.hash

    aviary_config = AviaryConfig(drones=[GLIDER], wind=config)
    from_json = AviaryConfig.model_validate_json(aviary_config.model_dump_json())
    assert type(from_json.wind) is ThermalWindConfig
    assert from_json == aviary_config
    assert from_json.hash == aviary_config.hash


def test_thermal_wind_profile_matches_the_formula() -> None:
    """Core updraft on the axis, zero at the radius, deepest sink at sqrt(2) R."""
    wind = _thermal_wind(radius=50.0, core=4.0)
    positions = np.array(
        [[0.0, 0.0, 10.0], [50.0, 0.0, 10.0], [0.0, 50.0 * np.sqrt(2.0), 10.0]]
    )
    velocity = wind(0.0, positions)

    assert velocity.shape == (3, 3)
    assert velocity.dtype == np.float64
    assert np.all(velocity[:, :2] == 0.0)
    assert velocity[0, 2] == pytest.approx(4.0)
    assert velocity[1, 2] == pytest.approx(0.0, abs=1e-12)
    assert velocity[2, 2] == pytest.approx(-4.0 * np.exp(-2.0))


def test_thermal_wind_superposes_its_thermals() -> None:
    """Two thermals give the sum of each one alone."""
    first = ThermalSpec(center=(0.0, 0.0), radius=50.0, core_velocity=4.0)
    second = ThermalSpec(center=(70.0, 10.0), radius=30.0, core_velocity=2.0)
    rng = np.random.default_rng(SEED)
    both = ThermalWindConfig(thermals=(first, second)).instantiate(rng)
    alone_1 = ThermalWindConfig(thermals=(first,)).instantiate(rng)
    alone_2 = ThermalWindConfig(thermals=(second,)).instantiate(rng)

    positions = rng.uniform(-100.0, 100.0, size=(20, 3)) + np.array([0, 0, 100.0])
    np.testing.assert_allclose(
        both(0.0, positions), alone_1(0.0, positions) + alone_2(0.0, positions)
    )


def test_thermal_wind_fades_below_the_ceiling() -> None:
    """Zero at and above the ceiling, full below the fade, half midway."""
    wind = _thermal_wind(core=4.0, ceiling=300.0, fade_depth=30.0)
    heights = [300.0, 270.0, 285.0, 400.0, 100.0]
    positions = np.array([[0.0, 0.0, z] for z in heights])
    updraft = wind(0.0, positions)[:, 2]
    np.testing.assert_allclose(updraft, [0.0, 4.0, 2.0, 0.0, 4.0])


def test_thermal_wind_does_not_depend_on_time() -> None:
    """The field is static: the same positions give the same wind at any time."""
    wind = _thermal_wind()
    positions = np.array([[10.0, 20.0, 50.0], [-30.0, 5.0, 80.0]])
    np.testing.assert_array_equal(wind(0.0, positions), wind(100.0, positions))


def test_thermal_wind_has_zero_net_flux() -> None:
    """The updraft integrated over the plane is about zero: no free lift."""
    radius, core = 50.0, 4.0
    wind = _thermal_wind(radius=radius, core=core)
    axis = np.linspace(-6.0 * radius, 6.0 * radius, 601)
    spacing = axis[1] - axis[0]
    grid_x, grid_y = np.meshgrid(axis, axis)
    positions = np.stack(
        [grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)], axis=-1
    )
    flux = np.sum(wind(0.0, positions)[:, 2]) * spacing**2
    assert abs(flux) < 1e-3 * core * np.pi * radius**2


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"radius": 0.0}, "radius"),
        ({"core_velocity": -1.0}, "core_velocity"),
    ],
)
def test_thermal_spec_rejects_invalid_fields(
    fields: dict[str, float], match: str
) -> None:
    """A non-positive radius or core updraft is rejected, naming the field.

    Args:
        fields (dict[str, float]): the fields to change.
        match (str): the field the error must name.
    """
    spec = {"center": (0.0, 0.0), "radius": 50.0, "core_velocity": 4.0}
    with pytest.raises(pydantic.ValidationError, match=match):
        ThermalSpec.model_validate({**spec, **fields})


def test_thermal_wind_rejects_invalid_fields() -> None:
    """No thermals, or a fade deeper than the ceiling, is rejected."""
    spec = ThermalSpec(center=(0.0, 0.0), radius=50.0, core_velocity=4.0)
    with pytest.raises(pydantic.ValidationError, match="thermals"):
        ThermalWindConfig(thermals=())
    with pytest.raises(pydantic.ValidationError, match="fade_depth"):
        ThermalWindConfig(thermals=(spec,), ceiling=20.0, fade_depth=30.0)


def _glide_height(wind: None | ThermalWindConfig) -> float:
    """Glides the glider for 2 s with a zero command and returns its height.

    Args:
        wind (None | ThermalWindConfig): the wind field, or still air.

    Returns:
        float: the final height.
    """
    aviary = AviaryConfig(
        drones=[GLIDER.with_pose(start_pos=(0.0, 0.0, 100.0))], wind=wind
    ).instantiate(np_random=np.random.default_rng(SEED))
    try:
        aviary.set_mode(0)
        for _ in range(2 * aviary.physics_hz):
            aviary.step()
        return float(aviary.state(0)[-1][2])
    finally:
        aviary.disconnect()


def test_thermal_wind_is_felt_by_a_glider() -> None:
    """A glider in a strong thermal ends higher than one in still air."""
    thermal = ThermalWindConfig(
        thermals=(ThermalSpec(center=(0.0, 0.0), radius=100.0, core_velocity=6.0),)
    )
    assert _glide_height(thermal) > _glide_height(None) + 1.0


# ===================================================================== #
# 2. the Gymnasium API, determinism and serialization
# ===================================================================== #


def test_check_env() -> None:
    """The default env passes Gymnasium's ``check_env``."""
    env = FixedwingThermalSoaringEnvConfig().instantiate()
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            check_env(env.unwrapped, skip_render_check=True)
        for warning_message in caught_warnings:
            assert isinstance(warning_message.message, Warning)
            message = warning_message.message.args[0]
            assert message in _CHECK_ENV_IGNORE, f"Unexpected warning: {message}"
    finally:
        env.close()


def test_seeded_episodes_are_identical() -> None:
    """The same seed gives the same thermals and the same episode."""
    config = FixedwingThermalSoaringEnvConfig()
    env_1 = config.instantiate()
    env_2 = config.instantiate()
    try:
        obs_1, info_1 = env_1.reset(seed=SEED)
        obs_2, info_2 = env_2.reset(seed=SEED)
        assert data_equivalence(obs_1, obs_2)
        assert data_equivalence(info_1, info_2)
        assert env_1.aviary.config.wind == env_2.aviary.config.wind

        env_1.action_space.seed(SEED)
        env_2.action_space.seed(SEED)
        for _ in range(100):
            result_1 = env_1.step(env_1.action_space.sample())
            result_2 = env_2.step(env_2.action_space.sample())
            assert data_equivalence(result_1, result_2)
            if result_1[2] or result_1[3]:
                break
    finally:
        env_1.close()
        env_2.close()


def test_seed_changes_the_thermals() -> None:
    """Two seeds give two thermal fields, each inside the sampled ranges."""
    env = FixedwingThermalSoaringEnvConfig().instantiate()
    try:
        winds = []
        for seed in (0, 1):
            env.reset(seed=seed)
            wind = env.aviary.config.wind
            assert isinstance(wind, ThermalWindConfig)
            assert len(wind.thermals) == 3
            for thermal in wind.thermals:
                assert all(-200.0 <= c <= 200.0 for c in thermal.center)
                assert 60.0 <= thermal.radius <= 100.0
                assert 4.0 <= thermal.core_velocity <= 6.0
            winds.append(wind)
        assert winds[0] != winds[1]
    finally:
        env.close()


def test_config_json_round_trip() -> None:
    """The env config round-trips through JSON with its hash and classes."""
    config = FixedwingThermalSoaringEnvConfig()
    restored = FixedwingThermalSoaringEnvConfig.model_validate_json(
        config.model_dump_json()
    )
    assert restored == config
    assert restored.hash == config.hash
    assert restored.wind_randomizer is not None
    assert type(restored.wind_randomizer.base) is ThermalWindConfig
    assert type(restored.vehicle) is type(GLIDER)


# ===================================================================== #
# 3. spaces
# ===================================================================== #


@pytest.mark.parametrize(
    ("angle_representation", "size"), [("quaternion", 24), ("euler", 23)]
)
def test_observation_is_inside_its_space(angle_representation: str, size: int) -> None:
    """Every observation is inside the observation space.

    Args:
        angle_representation (str): the angle representation.
        size (int): the expected observation size.
    """
    env = _config({"angle_representation": angle_representation}).instantiate()
    try:
        assert env.observation_space.shape == (size,)
        observation, _ = env.reset(seed=SEED)
        assert env.observation_space.contains(observation)
        env.action_space.seed(SEED)
        for _ in range(30):
            observation, *_ = env.step(env.action_space.sample())
            assert env.observation_space.contains(observation)
    finally:
        env.close()


def test_action_space_is_finite_and_three_wide() -> None:
    """The action is roll, pitch, yaw in [-1, 1]."""
    env = FixedwingThermalSoaringEnvConfig().instantiate()
    try:
        action_space = env.action_space
        assert isinstance(action_space, spaces.Box)
        assert action_space.shape == (3,)
        assert np.all(action_space.low == -1.0)
        assert np.all(action_space.high == 1.0)
    finally:
        env.close()


# ===================================================================== #
# 4. reward, termination and info
# ===================================================================== #


def test_ground_strike_ends_the_step_at_the_failure_penalty() -> None:
    """Going below the floor terminates the step at exactly the penalty."""
    env = FixedwingThermalSoaringEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        _teleport(env, 0.5, None)
        _, reward, termination, _, info = env.step(np.zeros(3))
        assert termination
        assert info["ground_strike"]
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_failure_penalty_survives_an_energy_gain() -> None:
    """A failure step pays the penalty even when its energy gain is large."""
    env = _config({"wind_randomizer": _fixed_thermals((0.0, 0.0), 100.0, 6.0)})
    env = env.instantiate()
    try:
        env.reset(seed=SEED)
        _teleport(env, 0.5, [15.0, 0.0, 20.0])
        _, reward, termination, _, info = env.step(np.zeros(3))
        assert termination
        assert info["ground_strike"]
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_reward_is_the_change_of_energy_height() -> None:
    """The reward of a step is the change of the energy height."""
    env = _config({"wind_randomizer": _fixed_thermals(_FAR, 80.0, 5.0)}).instantiate()
    try:
        env.reset(seed=SEED)
        before = _energy_height(env)
        _, reward, *_ = env.step(np.zeros(3))
        assert reward == pytest.approx(_energy_height(env) - before, rel=1e-9)
    finally:
        env.close()


def test_updraft_probes_read_the_thermal() -> None:
    """The probe nearer the thermal reads more lift; the centre reads the field."""
    env = _config(
        {"wind_randomizer": _fixed_thermals((0.0, 20.0), 80.0, 5.0)}
    ).instantiate()
    try:
        observation, _ = env.reset(seed=SEED)
        assert observation[-2] > observation[-1]

        lin_pos = env.aviary.state(0)[-1]
        at_glider = env.thermals(env.aviary.elapsed_time, lin_pos[None, :])[0, 2]
        assert observation[-3] == pytest.approx(at_glider)
    finally:
        env.close()


@pytest.mark.parametrize(("center", "complete"), [((8.0, 0.0), True), (_FAR, False)])
def test_env_complete_needs_a_climb(
    center: tuple[float, float], complete: bool
) -> None:
    """The episode succeeds at the time limit only at or above the start altitude.

    Args:
        center (tuple[float, float]): the thermal axis.
        complete (bool): whether the episode must succeed.
    """
    env = _config(
        {
            "max_duration_seconds": 1.0,
            "wind_randomizer": _fixed_thermals(center, 100.0, 6.0),
        }
    ).instantiate()
    try:
        env.reset(seed=SEED)
        # pitch -0.3 is about the minimum sink of the glider
        min_sink = np.array([0.0, -0.3, 0.0])
        while True:
            _, _, termination, truncation, info = env.step(min_sink)
            assert not termination
            if truncation:
                break
        assert info["env_complete"] is complete
        assert (info["altitude_gain"] > 0.0) is complete
    finally:
        env.close()


def test_info_keys_exist_from_reset() -> None:
    """Every info key is present from the first reset."""
    env = FixedwingThermalSoaringEnvConfig().instantiate()
    try:
        _, info = env.reset(seed=SEED)
        assert set(info) == _INFO_KEYS
    finally:
        env.close()


def test_reset_rejects_an_option() -> None:
    """The env takes no reset option."""
    env = FixedwingThermalSoaringEnvConfig().instantiate()
    try:
        with pytest.raises(pydantic.ValidationError, match="x"):
            env.reset(seed=SEED, options={"x": 1})
    finally:
        env.close()


# ===================================================================== #
# 5. config validation
# ===================================================================== #


def test_config_rejects_a_powered_vehicle() -> None:
    """A vehicle with a motor is rejected."""
    with pytest.raises(pydantic.ValidationError, match="rotors"):
        _config({"vehicle_pool": (FIXEDWING_DEFAULT,)})


def test_config_rejects_a_mode_other_than_zero() -> None:
    """Only flight mode 0 is accepted."""
    with pytest.raises(pydantic.ValidationError, match="flight_mode"):
        _config({"flight_mode": -1})


def test_config_rejects_a_start_above_the_ceiling() -> None:
    """The start must be below the thermal ceiling."""
    with pytest.raises(pydantic.ValidationError, match="start_pos"):
        _config({"start_pos": (0.0, 0.0, 400.0)})


def test_config_rejects_a_wind_that_is_not_thermal() -> None:
    """The wind source must be a thermal field."""
    with pytest.raises(pydantic.ValidationError, match="ThermalWindConfig"):
        _config(
            {
                "wind_randomizer": None,
                "wind": ConstantWindConfig(velocity=(1.0, 0.0, 0.0)),
            }
        )
    with pytest.raises(pydantic.ValidationError, match="ThermalWindConfig"):
        _config({"wind_randomizer": None})


def test_config_accepts_a_fixed_thermal_wind() -> None:
    """A fixed `wind` thermal field is the wind of every episode."""
    wind = ThermalWindConfig(
        thermals=(ThermalSpec(center=(50.0, 0.0), radius=80.0, core_velocity=5.0),)
    )
    env = _config({"wind_randomizer": None, "wind": wind}).instantiate()
    try:
        env.reset(seed=SEED)
        assert env.aviary.config.wind == wind
    finally:
        env.close()


# ===================================================================== #
# 6. flight sanity
# ===================================================================== #


@pytest.mark.slow
def test_scripted_circling_climbs_in_a_thermal() -> None:
    """A constant-bank circle centred on a thermal climbs for 60 s."""
    env = _config(
        {
            "angle_representation": "euler",
            "wind_randomizer": _fixed_thermals((6.0, -42.0), 80.0, 5.0),
        }
    ).instantiate()
    try:
        steps, terminated = _circle(env, 1800)
        assert steps == 1800
        assert not terminated
        assert env.info.altitude_gain > 20.0
    finally:
        env.close()


@pytest.mark.slow
def test_scripted_circling_without_lift_strikes_the_ground() -> None:
    """The same circle in still air strikes the ground before 60 s."""
    env = _config(
        {
            "angle_representation": "euler",
            "wind_randomizer": _fixed_thermals(_FAR, 80.0, 5.0),
        }
    ).instantiate()
    try:
        steps, terminated = _circle(env, 1800)
        assert terminated
        assert steps < 1800
        assert env.info.ground_strike
    finally:
        env.close()
