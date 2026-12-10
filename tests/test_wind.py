"""Tests for the wind field family: configs, values, and the effect on flight."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from PyFlyt.base.types import FloatArray
from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.core.wind import (
    ConstantWind,
    ConstantWindConfig,
    GustWind,
    GustWindConfig,
    PowerLawWind,
    PowerLawWindConfig,
    WindField,
    WindFieldConfig,
)

SEED = 42

# one of each built-in wind config, with every field away from its default
WIND_CONFIGS: list[WindFieldConfig] = [
    ConstantWindConfig(velocity=(1.0, -2.0, 0.5)),
    PowerLawWindConfig(
        reference_velocity=(4.0, 0.0, 0.0), reference_height=5.0, exponent=0.2
    ),
    GustWindConfig(
        intensity=(1.0, 2.0, 0.5), mean_velocity=(3.0, 0.0, 0.0), time_constant=2.0
    ),
]
WIND_IDS = [type(config).__name__ for config in WIND_CONFIGS]

POSITIONS: FloatArray = np.array(
    [[0.0, 0.0, 0.0], [1.0, 2.0, 5.0], [-3.0, 4.0, 20.0], [0.0, 0.0, -1.0]]
)


@pytest.mark.parametrize("config", WIND_CONFIGS, ids=WIND_IDS)
def test_wind_config_resolves_to_its_concrete_class(config: WindFieldConfig) -> None:
    """A dumped wind config resolves through the family root, hash intact.

    Args:
        config (WindFieldConfig): the wind config under test.
    """
    restored = WindFieldConfig.resolve(config.model_dump())
    assert type(restored) is type(config)
    assert restored == config
    assert restored.hash == config.hash


@pytest.mark.parametrize("config", WIND_CONFIGS, ids=WIND_IDS)
def test_wind_config_round_trips_inside_aviary_config(config: WindFieldConfig) -> None:
    """The ``AviaryConfig.wind`` slot keeps the concrete variant through JSON.

    Args:
        config (WindFieldConfig): the wind config under test.
    """
    aviary_config = AviaryConfig(drones=[QUADX_CF2X], wind=config)
    restored = AviaryConfig.model_validate_json(aviary_config.model_dump_json())
    assert type(restored.wind) is type(config)
    assert restored == aviary_config
    assert restored.hash == aviary_config.hash


def test_wind_variants_are_derived_from_the_class_names() -> None:
    """Each built-in wind config registers under its derived variant string."""
    assert [config.model_dump()["variant"] for config in WIND_CONFIGS] == [
        "constant_wind",
        "power_law_wind",
        "gust_wind",
    ]


def test_wind_is_part_of_the_aviary_hash() -> None:
    """Adding wind, or changing one wind field, changes the simulation's hash."""
    calm = AviaryConfig(drones=[QUADX_CF2X])
    windy = AviaryConfig(
        drones=[QUADX_CF2X], wind=ConstantWindConfig(velocity=(1.0, 0.0, 0.0))
    )
    windier = AviaryConfig(
        drones=[QUADX_CF2X], wind=ConstantWindConfig(velocity=(2.0, 0.0, 0.0))
    )
    assert len({calm.hash, windy.hash, windier.hash}) == 3


@pytest.mark.parametrize("config", WIND_CONFIGS, ids=WIND_IDS)
def test_wind_field_returns_one_float_velocity_per_position(
    config: WindFieldConfig,
) -> None:
    """Every built-in wind field maps (n, 3) positions to (n, 3) float velocities.

    Args:
        config (WindFieldConfig): the wind config under test.
    """
    wind = config.instantiate(np.random.default_rng(SEED))
    assert isinstance(wind, WindField)
    assert wind.config is config
    velocity = wind(0.5, POSITIONS)
    assert velocity.shape == POSITIONS.shape
    assert velocity.dtype == np.float64


def test_constant_wind_is_uniform_in_space_and_time() -> None:
    """Constant wind returns its velocity at every position and time."""
    wind = ConstantWindConfig(velocity=(1.0, -2.0, 0.5)).instantiate(
        np.random.default_rng(SEED)
    )
    assert isinstance(wind, ConstantWind)
    expected = np.tile([1.0, -2.0, 0.5], (len(POSITIONS), 1))
    np.testing.assert_array_equal(wind(0.0, POSITIONS), expected)
    np.testing.assert_array_equal(wind(123.0, POSITIONS), expected)


def test_power_law_wind_follows_the_shear_profile() -> None:
    """Power-law wind scales with (z / reference_height) ** exponent."""
    wind = PowerLawWindConfig(
        reference_velocity=(4.0, -2.0, 0.0), reference_height=5.0, exponent=0.5
    ).instantiate(np.random.default_rng(SEED))
    assert isinstance(wind, PowerLawWind)
    velocity = wind(0.0, POSITIONS)

    # zero at the ground, the reference velocity at the reference height
    np.testing.assert_array_equal(velocity[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(velocity[1], [4.0, -2.0, 0.0])
    # four times the reference height doubles the speed at exponent 0.5
    np.testing.assert_allclose(velocity[2], [8.0, -4.0, 0.0])
    # below the ground the height is floored at zero
    np.testing.assert_array_equal(velocity[3], [0.0, 0.0, 0.0])


def test_power_law_wind_with_zero_exponent_is_constant() -> None:
    """A zero shear exponent gives the reference velocity at every height."""
    wind = PowerLawWindConfig(
        reference_velocity=(4.0, 0.0, 1.0), exponent=0.0
    ).instantiate(np.random.default_rng(SEED))
    np.testing.assert_array_equal(
        wind(0.0, POSITIONS), np.tile([4.0, 0.0, 1.0], (len(POSITIONS), 1))
    )


def _gust_series(seed: int, steps: int = 200) -> FloatArray:
    """Samples a gust wind at one point over a fixed 240 Hz time grid.

    Args:
        seed (int): seed of the generator the wind draws from.
        steps (int): number of samples.

    Returns:
        FloatArray: (steps, 3) wind velocities.
    """
    wind = GustWindConfig(
        intensity=(1.0, 2.0, 0.5), mean_velocity=(3.0, 0.0, 0.0), time_constant=0.5
    ).instantiate(np.random.default_rng(seed))
    assert isinstance(wind, GustWind)
    return np.array([wind(i / 240.0, POSITIONS[:1])[0] for i in range(steps)])


def test_gust_wind_is_reproducible_from_the_seed() -> None:
    """The same seed gives the same gusts; another seed gives different ones."""
    np.testing.assert_array_equal(_gust_series(SEED), _gust_series(SEED))
    assert not np.array_equal(_gust_series(SEED), _gust_series(SEED + 1))


def test_gust_wind_is_the_same_for_every_query_at_one_time() -> None:
    """Repeated queries at one time do not advance the gust or draw numbers."""
    np_random = np.random.default_rng(SEED)
    wind = GustWindConfig(intensity=(1.0, 1.0, 1.0)).instantiate(np_random)

    first = wind(0.1, POSITIONS)
    state = np_random.bit_generator.state
    second = wind(0.1, POSITIONS[:2])

    # uniform in space, unchanged between queries, generator untouched
    np.testing.assert_array_equal(first, np.tile(first[0], (len(POSITIONS), 1)))
    np.testing.assert_array_equal(second, first[:2])
    assert np_random.bit_generator.state == state
    # a later time advances it
    assert not np.array_equal(wind(0.2, POSITIONS), first)


def test_gust_wind_has_the_configured_mean_and_spread() -> None:
    """Over many correlation times the gust matches its mean and intensity."""
    wind = GustWindConfig(
        intensity=(1.0, 2.0, 0.5), mean_velocity=(3.0, 0.0, -1.0), time_constant=0.1
    ).instantiate(np.random.default_rng(SEED))
    # sample one correlation time apart: 4000 nearly independent draws
    series = np.array([wind(0.1 * i, POSITIONS[:1])[0] for i in range(4000)])
    np.testing.assert_allclose(series.mean(axis=0), [3.0, 0.0, -1.0], atol=0.15)
    np.testing.assert_allclose(series.std(axis=0), [1.0, 2.0, 0.5], rtol=0.1)


def test_gust_wind_with_zero_intensity_is_the_mean_wind() -> None:
    """With no gust intensity the wind is exactly the mean velocity."""
    wind = GustWindConfig(
        intensity=(0.0, 0.0, 0.0), mean_velocity=(3.0, 0.0, -1.0)
    ).instantiate(np.random.default_rng(SEED))
    np.testing.assert_array_equal(
        wind(1.0, POSITIONS), np.tile([3.0, 0.0, -1.0], (len(POSITIONS), 1))
    )


def test_wind_configs_reject_invalid_fields() -> None:
    """Field constraints and ``extra="forbid"`` apply to the wind configs."""
    with pytest.raises(ValidationError, match="reference_height"):
        PowerLawWindConfig(reference_velocity=(1.0, 0.0, 0.0), reference_height=0.0)
    with pytest.raises(ValidationError, match="exponent"):
        PowerLawWindConfig(reference_velocity=(1.0, 0.0, 0.0), exponent=-0.1)
    with pytest.raises(ValidationError, match="intensity"):
        GustWindConfig(intensity=(1.0, -1.0, 0.0))
    with pytest.raises(ValidationError, match="time_constant"):
        GustWindConfig(intensity=(1.0, 1.0, 1.0), time_constant=0.0)
    with pytest.raises(ValidationError, match="velocty"):
        WindFieldConfig.resolve({"variant": "constant_wind", "velocty": (1, 0, 0)})


def _hover_state(wind: None | WindFieldConfig, steps: int = 60) -> FloatArray:
    """Flies a seeded QuadX in position hold and returns its final state.

    Args:
        wind (None | WindFieldConfig): the wind to fly in; ``None`` is calm.
        steps (int): number of aviary steps to fly.

    Returns:
        FloatArray: the final (4, 3) state.
    """
    aviary = AviaryConfig(drones=[QUADX_CF2X], wind=wind).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    aviary.set_mode(7)
    for _ in range(steps):
        aviary.step()
    state = aviary.state(0).copy()
    aviary.disconnect()
    return state


@pytest.mark.parametrize("config", WIND_CONFIGS, ids=WIND_IDS)
def test_wind_alters_a_quadx_rollout(config: WindFieldConfig) -> None:
    """Each built-in wind changes the trajectory of a QuadX, reproducibly.

    Args:
        config (WindFieldConfig): the wind config under test.
    """
    calm = _hover_state(None)
    windy = _hover_state(config)
    assert not np.array_equal(calm, windy)
    np.testing.assert_array_equal(windy, _hover_state(config))


def test_constant_wind_pushes_a_quadx_downwind() -> None:
    """A wind along +x gives a hovering QuadX a +x velocity that calm air does not."""
    calm = _hover_state(None)
    windy = _hover_state(ConstantWindConfig(velocity=(5.0, 0.0, 0.0)))
    # state rows are [ang_vel, ang_pos, lin_vel, lin_pos]
    assert windy[3, 0] > calm[3, 0] + 1e-4


def test_zero_wind_matches_no_wind() -> None:
    """A zero constant wind gives the same rollout as no wind at all."""
    np.testing.assert_array_equal(
        _hover_state(ConstantWindConfig(velocity=(0.0, 0.0, 0.0))), _hover_state(None)
    )


def _updraft(time: float, position: FloatArray) -> FloatArray:
    """A raw wind function: a uniform 2 m/s updraft.

    Args:
        time (float): simulation elapsed time in seconds.
        position (FloatArray): (n, 3) array of query positions.

    Returns:
        FloatArray: (n, 3) array of local wind velocities.
    """
    wind = np.zeros_like(position)
    wind[:, 2] = 2.0
    return wind


def test_registered_wind_function_is_outside_the_config() -> None:
    """A raw wind callable takes effect at once and does not survive a reset."""
    config = AviaryConfig(drones=[QUADX_CF2X])
    aviary = config.instantiate(np_random=np.random.default_rng(SEED))
    hash_before = config.hash

    aviary.register_wind_field_function(_updraft)
    assert aviary.wind_field is _updraft
    assert aviary.config.hash == hash_before

    aviary.reset()
    assert aviary.wind_field is None
    aviary.disconnect()


def test_registering_an_invalid_wind_function_raises() -> None:
    """A wind callable with the wrong output shape or dtype is rejected."""
    aviary = AviaryConfig(drones=[QUADX_CF2X]).instantiate(
        np_random=np.random.default_rng(SEED)
    )

    def _wrong_shape(time: float, position: FloatArray) -> FloatArray:
        """Returns one velocity for all positions.

        Args:
            time (float): simulation elapsed time in seconds.
            position (FloatArray): (n, 3) array of query positions.

        Returns:
            FloatArray: a (3,) array, which is invalid.
        """
        return np.zeros(3)

    def _wrong_dtype(time: float, position: FloatArray) -> FloatArray:
        """Returns integer velocities.

        Args:
            time (float): simulation elapsed time in seconds.
            position (FloatArray): (n, 3) array of query positions.

        Returns:
            FloatArray: an integer array at runtime, which is invalid.
        """
        return np.array(len(position) * [[0, 0, 0]])

    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        aviary.register_wind_field_function(_wrong_shape)
    with pytest.raises(TypeError, match="type float"):
        aviary.register_wind_field_function(_wrong_dtype)
    assert aviary.wind_field is None
    aviary.disconnect()
