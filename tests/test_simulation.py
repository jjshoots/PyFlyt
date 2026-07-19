"""Tests for the 2.0 config-driven Aviary."""

from __future__ import annotations

import numpy as np
import pytest

from PyFlyt.core.aviary import Aviary as LegacyAviary
from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.core.wind.base import WindField, WindFieldConfig

SEED = 42


def _legacy_quadx() -> LegacyAviary:
    """Builds the 1.0 aviary with the 1.0 QuadX drone.

    Returns:
        LegacyAviary: the legacy simulation.
    """
    return LegacyAviary(
        start_pos=np.array([[0.0, 0.0, 1.0]]),
        start_orn=np.zeros((1, 3)),
        drone_type="quadx",
        render=False,
        np_random=np.random.default_rng(SEED),
    )


@pytest.mark.parametrize("mode", [-1, 0, 7])
def test_new_aviary_matches_legacy(mode: int) -> None:
    """The 2.0 Aviary reproduces 1.0 trajectories bit-for-bit.

    Args:
        mode (int): the flight mode driven during the trajectory.
    """
    old = _legacy_quadx()
    new = AviaryConfig(drones=[QUADX_CF2X]).instantiate(
        np_random=np.random.default_rng(SEED)
    )

    old.set_mode(mode)
    new.set_mode(mode)
    setpoint = (
        np.array([[0.4, 0.5, 0.3, 0.6]])
        if mode == -1
        else np.array([[0.5, -0.5, 0.2, 1.5]])
    )
    old.set_all_setpoints(setpoint)
    new.set_all_setpoints(setpoint)

    for _ in range(100):
        old.step()
        new.step()
        np.testing.assert_array_equal(old.state(0), new.state(0))
        np.testing.assert_array_equal(old.aux_state(0), new.aux_state(0))

    assert old.elapsed_time == new.elapsed_time
    assert old.physics_steps == new.physics_steps
    assert old.contact_array.shape == new.contact_array.shape

    old.disconnect()
    new.disconnect()


def test_aviary_config_round_trip() -> None:
    """The full aviary config tree round-trips with a stable hash."""
    config = AviaryConfig(drones=[QUADX_CF2X], physics_hz=240)
    restored = AviaryConfig.model_validate(config.model_dump())
    assert restored == config
    assert restored.hash == config.hash

    moved = AviaryConfig(drones=[QUADX_CF2X.with_pose((1.0, 2.0, 3.0))])
    assert moved.hash != config.hash


def test_composition_not_inheritance() -> None:
    """The 2.0 Aviary owns a client rather than being one, with delegation."""
    from pybullet_utils import bullet_client

    new = AviaryConfig(drones=[QUADX_CF2X]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    assert not isinstance(new, bullet_client.BulletClient)
    assert isinstance(new.client, bullet_client.BulletClient)
    # delegation keeps raw pybullet reachable through the aviary
    assert new.getNumBodies() == new.client.getNumBodies()
    new.disconnect()


class _ConstantWindConfig(WindFieldConfig):
    """A constant wind field for testing.

    Attributes:
        velocity (tuple[float, float, float]): the constant wind vector.
    """

    velocity: tuple[float, float, float] = (1.0, 0.0, 0.0)

    def instantiate(self, np_random: np.random.Generator) -> _ConstantWind:
        """Instantiates the constant wind field.

        Args:
            np_random (np.random.Generator): the simulation's random generator.

        Returns:
            _ConstantWind: the live wind field.
        """
        return _ConstantWind(self, np_random)


class _ConstantWind(WindField):
    """A live constant wind field."""

    def __call__(self, time: float, position: np.ndarray) -> np.ndarray:
        """Returns the constant wind at every queried position.

        Args:
            time (float): simulation elapsed time.
            position (np.ndarray): (n, 3) query positions.

        Returns:
            np.ndarray: (n, 3) wind velocities.
        """
        assert isinstance(self.config, _ConstantWindConfig)
        return np.ones_like(position) * np.array(self.config.velocity)


def test_wind_field_config() -> None:
    """A configured wind field reaches components and alters the trajectory."""
    calm = AviaryConfig(drones=[QUADX_CF2X]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    windy = AviaryConfig(
        drones=[QUADX_CF2X], wind=_ConstantWindConfig(velocity=(5.0, 0.0, 0.0))
    ).instantiate(np_random=np.random.default_rng(SEED))

    assert windy.wind_field is not None
    calm.set_mode(7)
    windy.set_mode(7)
    for _ in range(30):
        calm.step()
        windy.step()

    # wind must have pushed the drone: trajectories diverge
    assert not np.array_equal(calm.state(0), windy.state(0))

    calm.disconnect()
    windy.disconnect()


def test_heterogeneous_fleet_matches_legacy() -> None:
    """A mixed quadx/fixedwing/rocket fleet reproduces 1.0 bit-for-bit."""
    from PyFlyt.core.vehicles.presets import FIXEDWING_DEFAULT, ROCKET_DEFAULT

    start_pos = np.array([[0.0, 0.0, 1.0], [15.0, 0.0, 5.0], [-15.0, 0.0, 1.0]])
    old = LegacyAviary(
        start_pos=start_pos,
        start_orn=np.zeros((3, 3)),
        drone_type=["quadx", "fixedwing", "rocket"],
        render=False,
        np_random=np.random.default_rng(SEED),
    )
    new = AviaryConfig(
        drones=[
            QUADX_CF2X,
            FIXEDWING_DEFAULT.with_pose((15.0, 0.0, 5.0)),
            ROCKET_DEFAULT.with_pose((-15.0, 0.0, 1.0)),
        ]
    ).instantiate(np_random=np.random.default_rng(SEED))

    old.set_mode([0, 0, 0])
    new.set_mode([0, 0, 0])
    setpoints = [
        np.array([0.1, -0.1, 0.05, 0.5]),
        np.array([0.05, -0.05, 0.02, 0.6]),
        np.array([0.1, -0.1, 0.0, 1.0, 0.6, 0.1, -0.1]),
    ]
    for i, sp in enumerate(setpoints):
        old.set_setpoint(i, sp.copy())
        new.set_setpoint(i, sp.copy())

    for _ in range(60):
        old.step()
        new.step()
        for i in range(3):
            np.testing.assert_array_equal(old.state(i), new.state(i))
            np.testing.assert_array_equal(old.aux_state(i), new.aux_state(i))

    old.disconnect()
    new.disconnect()


def test_fleet_config_serializes_polymorphically() -> None:
    """A mixed-fleet config round-trips through JSON with variants intact."""
    from PyFlyt.core.vehicles.fixedwing import FixedwingConfig
    from PyFlyt.core.vehicles.multirotor import MultirotorConfig
    from PyFlyt.core.vehicles.presets import FIXEDWING_DEFAULT, ROCKET_DEFAULT
    from PyFlyt.core.vehicles.rocket import RocketConfig

    config = AviaryConfig(drones=[QUADX_CF2X, FIXEDWING_DEFAULT, ROCKET_DEFAULT])
    restored = AviaryConfig.model_validate_json(config.model_dump_json())
    assert restored == config
    assert isinstance(restored.drones[0], MultirotorConfig)
    assert isinstance(restored.drones[1], FixedwingConfig)
    assert isinstance(restored.drones[2], RocketConfig)
    assert restored.hash == config.hash
