"""Tests for the 2.0 config-driven Aviary."""

from __future__ import annotations

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import rollout_fleet, rollout_quadx_mode

from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.core.wind.base import WindField, WindFieldConfig

SEED = 42


@pytest.mark.parametrize("mode", [-1, 0, 7])
def test_new_aviary_matches_golden(mode: int) -> None:
    """The 2.0 Aviary reproduces the captured golden QuadX trajectory bit-for-bit.

    The golden fixtures were captured from the current 2.0 stack, which is proven
    bit-exact to PyFlyt 1.0 in git history; asserting against them freezes the
    1.0-equivalent behaviour without importing any 1.0 code.

    Args:
        mode (int): the flight mode driven during the trajectory.
    """
    assert_matches_golden(f"quadx_mode_{mode}", rollout_quadx_mode(mode))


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


def test_heterogeneous_fleet_matches_golden() -> None:
    """A mixed quadx/fixedwing/rocket fleet reproduces its golden rollout bit-for-bit.

    The golden fleet trajectory was captured from the current 2.0 stack (proven
    bit-exact to PyFlyt 1.0 in git history), covering per-drone state and
    aux_state over a mode-0 rollout of all three vehicle types at once.
    """
    assert_matches_golden("fleet", rollout_fleet())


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


def test_camera_capture() -> None:
    """A drone with a CameraConfig captures rgba/depth/seg images each step."""
    from PyFlyt.core.vehicles.camera import CameraConfig

    drone = QUADX_CF2X.model_copy(update={"camera": CameraConfig()})
    env = AviaryConfig(drones=[drone]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    env.set_mode(6)
    for _ in range(20):
        env.step()
        d = env.drones[0]
        assert isinstance(d.rgbaImg, np.ndarray) and d.rgbaImg.shape[-1] == 4
        assert isinstance(d.depthImg, np.ndarray) and d.depthImg.shape[-1] == 1
        assert isinstance(d.segImg, np.ndarray) and d.segImg.shape[-1] == 1
    env.disconnect()
