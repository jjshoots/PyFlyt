"""Tests the ported config-driven fixed-wing aircraft.

Covers:

- config round-trips (``model_dump`` -> ``resolve``), stable content hashing,
  and the auto-derived ``"fixedwing"`` variant for :data:`FIXEDWING_DEFAULT`
  and :data:`ACROWING`;
- full-trajectory regression against captured GOLDEN fixtures: the new
  :class:`~PyFlyt.core.vehicles.fixedwing.Fixedwing` is driven through modes -1
  and 0 (including a mid-flight setpoint change) via a seeded 2.0
  :class:`~PyFlyt.core.simulation.AviaryConfig` and compared state-for-state and
  aux-state-for-aux-state against ``.npz`` fixtures captured from the current 2.0
  stack (proven bit-exact to PyFlyt 1.0 in git history). The rollout logic is
  shared verbatim with the capture script in :mod:`golden.rollouts`;
- the configured mode controllers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import (
    rollout_fixedwing_mode,
    rollout_fixedwing_setpoint_change,
)

from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.controllers.base import (
    ModeController,
    ModeControllerConfig,
)
from PyFlyt.core.vehicles.fixedwing import FixedwingConfig
from PyFlyt.core.vehicles.presets import ACROWING, FIXEDWING_DEFAULT

SEED = 42


def _make_env(config: FixedwingConfig = FIXEDWING_DEFAULT) -> Aviary:
    """Spawns a headless single-drone 2.0 Aviary seeded deterministically.

    Args:
        config (FixedwingConfig): the vehicle config to spawn.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[config.with_pose((0.0, 0.0, 10.0))]).instantiate(
        np_random=np.random.default_rng(SEED)
    )


# ===========================================================================
# 1. config round-trip, hashing, and variant derivation
# ===========================================================================


def test_fixedwing_variant_and_round_trip():
    """FIXEDWING_DEFAULT derives its variant and round-trips via resolve."""
    assert FIXEDWING_DEFAULT.variant == "fixedwing"
    assert ACROWING.variant == "fixedwing"

    restored = DroneConfig.resolve(FIXEDWING_DEFAULT.model_dump())
    assert type(restored) is FixedwingConfig
    assert restored == FIXEDWING_DEFAULT
    assert restored.hash == FIXEDWING_DEFAULT.hash


def test_acrowing_round_trip_and_distinct_hash():
    """ACROWING round-trips and hashes differently from the default plane."""
    restored = DroneConfig.resolve(ACROWING.model_dump())
    assert type(restored) is FixedwingConfig
    assert restored == ACROWING
    assert restored.hash == ACROWING.hash
    assert ACROWING.hash != FIXEDWING_DEFAULT.hash


def test_fixedwing_hash_stable_and_content_sensitive():
    """A stable hash that changes when a surface parameter changes.

    The mutated config is rebuilt through ``resolve``, exercising the full
    serialize -> edit -> deserialize path.
    """
    assert DroneConfig.resolve(FIXEDWING_DEFAULT.model_dump()).hash == (
        FIXEDWING_DEFAULT.hash
    )

    dumped = FIXEDWING_DEFAULT.model_dump()
    dumped["surfaces"]["surfaces"][0]["chord"] = 0.999
    changed = DroneConfig.resolve(dumped)
    assert changed.hash != FIXEDWING_DEFAULT.hash


def test_actuation_map_length_validated():
    """A mismatched actuation map is rejected at construction."""
    dumped = FIXEDWING_DEFAULT.model_dump()
    dumped["actuation_map"] = dumped["actuation_map"][:-1]
    with pytest.raises(ValueError, match="one entry per actuator"):
        DroneConfig.resolve(dumped)


# ===========================================================================
# 2. full-trajectory regression vs captured golden fixtures
# ===========================================================================


@pytest.mark.parametrize("mode", [-1, 0])
def test_full_trajectory_matches_golden(mode):
    """The new Fixedwing bit-matches its captured golden trajectory per mode.

    :data:`FIXEDWING_DEFAULT` is driven in ``mode`` through a seeded 2.0
    ``AviaryConfig`` and every ``state`` / ``aux_state`` array is required to be
    exactly equal to the ``.npz`` fixture captured from the current 2.0 stack
    (bit-exact to 1.0 in git history), via the shared
    :func:`rollout_fixedwing_mode`.

    Args:
        mode (int): the flight mode under test.
    """
    assert_matches_golden(f"fixedwing_mode_{mode}", rollout_fixedwing_mode(mode))


def test_setpoint_change_midflight_matches_golden():
    """A mid-flight setpoint change (mode 0) stays bit-exact against the golden.

    The compact command is changed partway through the run, exercising the
    first-order actuation ramps of the surfaces and motor across a command
    discontinuity, compared against the captured golden trajectory.
    """
    assert_matches_golden(
        "fixedwing_setpoint_change", rollout_fixedwing_setpoint_change()
    )


# ===========================================================================
# 3. configured mode controllers
# ===========================================================================


class _PlanePassthroughConfig(ModeControllerConfig):
    """Config of a trivial mode controller emitting a fixed (6,) command."""

    def instantiate(self, control_period: float) -> _Passthrough:
        """Instantiates the live controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            _Passthrough: the live controller.
        """
        return _Passthrough(self, control_period)


class _Passthrough(ModeController):
    """A trivial custom controller emitting a fixed (6,) actuator command."""

    OUTPUT = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    def __init__(self, config: _PlanePassthroughConfig, control_period: float) -> None:
        """Counts resets so the tests can see the controller being selected.

        Args:
            config (_PlanePassthroughConfig): the config describing this controller.
            control_period (float): seconds per control step.
        """
        super().__init__(config, control_period)
        self.resets = 0

    def reset(self) -> None:
        """Counts the reset; there is no other internal state."""
        self.resets += 1

    def step(self, state: np.ndarray, setpoint: np.ndarray) -> np.ndarray:
        """Returns the fixed command regardless of inputs.

        Args:
            state (np.ndarray): the vehicle state, unused.
            setpoint (np.ndarray): the setpoint, unused.

        Returns:
            np.ndarray: the fixed (6,) command.
        """
        return self.OUTPUT.copy()


def test_mode_controller_from_config():
    """A custom controller at id 5 over base mode -1 drives the actuators.

    A configured mode controller runs first, and with base mode -1 its (6,) output
    becomes the raw per-actuator command with no remapping.
    """
    config = FIXEDWING_DEFAULT.replace(
        {"mode_controllers": [_PlanePassthroughConfig(mode=5, base_mode=-1)]}
    )
    assert DroneConfig.resolve(config.model_dump()) == config

    env = _make_env(config)
    try:
        drone: Any = env.drones[0]
        env.set_mode(5)
        assert drone.mode_controllers[5].resets == 1
        env.step()
        np.testing.assert_array_equal(drone.cmd, _Passthrough.OUTPUT)
    finally:
        env.disconnect()
