"""Tests the unpowered fixed-wing: ``FixedwingConfig.rotors=None`` and ``GLIDER``.

Covers:

- the ``GLIDER`` preset: its variant, its round trip and hash, no rotors and a
  five-entry actuation map;
- the live glider: no motor component, five actuators in the auxiliary state
  and in the mode -1 command;
- an actuation map sized for a motor is rejected on a glider;
- flight sanity: the glider glides down with a zero thrust channel (slow).
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.fixedwing import Fixedwing, FixedwingConfig
from PyFlyt.core.vehicles.presets import FIXEDWING_DEFAULT, GLIDER, glider

SEED = 42


def _make_env(config: FixedwingConfig) -> Aviary:
    """Spawns a headless single-drone 2.0 Aviary seeded deterministically.

    Args:
        config (FixedwingConfig): the vehicle config to spawn.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[config]).instantiate(
        np_random=np.random.default_rng(SEED)
    )


# ===========================================================================
# 1. config
# ===========================================================================


def test_glider_variant_and_round_trip():
    """The preset is a fixed-wing with no rotors that round-trips with its hash."""
    assert GLIDER.variant == "fixedwing"
    assert GLIDER.rotors is None
    assert len(GLIDER.actuation_map) == 5
    assert GLIDER.num_actuators == 5
    assert GLIDER == glider()

    restored = DroneConfig.resolve(GLIDER.model_dump())
    assert type(restored) is FixedwingConfig
    assert restored == GLIDER
    assert restored.hash == GLIDER.hash

    from_json = FixedwingConfig.model_validate_json(GLIDER.model_dump_json())
    assert from_json == GLIDER
    assert from_json.hash == GLIDER.hash


def test_powered_plane_counts_its_motor():
    """The default plane has five surfaces and one motor."""
    assert FIXEDWING_DEFAULT.num_actuators == 6


def test_powered_actuation_map_without_rotors_is_rejected():
    """Removing the rotors and keeping the motor's map entry is rejected."""
    with pytest.raises(ValidationError, match="actuation_map"):
        FIXEDWING_DEFAULT.replace({"rotors": None})


# ===========================================================================
# 2. live vehicle
# ===========================================================================


def test_glider_has_five_actuators_and_no_motor():
    """The live glider has no motor and a five-entry auxiliary state."""
    env = _make_env(GLIDER.with_pose((0.0, 0.0, 50.0)))
    try:
        drone = env.drones[0]
        assert isinstance(drone, Fixedwing)
        assert drone.motors is None
        assert drone.num_actuators == 5
        assert len(drone.components) == 1
        env.step()
        assert env.aux_state(0).shape == (5,)

        # mode -1 takes one command per surface
        env.set_mode(-1)
        env.set_setpoint(0, np.zeros(5))
        env.step()
        assert np.all(np.isfinite(env.state(0)))
    finally:
        env.disconnect()


@pytest.mark.slow
def test_glider_glides_down_with_zero_command():
    """With pitch -0.3 and no thrust channel the glider sinks 10 to 30 m in 10 s."""
    start_height = 100.0
    env = _make_env(GLIDER.with_pose((0.0, 0.0, start_height)))
    try:
        env.set_setpoint(0, np.array([0.0, -0.3, 0.0, 0.0]))
        for _ in range(10 * 120):
            env.step()
        position = env.state(0)[3]
        assert 10.0 <= start_height - position[2] <= 30.0
        assert position[0] > 100.0
    finally:
        env.disconnect()
