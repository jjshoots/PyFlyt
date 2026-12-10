"""Tests the bundled quadplane VTOL preset.

Covers :data:`QUADPLANE_DEFAULT` — a
:class:`~PyFlyt.core.vehicles.quadplane.Quadplane` that fuses, on one airframe
and entirely from data, four lift rotors flown as a multirotor, a forward cruise
pusher, and a fixed wing's worth of lifting surfaces.

Covers:

- config round-trip (``model_dump`` -> ``resolve``), stable hashing, and the
  ``quadplane`` / ``geometry_mixer`` variant names;
- the hover mixer's shape and full-rank (controllable) allocation, plus the
  composed actuator counts;
- flight sanity: the vehicle holds its spawn altitude on the lift-rotor hover
  autopilot, and accelerates into wing-borne forward flight when the raw
  interface runs the cruise pusher;
- rejection of an invalid flight mode;
- full-trajectory regression against captured golden fixtures, driven by the
  same rollout functions the fixtures were captured with, so the test and
  capture can never drift.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import rollout_quadplane_hover, rollout_quadplane_transition
from pydantic import ValidationError

from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.multirotor import SignMixerConfig
from PyFlyt.core.vehicles.presets import QUADPLANE_DEFAULT
from PyFlyt.core.vehicles.quadplane import QuadplaneConfig

SEED = 42


def _make_env(config: QuadplaneConfig) -> Aviary:
    """Spawns a headless single-drone 2.0 Aviary seeded deterministically.

    Args:
        config (QuadplaneConfig): the vehicle config to spawn.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[config]).instantiate(
        np_random=np.random.default_rng(SEED)
    )


# ===========================================================================
# 1. config round-trip, hashing, and variant derivation
# ===========================================================================


def test_quadplane_variant_and_round_trip():
    """The preset reports its variants and round-trips via DroneConfig.resolve.

    The preset must report the ``quadplane`` vehicle variant and a
    ``geometry_mixer`` hover-mixer variant, and rebuilding it from its own
    ``model_dump`` through :meth:`DroneConfig.resolve` must reproduce an equal
    config with an identical stable hash.
    """
    assert QUADPLANE_DEFAULT.variant == "quadplane"
    assert QUADPLANE_DEFAULT.hover_mixer.variant == "geometry_mixer"

    restored = DroneConfig.resolve(QUADPLANE_DEFAULT.model_dump())
    assert type(restored) is QuadplaneConfig
    assert restored == QUADPLANE_DEFAULT
    assert restored.hash == QUADPLANE_DEFAULT.hash


# ===========================================================================
# 2. hover mixer shape / rank and composed actuator counts
# ===========================================================================


def test_quadplane_hover_mixer_and_actuator_counts():
    """The hover mixer is (4, 4) full-rank and the actuator groups compose right.

    The hover allocation is derived from the four lift-rotor positions, so it
    must be a ``(4, 4)`` matrix of rank 4 (spanning roll, pitch, yaw, thrust).
    The live vehicle must also report the composed group sizes: four lift rotors,
    one cruise rotor, five surfaces, ten actuators in total.
    """
    env = _make_env(QUADPLANE_DEFAULT)
    try:
        drone: Any = env.drones[0]
        matrix = drone.mixer.matrix
        assert matrix.shape == (4, 4)
        assert np.linalg.matrix_rank(matrix, tol=1e-9) == 4

        assert drone.n_lift == 4
        assert drone.n_cruise == 1
        assert drone.n_surf == 5
        assert drone.num_actuators == 10
    finally:
        env.disconnect()


# ===========================================================================
# 3. flight sanity: holds hover altitude, and transitions to forward flight
# ===========================================================================


def test_quadplane_holds_altitude():
    """The quadplane holds its 5 m spawn height on the lift-rotor hover autopilot.

    Spawned at ``(0, 0, 5)`` and commanded in mode 3 with setpoint
    ``[0, 0, 0, 5.0]`` (level attitude, hold z = 5 m), the vehicle must stay
    finite and settle near its spawn altitude: the final height within 0.6 m of
    5.0 m, and it must never sink below 4.0 m across the whole 400-step flight.
    The small steady-state droop is the z-position loop's proportional-only
    offset, exactly as the reference multirotor cascade shows.
    """
    env = _make_env(QUADPLANE_DEFAULT.with_pose((0.0, 0.0, 5.0)))
    try:
        drone: Any = env.drones[0]
        env.set_mode(3)
        env.set_setpoint(0, np.array([0.0, 0.0, 0.0, 5.0]))

        heights = np.empty(400)
        for i in range(400):
            env.step()
            heights[i] = np.asarray(drone.state)[3, 2]

        state = np.asarray(drone.state)
        assert np.all(np.isfinite(state))
        assert abs(state[3, 2] - 5.0) < 0.6
        assert heights.min() >= 4.0
    finally:
        env.disconnect()


def test_quadplane_transitions_to_forward_flight():
    """The quadplane accelerates into forward flight when the cruise pusher runs.

    Spawned at ``(0, 0, 20)``, the vehicle first hovers in mode 3 (setpoint
    ``[0, 0, 0, 20.0]``) for 120 steps, then switches to the raw interface
    (mode -1) with the lift rotors idling at 0.55, the cruise pusher full, and
    the surfaces neutral for 240 steps. The local-frame forward speed
    (``state[2, 1]``, the +y velocity) must rise from near zero to wing-borne
    airspeed: the run must stay finite, the final forward speed must exceed
    8.0 m/s, and it must be strictly greater than the forward speed measured
    right before the mode switch.
    """
    env = _make_env(QUADPLANE_DEFAULT.with_pose((0.0, 0.0, 20.0)))
    try:
        drone: Any = env.drones[0]
        env.set_mode(3)
        env.set_setpoint(0, np.array([0.0, 0.0, 0.0, 20.0]))

        for _ in range(120):
            env.step()
        forward_before_switch = np.asarray(drone.state)[2, 1]

        env.set_mode(-1)
        env.set_setpoint(
            0, np.concatenate([np.full(4, 0.55), np.full(1, 1.0), np.zeros(5)])
        )
        for _ in range(240):
            env.step()

        state = np.asarray(drone.state)
        assert np.all(np.isfinite(state))
        assert state[2, 1] > 8.0
        assert state[2, 1] > forward_before_switch
    finally:
        env.disconnect()


# ===========================================================================
# 4. flight-mode validation
# ===========================================================================


def test_quadplane_rejects_invalid_mode():
    """Selecting an unregistered flight mode raises a ``ValueError``.

    Mode 99 is neither the raw mode (-1), a hover autopilot mode (0..7), nor a
    registered custom-controller id, so ``set_mode`` must reject it.
    """
    env = _make_env(QUADPLANE_DEFAULT)
    try:
        drone: Any = env.drones[0]
        with pytest.raises(ValueError):
            drone.set_mode(99)
    finally:
        env.disconnect()


def test_quadplane_hover_mixer_row_count_validated_on_config():
    """A hover sign mixer needs one row per lift rotor, checked on the config.

    The quadplane has four lift rotors, so a three-row sign mixer cannot mix
    over them and the config is rejected when it is built.
    """
    three_rows = SignMixerConfig(matrix=((0.0, 0.0, 0.0, 1.0),) * 3)
    with pytest.raises(ValidationError, match="one row per rotor"):
        QUADPLANE_DEFAULT.replace({"hover_mixer": three_rows})


# ===========================================================================
# 5. full-trajectory regression vs captured golden fixtures
# ===========================================================================


def test_quadplane_hover_matches_golden():
    """The hover rollout bit-matches its captured golden trajectory.

    The vehicle is driven through the shared :func:`rollout_quadplane_hover` —
    the exact function the fixture was captured with — and every ``state`` /
    ``aux_state`` array must be exactly equal to the stored ``.npz`` golden
    (bit-exact, ``atol == 0``), so the capture script and this test can never
    drift.
    """
    assert_matches_golden("quadplane_hover", rollout_quadplane_hover())


def test_quadplane_transition_matches_golden():
    """The transition rollout bit-matches its captured golden trajectory.

    The vehicle is driven through the shared
    :func:`rollout_quadplane_transition` — the exact function the fixture was
    captured with — and every ``state`` / ``aux_state`` array must be exactly
    equal to the stored ``.npz`` golden (bit-exact, ``atol == 0``), so the
    capture script and this test can never drift.
    """
    assert_matches_golden("quadplane_transition", rollout_quadplane_transition())
