"""Tests the bundled airship preset.

Covers :data:`AIRSHIP_DEFAULT` — an
:class:`~PyFlyt.core.vehicles.airship.Airship` that fuses, on one airframe and
entirely from data, one genuinely new physics primitive (a buoyant envelope) with
three reused ones: aerodynamic drag bodies, a pair of thrusters, and a per-thruster
vectoring gimbal.

Covers:

- config round-trip (``model_dump`` -> ``resolve``), stable hashing, and the
  ``airship`` variant name;
- the composed actuator counts (two thrusters -> four actuators);
- flight sanity: the near-neutrally-buoyant craft floats on its envelope, cruises
  forward on common thrust, climbs by vectoring thrust upward, yaws on
  differential thrust, and passively self-rights from a pitched spawn;
- rejection of an invalid flight mode and of a gimbal/thruster count mismatch;
- full-trajectory regression against captured golden fixtures, driven by the same
  rollout functions the fixtures were captured with, so the test and capture can
  never drift.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import rollout_airship_float, rollout_airship_maneuver

from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.airship import AirshipConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.presets import AIRSHIP_DEFAULT

SEED = 42


def _make_env(config: AirshipConfig) -> Aviary:
    """Spawns a headless single-drone 2.0 Aviary seeded deterministically.

    Args:
        config (AirshipConfig): the vehicle config to spawn.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[config]).instantiate(
        np_random=np.random.default_rng(SEED)
    )


# ===========================================================================
# 1. config round-trip, hashing, and variant derivation
# ===========================================================================


def test_airship_variant_and_round_trip():
    """The preset reports its variant and round-trips via DroneConfig.resolve.

    The preset must report the ``airship`` vehicle variant, and rebuilding it from
    its own ``model_dump`` through :meth:`DroneConfig.resolve` must reproduce an
    equal config with an identical stable hash.
    """
    assert AIRSHIP_DEFAULT.variant == "airship"

    restored = DroneConfig.resolve(AIRSHIP_DEFAULT.model_dump())
    assert type(restored) is AirshipConfig
    assert restored == AIRSHIP_DEFAULT
    assert restored.hash == AIRSHIP_DEFAULT.hash


# ===========================================================================
# 2. composed actuator counts
# ===========================================================================


def test_airship_actuator_counts():
    """The two thrusters compose into four raw actuators.

    The standard airship has two vectored thrusters, so the live vehicle must
    report two thrusters and four actuators (two pwms + two gimbal tilts).
    """
    env = _make_env(AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 5.0)))
    try:
        drone: Any = env.drones[0]
        assert drone.num_thrusters == 2
        assert drone.num_actuators == 4
    finally:
        env.disconnect()


# ===========================================================================
# 3. flight sanity: floats, cruises, climbs, yaws, self-rights
# ===========================================================================


def test_airship_floats_on_buoyancy():
    """The near-neutrally-buoyant airship hangs near its 15 m spawn height.

    Spawned at ``(0, 0, 15)`` and commanded in mode 0 with a zero setpoint
    (no thrust), the craft is held aloft by its envelope alone: over 480 steps the
    run must stay finite, the final height must be within 0.5 m of 15.0 m, and it
    must never sink below 14.9 m (the envelope's static lift slightly exceeds the
    vehicle's weight, so it gently rises and never falls).
    """
    env = _make_env(AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 15.0)))
    try:
        drone: Any = env.drones[0]
        env.set_mode(0)
        env.set_setpoint(0, np.zeros(3))

        heights = np.empty(480)
        for i in range(480):
            env.step()
            heights[i] = np.asarray(drone.state)[3, 2]

        state = np.asarray(drone.state)
        assert np.all(np.isfinite(state))
        assert abs(state[3, 2] - 15.0) < 0.5
        assert heights.min() >= 14.9
    finally:
        env.disconnect()


def test_airship_cruises_forward():
    """The airship accelerates forward on common thrust.

    Spawned at ``(0, 0, 15)`` and commanded in mode 0 with setpoint
    ``[0.6, 0, 0]`` (common forward thrust, no yaw, no climb) for 600 steps, the
    local-frame forward speed (``state[2, 0]``, the +x velocity) must rise from
    near zero to cruising airspeed: the run must stay finite, the final forward
    speed must exceed 3.0 m/s, and it must be strictly greater than the forward
    speed measured before the cruise began.
    """
    env = _make_env(AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 15.0)))
    try:
        drone: Any = env.drones[0]
        forward_before = np.asarray(drone.state)[2, 0]

        env.set_mode(0)
        env.set_setpoint(0, np.array([0.6, 0.0, 0.0]))
        for _ in range(600):
            env.step()

        state = np.asarray(drone.state)
        assert np.all(np.isfinite(state))
        assert state[2, 0] > 3.0
        assert state[2, 0] > forward_before
    finally:
        env.disconnect()


def test_airship_climbs_via_thrust_vectoring():
    """The airship climbs when both thrusters vector their thrust upward.

    Spawned at ``(0, 0, 15)`` and commanded in mode 0 with setpoint
    ``[0.7, 0, 0.6]`` (forward thrust with both gimbals tilted up) for 480 steps,
    the redirected thrust must lift the craft well above its spawn: the run must
    stay finite and the final height must exceed 18.0 m.
    """
    env = _make_env(AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 15.0)))
    try:
        drone: Any = env.drones[0]
        env.set_mode(0)
        env.set_setpoint(0, np.array([0.7, 0.0, 0.6]))
        for _ in range(480):
            env.step()

        state = np.asarray(drone.state)
        assert np.all(np.isfinite(state))
        assert state[3, 2] > 18.0
    finally:
        env.disconnect()


def test_airship_yaws_with_differential_thrust():
    """The airship yaws when the two thrusters run at different throttles.

    Spawned at ``(0, 0, 15)`` and commanded in mode 0 with setpoint
    ``[0.5, 0.25, 0]`` (common forward thrust plus a differential yaw command) for
    600 steps, the heading must swing well away from zero: the run must stay finite
    and the absolute heading (``state[1, 2]``, the yaw euler angle) must exceed
    45 degrees.
    """
    env = _make_env(AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 15.0)))
    try:
        drone: Any = env.drones[0]
        env.set_mode(0)
        env.set_setpoint(0, np.array([0.5, 0.25, 0.0]))
        for _ in range(600):
            env.step()

        state = np.asarray(drone.state)
        assert np.all(np.isfinite(state))
        assert abs(np.rad2deg(state[1, 2])) > 45.0
    finally:
        env.disconnect()


def test_airship_self_rights_from_pitch():
    """The airship passively self-rights from a 25 degree pitched spawn.

    Because the buoyant envelope acts above the vehicle's centre of mass, the
    craft is a passive pendulum: spawned pitched 25 degrees
    (``orn = (0, 0.436, 0)``) with a zero command in mode 0, the pitch must decay
    back toward level over 960 steps. The run must stay finite and the absolute
    final pitch (``state[1, 1]``) must be under 5 degrees.
    """
    config = AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 15.0), (0.0, 0.436, 0.0))
    env = _make_env(config)
    try:
        drone: Any = env.drones[0]
        env.set_mode(0)
        env.set_setpoint(0, np.zeros(3))
        for _ in range(960):
            env.step()

        state = np.asarray(drone.state)
        assert np.all(np.isfinite(state))
        assert abs(np.rad2deg(state[1, 1])) < 5.0
    finally:
        env.disconnect()


# ===========================================================================
# 4. flight-mode and config validation
# ===========================================================================


def test_airship_rejects_invalid_mode():
    """Selecting an unregistered flight mode raises a ``ValueError``.

    Mode 99 is neither the raw mode (-1), the compact mixer mode (0), nor a
    registered custom-controller id, so ``set_mode`` must reject it.
    """
    env = _make_env(AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 5.0)))
    try:
        drone: Any = env.drones[0]
        with pytest.raises(ValueError):
            drone.set_mode(99)
    finally:
        env.disconnect()


def test_airship_rejects_gimbal_thruster_mismatch():
    """A gimbal count that differs from the thruster count is rejected.

    The airship vectors every thruster, so it must have exactly one gimbal per
    thruster. Rebuilding the two-thruster preset with only a single gimbal must
    fail config validation.
    """
    data = AIRSHIP_DEFAULT.model_dump()
    # drop one gimbal so the two-thruster airship has only a single gimbal
    data["gimbal"]["gimbals"] = data["gimbal"]["gimbals"][:1]
    with pytest.raises((ValueError,)):
        AirshipConfig.model_validate(data)


# ===========================================================================
# 5. full-trajectory regression vs captured golden fixtures
# ===========================================================================


def test_airship_float_matches_golden():
    """The float rollout bit-matches its captured golden trajectory.

    The vehicle is driven through the shared :func:`rollout_airship_float` — the
    exact function the fixture was captured with — and every ``state`` /
    ``aux_state`` array must be exactly equal to the stored ``.npz`` golden
    (bit-exact, ``atol == 0``), so the capture script and this test can never
    drift.
    """
    assert_matches_golden("airship_float", rollout_airship_float())


def test_airship_maneuver_matches_golden():
    """The maneuver rollout bit-matches its captured golden trajectory.

    The vehicle is driven through the shared :func:`rollout_airship_maneuver` —
    the exact function the fixture was captured with — and every ``state`` /
    ``aux_state`` array must be exactly equal to the stored ``.npz`` golden
    (bit-exact, ``atol == 0``), so the capture script and this test can never
    drift.
    """
    assert_matches_golden("airship_maneuver", rollout_airship_maneuver())
