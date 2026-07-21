"""Tests the 2.0 config-instance custom UAV, the flying ``rocket_brick``.

Covers three things, all making the same point — a brand-new vehicle type can be
defined *entirely* in the 2.0 pattern, with NO central registration:

- register-free flight: :data:`ROCKET_BRICK` is dropped straight into an
  :class:`~PyFlyt.core.simulation.AviaryConfig`'s ``drones`` list and flown, with
  no ``drone_type_mappings`` and no edit to any PyFlyt module;
- full-trajectory bitwise equivalence against the PyFlyt 1.0 ``RocketBrick``
  custom UAV: two identically seeded aviaries — the 1.0 ``Aviary`` driving the
  1.0 ``DroneClass`` via ``drone_type_mappings``, and the new config-instance
  ``AviaryConfig`` driving :data:`ROCKET_BRICK` — stepped through a mode-0
  trajectory with an ignition transition and compared state-for-state and
  aux-state-for-aux-state;
- config round-trip via ``DroneConfig.resolve`` and confirmation that the
  ``"rocket_brick"`` variant auto-registered on import.

The only stochastic term is booster throttle noise, whose RNG draw is
byte-identical between the 1.0 and 2.0 ``Boosters`` (one scalar per physics step,
in the same order), so equivalence is required to be *exact*.
"""

from __future__ import annotations

import os
import sys

import numpy as np
from custom_uavs.rocket_brick import RocketBrick

from PyFlyt.core import Aviary
from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig

# the 2.0 custom UAV lives out-of-tree in examples/, so put it on the path and
# import it exactly as a user would import their own vehicle module.
sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "examples",
            "core",
            "custom_uavs",
        )
    ),
)

from rocket_brick_v2 import ROCKET_BRICK, RocketBrickConfig  # noqa: E402

SEED = 42
START_POS = (0.0, 0.0, 1.0)


# ===========================================================================
# 1. register-free flight through AviaryConfig
# ===========================================================================


def test_register_free_flight():
    """ROCKET_BRICK flies from an AviaryConfig with no central registration.

    The config goes straight into ``AviaryConfig(drones=[...])`` — no
    ``drone_type_mappings``, no registry edit — is ignited, and the brick is
    required to have visibly moved along its ``+y`` thrust axis. Like
    ``test_core.py::test_custom_uav``, this is a toy vehicle: its booster's fuel
    tank *is* the brick body, so once the fuel burns out the body mass collapses
    and the physics eventually diverges. We therefore track the last finite pose,
    which is all we need to prove the brick actually flew.
    """
    env = AviaryConfig(drones=[ROCKET_BRICK.with_pose(START_POS)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        env.set_mode(0)
        start_pos = env.state(0)[3].copy()

        # light the booster (setpoint = [ignition, throttle]) and fly
        env.set_all_setpoints(np.array([[1.0, 1.0]]))
        last_pos = start_pos
        for _ in range(200):
            env.step()
            pos = env.state(0)[3]
            if not np.all(np.isfinite(pos)):
                break
            last_pos = pos.copy()

        # the brick has clearly moved, and moved along its +y thrust axis
        assert np.linalg.norm(last_pos - start_pos) > 1.0
        assert last_pos[1] > start_pos[1] + 1.0
    finally:
        env.disconnect()


# ===========================================================================
# 2. full-trajectory equivalence vs the PyFlyt 1.0 RocketBrick
# ===========================================================================


def _make_old_env() -> Aviary:
    """Spawns the 1.0 RocketBrick in a seeded 1.0 Aviary via drone_type_mappings.

    Returns:
        Aviary: the running 1.0 simulation.
    """
    return Aviary(
        start_pos=np.array([START_POS]),
        start_orn=np.zeros((1, 3)),
        drone_type="rocket_brick",
        drone_type_mappings={"rocket_brick": RocketBrick},
        render=False,
        np_random=np.random.default_rng(SEED),
    )


def _make_new_env() -> Aviary:
    """Spawns ROCKET_BRICK in a seeded 2.0 AviaryConfig-driven Aviary.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[ROCKET_BRICK.with_pose(START_POS)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )


def test_full_trajectory_matches_1p0():
    """The 2.0 RocketBrick bit-matches the 1.0 RocketBrick over a full trajectory.

    Two identically seeded aviaries — the 1.0 ``Aviary`` on the 1.0
    ``DroneClass`` and the 2.0 ``AviaryConfig`` on :data:`ROCKET_BRICK` — are put
    in mode 0, held unignited, then ignited at full throttle at step 50 (an
    ignition transition). Every ``state`` and ``aux_state`` array is required to
    be exactly equal at every step, with booster noise active.

    This is a toy vehicle whose booster fuel tank *is* the brick body, so once
    the fuel burns out the body mass collapses and the pose eventually diverges
    to non-finite. We compare rigorously across that boundary: the finiteness
    *pattern* must match exactly (both diverge at the same step, in the same
    places) and all finite values must be bitwise equal — never leaning on
    ``NaN == NaN`` to pass.
    """
    old_env = _make_old_env()
    new_env = _make_new_env()
    try:
        old_env.set_mode(0)
        new_env.set_mode(0)
        old_env.set_all_setpoints(np.array([[0.0, 0.0]]))
        new_env.set_all_setpoints(np.array([[0.0, 0.0]]))

        saw_finite_ignited_step = False
        for step in range(200):
            if step == 50:
                old_env.set_all_setpoints(np.array([[1.0, 1.0]]))
                new_env.set_all_setpoints(np.array([[1.0, 1.0]]))
            old_env.step()
            new_env.step()

            for old, new in (
                (old_env.state(0), new_env.state(0)),
                (old_env.aux_state(0), new_env.aux_state(0)),
            ):
                old_finite = np.isfinite(old)
                new_finite = np.isfinite(new)
                # exact lockstep even into divergence: same finiteness pattern
                np.testing.assert_array_equal(old_finite, new_finite)
                # and bitwise-equal wherever finite
                np.testing.assert_array_equal(old[old_finite], new[new_finite])

            if step > 60 and np.all(np.isfinite(new_env.state(0))):
                saw_finite_ignited_step = True

        # the comparison actually exercised a real, finite, ignited trajectory
        assert saw_finite_ignited_step
    finally:
        old_env.disconnect()
        new_env.disconnect()


def test_aux_state_layout_matches_1p0():
    """The 2.0 aux_state has 1.0's 3-element booster layout and matches exactly.

    The brick contributes no aux state; only the booster does — ignition, fuel
    ratio, throttle — for three values total. Both drones must agree exactly
    after a few ignited steps.
    """
    old_env = _make_old_env()
    new_env = _make_new_env()
    try:
        old_env.set_mode(0)
        new_env.set_mode(0)
        old_env.set_all_setpoints(np.array([[1.0, 1.0]]))
        new_env.set_all_setpoints(np.array([[1.0, 1.0]]))

        for _ in range(10):
            old_env.step()
            new_env.step()

        assert new_env.aux_state(0).shape == (3,)
        np.testing.assert_array_equal(old_env.aux_state(0), new_env.aux_state(0))
        # the booster is lit and has burned some fuel below the 1.0 start ratio
        assert new_env.aux_state(0)[0] == 1.0
        assert new_env.aux_state(0)[1] < 1.0
    finally:
        old_env.disconnect()
        new_env.disconnect()


# ===========================================================================
# 3. config round-trip and auto-registered variant
# ===========================================================================


def test_config_round_trip_and_variant():
    """The variant auto-registered on import and the config round-trips exactly."""
    # defining RocketBrickConfig was enough to register its variant — no edit to
    # any PyFlyt module, no drone_type_mappings
    assert "rocket_brick" in DroneConfig.__registry__
    assert DroneConfig.__registry__["rocket_brick"] is RocketBrickConfig
    assert ROCKET_BRICK.variant == "rocket_brick"
    assert ROCKET_BRICK.body.variant == "boring_bodies"
    assert ROCKET_BRICK.booster.variant == "boosters"

    restored = DroneConfig.resolve(ROCKET_BRICK.model_dump())
    assert type(restored) is RocketBrickConfig
    assert restored == ROCKET_BRICK
    assert restored.hash == ROCKET_BRICK.hash
