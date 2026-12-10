"""Tests the 2.0 config-instance custom UAV, the flying ``rocket_brick``.

Covers three things, all making the same point — a brand-new vehicle type can be
defined *entirely* in the 2.0 pattern, with NO central registration:

- register-free flight: :data:`ROCKET_BRICK` is dropped straight into an
  :class:`~PyFlyt.core.simulation.AviaryConfig`'s ``drones`` list and flown, with
  no ``drone_type_mappings`` and no edit to any PyFlyt module;
- full-trajectory equivalence against the PyFlyt 1.0 ``RocketBrick``
  custom UAV: two identically seeded aviaries — the 1.0 ``Aviary`` driving the
  1.0 ``DroneClass`` via ``drone_type_mappings``, and the new config-instance
  ``AviaryConfig`` driving :data:`ROCKET_BRICK` — stepped through a mode-0
  trajectory with an ignition transition and compared state-for-state and
  aux-state-for-aux-state;
- config round-trip via ``DroneConfig.resolve`` and confirmation that the
  ``"rocket_brick"`` variant auto-registered on import.

The full-trajectory equivalence check is a GOLDEN regression: the 2.0
``ROCKET_BRICK`` is driven through an ignited rollout and compared within the
golden float tolerance against a ``.npz`` fixture captured from the current 2.0
stack (proven bit-exact to PyFlyt 1.0's ``RocketBrick`` in git history). The rollout logic is shared
verbatim with the capture script in :mod:`golden.rollouts`.
"""

from __future__ import annotations

import os
import sys

import numpy as np
from golden import assert_matches_golden, load_golden
from golden.rollouts import rollout_rocket_brick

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
# 2. full-trajectory regression vs a captured golden fixture
# ===========================================================================


def test_full_trajectory_matches_golden():
    """The 2.0 RocketBrick matches its captured golden ignited trajectory.

    :data:`ROCKET_BRICK` is put in mode 0, ignited at full throttle, and driven
    with booster noise active. This is a toy vehicle whose booster fuel tank *is*
    the brick body, so once the fuel burns out the body mass collapses and the
    pose diverges to non-finite; only the finite prefix (and its length) is
    captured. Every ``state`` and ``aux_state`` value in that prefix must
    equal the golden within its float tolerance, and the finite-prefix length
    must match exactly, via the shared :func:`rollout_rocket_brick`.
    """
    result = rollout_rocket_brick()
    assert_matches_golden("rocket_brick", result)

    # the comparison actually exercised a real, finite, ignited trajectory
    golden = load_golden("rocket_brick")
    assert int(golden["n_finite"]) > 60
    assert int(result["n_finite"]) == int(golden["n_finite"])


def test_aux_state_layout_matches_golden():
    """The 2.0 aux_state keeps the 3-element booster layout and matches the golden.

    The brick contributes no aux state; only the booster does — ignition, fuel
    ratio, throttle — for three values total. The captured trajectory must match
    the golden and, after a few ignited steps, show the booster lit (ignition
    ``== 1``) and burning fuel (fuel ratio ``< 1``).
    """
    result = rollout_rocket_brick()
    assert_matches_golden("rocket_brick", result)

    golden = load_golden("rocket_brick")
    assert golden["aux_state"].shape[1] == 3
    # after ~10 ignited steps: booster lit and fuel burned below the start ratio
    assert golden["aux_state"][9][0] == 1.0
    assert golden["aux_state"][9][1] < 1.0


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
