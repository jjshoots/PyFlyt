"""Tests the ported config-driven fixed-wing aircraft.

Covers:

- config round-trips (``model_dump`` -> ``resolve``), stable content hashing,
  and the auto-derived ``"fixedwing"`` variant for :data:`FIXEDWING_DEFAULT`
  and :data:`ACROWING`;
- full-trajectory bitwise equivalence against PyFlyt 1.0's ``Fixedwing``: two
  headless :class:`~PyFlyt.core.Aviary` instances seeded identically, one on the
  built-in 1.0 ``fixedwing`` drone and one driving the new
  :class:`~PyFlyt.core.vehicles.fixedwing.Fixedwing` through a drone-type
  adapter, stepped through modes -1 and 0 (including a mid-flight setpoint
  change) and compared state-for-state and aux-state-for-aux-state;
- the 1.0-compatible custom-controller escape hatch.

The only stochastic term is motor noise, whose draw
(``np_random.normal(*throttle.shape)``, one scalar per physics step for the
single motor) is byte-identical between the 1.0 and 2.0 ``Motors``, so both
aviaries consume the simulation RNG identically and equivalence is required to
be *exact*, not merely close.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from PyFlyt.core import Aviary
from PyFlyt.core.abstractions.base_controller import ControlClass
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig
from PyFlyt.core.vehicles.fixedwing import ACROWING, FIXEDWING_DEFAULT, FixedwingConfig

SEED = 42
START_POS = np.array([[0.0, 0.0, 10.0]])
START_ORN = np.zeros((1, 3))

# nonzero setpoints exercising every actuator.
#   mode -1: raw [LeftAil, RightAil, HorTail, VertTail, MainWing, Motor]
#   mode 0 : compact [roll, pitch, yaw, thrust]
_SETPOINTS: dict[int, np.ndarray] = {
    -1: np.array([0.1, -0.1, 0.05, -0.05, 0.02, 0.5]),
    0: np.array([0.1, 0.2, -0.15, 0.6]),
}


def _adapter(config: FixedwingConfig):
    """Builds an Aviary drone-type constructor that spawns ``config``.

    The returned callable matches the signature the 1.0 :class:`Aviary` uses to
    construct drones (``(p, start_pos, start_orn, physics_hz, np_random, **kw)``),
    letting the old Aviary drive the new config-instance
    :class:`~PyFlyt.core.vehicles.fixedwing.Fixedwing`.

    Args:
        config (FixedwingConfig): the vehicle config to instantiate per spawn.

    Returns:
        Callable: an Aviary-compatible drone constructor.
    """

    def _construct(p, start_pos, start_orn, physics_hz, np_random, **kwargs):  # noqa: ANN001, ANN003
        posed = config.with_pose(tuple(start_pos), tuple(start_orn))
        return posed.instantiate(
            AviaryContext(p=p, physics_hz=physics_hz, np_random=np_random)
        )

    return _construct


def _make_aviary(mappings: dict[str, Any] | None = None) -> Aviary:
    """Spawns a headless single-drone Aviary seeded deterministically.

    Args:
        mappings (dict[str, Any] | None): optional ``drone_type_mappings``; when
            given, ``"fixedwing"`` is redirected to the mapped constructor.

    Returns:
        Aviary: the running simulation.
    """
    return Aviary(
        start_pos=START_POS,
        start_orn=START_ORN,
        drone_type="fixedwing",
        render=False,
        np_random=np.random.default_rng(SEED),
        drone_type_mappings=mappings,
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

    The mutated config is rebuilt through ``resolve`` (a fresh instance) rather
    than ``model_copy`` — the latter copies the object's ``__dict__``, which
    carries over the ``cached_property`` ``hash`` and would mask the change.
    """
    assert DroneConfig.resolve(FIXEDWING_DEFAULT.model_dump()).hash == (
        FIXEDWING_DEFAULT.hash
    )

    dumped = FIXEDWING_DEFAULT.model_dump()
    dumped["surfaces"][0]["chord"] = 0.999
    changed = DroneConfig.resolve(dumped)
    assert changed.hash != FIXEDWING_DEFAULT.hash


def test_actuation_map_length_validated():
    """A mismatched actuation map is rejected at construction."""
    dumped = FIXEDWING_DEFAULT.model_dump()
    dumped["actuation_map"] = dumped["actuation_map"][:-1]
    with pytest.raises(ValueError, match="one entry per actuator"):
        DroneConfig.resolve(dumped)


# ===========================================================================
# 2. full-trajectory equivalence vs PyFlyt 1.0
# ===========================================================================


@pytest.mark.parametrize("mode", [-1, 0])
def test_full_trajectory_matches_1p0(mode):
    """The new Fixedwing bit-matches 1.0's Fixedwing over a full trajectory.

    Two identically seeded aviaries — one on the built-in 1.0 ``fixedwing``
    drone, one on :data:`FIXEDWING_DEFAULT` via the adapter — are reset, put in
    ``mode`` with the same setpoint, and stepped 120 physics loops. Every
    ``state`` and ``aux_state`` array is required to be exactly equal at every
    step.

    Args:
        mode (int): the flight mode under test.
    """
    old_env = _make_aviary()
    new_env = _make_aviary(mappings={"fixedwing": _adapter(FIXEDWING_DEFAULT)})
    try:
        old_env.reset()
        new_env.reset()
        old_env.set_mode(mode)
        new_env.set_mode(mode)

        setpoint = _SETPOINTS[mode]
        old_env.set_setpoint(0, setpoint.copy())
        new_env.set_setpoint(0, setpoint.copy())

        for _ in range(120):
            old_env.step()
            new_env.step()
            np.testing.assert_array_equal(old_env.state(0), new_env.state(0))
            np.testing.assert_array_equal(old_env.aux_state(0), new_env.aux_state(0))
    finally:
        old_env.disconnect()
        new_env.disconnect()


def test_setpoint_change_midflight_matches_1p0():
    """A mid-flight setpoint change (mode 0) stays bit-exact against 1.0.

    The compact command is changed partway through the run; both drones must
    still agree exactly on state and aux_state, exercising the first-order
    actuation ramps of the surfaces and motor across a command discontinuity.
    """
    old_env = _make_aviary()
    new_env = _make_aviary(mappings={"fixedwing": _adapter(FIXEDWING_DEFAULT)})
    try:
        old_env.reset()
        new_env.reset()
        old_env.set_mode(0)
        new_env.set_mode(0)

        first = np.array([0.15, 0.1, -0.1, 0.7])
        second = np.array([-0.2, -0.15, 0.2, 0.3])

        old_env.set_setpoint(0, first.copy())
        new_env.set_setpoint(0, first.copy())
        for step in range(160):
            if step == 80:
                old_env.set_setpoint(0, second.copy())
                new_env.set_setpoint(0, second.copy())
            old_env.step()
            new_env.step()
            np.testing.assert_array_equal(old_env.state(0), new_env.state(0))
            np.testing.assert_array_equal(old_env.aux_state(0), new_env.aux_state(0))
    finally:
        old_env.disconnect()
        new_env.disconnect()


# ===========================================================================
# 3. custom-controller escape hatch (1.0-compatible)
# ===========================================================================


class _Passthrough(ControlClass):
    """A trivial custom controller emitting a fixed (6,) actuator command."""

    OUTPUT = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    def reset(self) -> None:
        """No internal state to reset."""

    def step(self, state: np.ndarray, setpoint: np.ndarray) -> np.ndarray:
        """Returns the fixed command regardless of inputs.

        Args:
            state (np.ndarray): the vehicle state, unused.
            setpoint (np.ndarray): the setpoint, unused.

        Returns:
            np.ndarray: the fixed (6,) command.
        """
        return self.OUTPUT.copy()


def test_custom_controller_escape_hatch():
    """A custom controller at id 5 over base mode -1 drives the actuators.

    Mirrors 1.0 semantics: a registered controller runs first, and with base
    mode -1 its (6,) output becomes the raw per-actuator command with no
    remapping.
    """
    env = _make_aviary(mappings={"fixedwing": _adapter(FIXEDWING_DEFAULT)})
    try:
        drone: Any = env.drones[0]
        drone.register_controller(
            controller_id=5, controller_constructor=_Passthrough, base_mode=-1
        )
        env.set_mode(5)
        env.step()
        np.testing.assert_array_equal(drone.cmd, _Passthrough.OUTPUT)
    finally:
        env.disconnect()
