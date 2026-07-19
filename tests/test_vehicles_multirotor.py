"""Tests the ported generic multirotor and its QuadX cascaded PID controller.

Covers:

- config round-trips (``model_dump`` -> ``resolve``), stable hashing, and
  auto-derived variant names for both :data:`QUADX_CF2X` and its embedded
  :class:`QuadXCascadeConfig`;
- full-trajectory bitwise equivalence against PyFlyt 1.0's ``QuadX``: two
  headless :class:`~PyFlyt.core.Aviary` instances seeded identically, one on
  the 1.0 ``quadx`` drone and one driving the new
  :class:`~PyFlyt.core.vehicles.multirotor.Multirotor` through a drone-type
  adapter, stepped through every flight mode and compared state-for-state;
- the geometry-derived mixer: its rank, its sign agreement with the
  hand-written 1.0 motor map, and its controllability rank check;
- the 1.0-compatible custom-controller escape hatch.

Both aviaries consume the simulation RNG identically (the only stochastic term
is motor noise, whose draw is byte-identical between the 1.0 and 2.0 ``Motors``),
so equivalence is required to be *exact*, not merely close.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from PyFlyt.core import Aviary
from PyFlyt.core.abstractions.base_controller import ControlClass
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig
from PyFlyt.core.vehicles.controllers.base import FlightControllerConfig
from PyFlyt.core.vehicles.multirotor import GeometryMixerConfig, MultirotorConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X

SEED = 42
START_POS = np.array([[0.0, 0.0, 1.0]])
START_ORN = np.zeros((1, 3))

# a nonzero, small setpoint per mode, respecting that mode's [., ., ., z|vz|T]
# semantics (see QuadXCascade); values are deliberately tiny to stay controllable
_SETPOINTS: dict[int, np.ndarray] = {
    -1: np.array([0.1, 0.1, 0.1, 0.1]),  # raw pwm
    0: np.array([0.02, 0.02, 0.02, 0.5]),  # vp, vq, vr, T
    1: np.array([0.02, 0.02, 0.02, 0.1]),  # p, q, r, vz
    2: np.array([0.02, 0.02, 0.02, 1.1]),  # vp, vq, vr, z
    3: np.array([0.02, 0.02, 0.02, 1.1]),  # p, q, r, z
    4: np.array([0.05, 0.05, 0.02, 1.1]),  # u, v, vr, z
    5: np.array([0.05, 0.05, 0.02, 0.1]),  # u, v, vr, vz
    6: np.array([0.05, 0.05, 0.02, 0.1]),  # vx, vy, vr, vz
    7: np.array([0.05, -0.05, 0.1, 1.1]),  # x, y, r, z
}


def _adapter(config: MultirotorConfig):
    """Builds an Aviary drone-type constructor that spawns ``config``.

    The returned callable matches the signature the 1.0 :class:`Aviary` uses to
    construct drones (``(p, start_pos, start_orn, physics_hz, np_random, **kw)``),
    letting the old Aviary drive the new config-instance
    :class:`~PyFlyt.core.vehicles.multirotor.Multirotor`.

    Args:
        config (MultirotorConfig): the vehicle config to instantiate per spawn.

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
            given, ``"quadx"`` is redirected to the mapped constructor.

    Returns:
        Aviary: the running simulation.
    """
    return Aviary(
        start_pos=START_POS,
        start_orn=START_ORN,
        drone_type="quadx",
        render=False,
        np_random=np.random.default_rng(SEED),
        drone_type_mappings=mappings,
    )


# ===========================================================================
# 1. config round-trip, hashing, and variant derivation
# ===========================================================================


def test_quadx_cf2x_variant_and_round_trip():
    """QUADX_CF2X derives its variants and round-trips via DroneConfig.resolve."""
    assert QUADX_CF2X.variant == "multirotor"
    assert QUADX_CF2X.controller is not None
    assert QUADX_CF2X.controller.variant == "quad_x_cascade"

    restored = DroneConfig.resolve(QUADX_CF2X.model_dump())
    assert type(restored) is MultirotorConfig
    assert restored == QUADX_CF2X
    assert restored.hash == QUADX_CF2X.hash


def test_quadx_cascade_config_round_trip():
    """QuadXCascadeConfig round-trips through FlightControllerConfig.resolve."""
    controller = QUADX_CF2X.controller
    assert controller is not None

    restored = FlightControllerConfig.resolve(controller.model_dump())
    assert restored.variant == "quad_x_cascade"
    assert restored == controller
    assert restored.hash == controller.hash


def test_quadx_cf2x_hash_stable_and_content_sensitive():
    """A stable hash that changes when a gain changes.

    The mutated config is rebuilt through ``resolve`` (a fresh instance) rather
    than ``model_copy`` — the latter copies the object's ``__dict__``, which
    carries over the ``cached_property`` ``hash`` and would mask the change.
    """
    assert DroneConfig.resolve(QUADX_CF2X.model_dump()).hash == QUADX_CF2X.hash

    dumped = QUADX_CF2X.model_dump()
    dumped["controller"]["z_vel"]["kp"] = [3.0]
    changed = DroneConfig.resolve(dumped)
    assert changed.hash != QUADX_CF2X.hash


# ===========================================================================
# 2. full-trajectory equivalence vs PyFlyt 1.0
# ===========================================================================


@pytest.mark.parametrize("mode", [-1, 0, 1, 2, 3, 4, 5, 6, 7])
def test_full_trajectory_matches_1p0(mode):
    """The new Multirotor bit-matches 1.0's QuadX over a full trajectory.

    Two identically seeded aviaries — one on the built-in 1.0 ``quadx`` drone,
    one on :data:`QUADX_CF2X` via the adapter — are reset, put in ``mode`` with
    the same setpoint, and stepped ~120 physics loops. Every ``state`` array is
    required to be exactly equal at every control step.

    Args:
        mode (int): the flight mode under test.
    """
    old_env = _make_aviary()
    new_env = _make_aviary(mappings={"quadx": _adapter(QUADX_CF2X)})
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


def test_waypoint_change_midflight_matches_1p0():
    """A mid-flight setpoint change (mode 7) stays bit-exact against 1.0.

    Exercises the position/velocity PID integrator state: the waypoint is moved
    partway through the run, and both drones must still agree exactly.
    """
    old_env = _make_aviary()
    new_env = _make_aviary(mappings={"quadx": _adapter(QUADX_CF2X)})
    try:
        old_env.reset()
        new_env.reset()
        old_env.set_mode(7)
        new_env.set_mode(7)

        first = np.array([0.2, 0.2, 0.3, 1.2])
        second = np.array([-0.3, 0.1, -0.2, 0.8])

        old_env.set_setpoint(0, first.copy())
        new_env.set_setpoint(0, first.copy())
        for step in range(160):
            if step == 80:
                old_env.set_setpoint(0, second.copy())
                new_env.set_setpoint(0, second.copy())
            old_env.step()
            new_env.step()
            np.testing.assert_array_equal(old_env.state(0), new_env.state(0))
    finally:
        old_env.disconnect()
        new_env.disconnect()


# ===========================================================================
# 3. geometry mixer sanity
# ===========================================================================


def test_geometry_mixer_matches_sign_mixer_signs():
    """The geometry-derived mixer is rank 4 and sign-matches 1.0's motor map.

    The allocation matrix built from the cf2x rotor geometry must be full rank
    (controllable), and its pseudo-inverse's sign pattern must reproduce the
    hand-written 1.0 ``motor_map`` in every roll/pitch/yaw/thrust column.
    """
    geo_config = QUADX_CF2X.model_copy(update={"mixer": GeometryMixerConfig()})
    env = _make_aviary(mappings={"quadx": _adapter(geo_config)})
    try:
        drone: Any = env.drones[0]
        derived = drone.mixer.matrix
        assert derived.shape == (4, 4)
        assert np.linalg.matrix_rank(derived, tol=1e-9) == 4

        sign_matrix = np.array(QUADX_CF2X.mixer.matrix)
        np.testing.assert_array_equal(np.sign(derived), np.sign(sign_matrix))
    finally:
        env.disconnect()


def test_geometry_mixer_rejects_degenerate_layout():
    """A rank-deficient rotor layout raises ValueError at instantiation.

    Co-locating all four rotors on one link collapses the roll/pitch/thrust
    rows of the allocation matrix, dropping its rank below 4 so the vehicle
    cannot span all four command axes.
    """
    degenerate_rotors = [r.model_copy(update={"link_id": 0}) for r in QUADX_CF2X.rotors]
    degenerate = QUADX_CF2X.model_copy(
        update={"mixer": GeometryMixerConfig(), "rotors": degenerate_rotors}
    )
    with pytest.raises(ValueError, match="rank"):
        _make_aviary(mappings={"quadx": _adapter(degenerate)})


# ===========================================================================
# 4. custom-controller escape hatch (1.0-compatible)
# ===========================================================================


class _Passthrough(ControlClass):
    """A trivial custom controller emitting a fixed (4,) command."""

    OUTPUT = np.array([0.1, 0.2, 0.3, 0.4])

    def reset(self) -> None:
        """No internal state to reset."""

    def step(self, state: np.ndarray, setpoint: np.ndarray) -> np.ndarray:
        """Returns the fixed command regardless of inputs.

        Args:
            state (np.ndarray): the vehicle state, unused.
            setpoint (np.ndarray): the setpoint, unused.

        Returns:
            np.ndarray: the fixed (4,) command.
        """
        return self.OUTPUT.copy()


def test_custom_controller_escape_hatch():
    """A custom controller at id 8 over base mode -1 drives pwm directly.

    Mirrors 1.0 semantics: a registered controller runs first, and with base
    mode -1 its (4,) output becomes the raw pwm with no mixing or saturation.
    """
    env = _make_aviary(mappings={"quadx": _adapter(QUADX_CF2X)})
    try:
        drone: Any = env.drones[0]
        drone.register_controller(
            controller_id=8, controller_constructor=_Passthrough, base_mode=-1
        )
        env.set_mode(8)
        env.step()
        np.testing.assert_array_equal(drone.pwm, _Passthrough.OUTPUT)
    finally:
        env.disconnect()
