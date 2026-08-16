"""Tests the ported generic multirotor and its QuadX cascaded PID controller.

Covers:

- config round-trips (``model_dump`` -> ``resolve``), stable hashing, and
  auto-derived variant names for both :data:`QUADX_CF2X` and its embedded
  :class:`QuadXCascadeConfig`;
- full-trajectory regression against captured GOLDEN fixtures: the new
  :class:`~PyFlyt.core.vehicles.multirotor.Multirotor` is driven through every
  flight mode via a seeded 2.0 :class:`~PyFlyt.core.simulation.AviaryConfig` and
  compared state-for-state and aux-state-for-aux-state against ``.npz`` fixtures
  captured from the current 2.0 stack (proven bit-exact to PyFlyt 1.0 in git
  history). The rollout logic is shared verbatim with the capture script in
  :mod:`golden.rollouts`, so the two can never drift;
- the geometry-derived mixer: its rank, its sign agreement with the
  hand-written motor map, and its controllability rank check;
- the custom-controller escape hatch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import rollout_quadx_mode, rollout_quadx_waypoint

from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.controllers.base import ControlClass, FlightControllerConfig
from PyFlyt.core.vehicles.multirotor import GeometryMixerConfig, MultirotorConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X

SEED = 42


def _make_env(config: MultirotorConfig = QUADX_CF2X) -> Aviary:
    """Spawns a headless single-drone 2.0 Aviary seeded deterministically.

    Args:
        config (MultirotorConfig): the vehicle config to spawn.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[config]).instantiate(
        np_random=np.random.default_rng(SEED)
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
# 2. full-trajectory regression vs captured golden fixtures
# ===========================================================================


@pytest.mark.parametrize("mode", [-1, 0, 1, 2, 3, 4, 5, 6, 7])
def test_full_trajectory_matches_golden(mode):
    """The new Multirotor bit-matches its captured golden trajectory per mode.

    :data:`QUADX_CF2X` is driven in ``mode`` through a seeded 2.0 ``AviaryConfig``
    and every ``state`` / ``aux_state`` array is required to be exactly equal to
    the ``.npz`` fixture captured from the current 2.0 stack (bit-exact to 1.0 in
    git history). The rollout is the shared :func:`rollout_quadx_mode`.

    Args:
        mode (int): the flight mode under test.
    """
    assert_matches_golden(f"quadx_mode_{mode}", rollout_quadx_mode(mode))


def test_waypoint_change_midflight_matches_golden():
    """A mid-flight setpoint change (mode 7) stays bit-exact against the golden.

    Exercises the position/velocity PID integrator state across a waypoint move
    partway through the run, comparing against the captured golden trajectory.
    """
    assert_matches_golden("quadx_waypoint", rollout_quadx_waypoint())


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
    env = _make_env(geo_config)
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
        _make_env(degenerate)


# ===========================================================================
# 3b. opt-in fidelity effects thread from the vehicle config to the motors
# ===========================================================================


def test_multirotor_config_threads_fidelity_to_motors():
    """MultirotorConfig fidelity fields reach the live Motors array.

    The three opt-in rotor effects live on the internal ``RotorsConfig``; the
    vehicle config must forward them so a preset can enable them by config alone
    (``QUADX_CF2X.model_copy(update=...)``). A default config leaves every effect
    off; an enabled config surfaces on ``drone.motors``.
    """
    from PyFlyt.core.components.motors import BatterySpec

    # default: all effects off
    env = _make_env(QUADX_CF2X)
    try:
        drone: Any = env.drones[0]
        motors = drone.motors
        assert motors.ground_effect is False
        assert motors.rotor_drag_coef == 0.0
        assert motors.battery is None
    finally:
        env.disconnect()

    # enabled via config: threaded through to the live motors
    rotors = [r.model_copy(update={"radius": 0.05}) for r in QUADX_CF2X.rotors]
    enabled = QUADX_CF2X.model_copy(
        update={
            "rotors": rotors,
            "ground_effect": True,
            "rotor_drag_coef": 0.15,
            "battery": BatterySpec(internal_resistance=0.2),
        }
    )
    env = _make_env(enabled)
    try:
        drone = env.drones[0]
        motors = drone.motors
        assert motors.ground_effect is True
        assert motors.rotor_drag_coef == 0.15
        assert motors.battery is not None
    finally:
        env.disconnect()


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

    A registered controller runs first, and with base mode -1 its (4,) output
    becomes the raw pwm with no mixing or saturation.
    """
    env = _make_env()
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
