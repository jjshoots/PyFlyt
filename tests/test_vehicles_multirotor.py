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
  history before the hover-thrust feedforward, which 1.0 lacks, changed
  modes 1 to 7). The rollout logic is shared verbatim with the capture script in
  :mod:`golden.rollouts`, so the two can never drift;
- the geometry-derived mixer: its rank, its sign agreement with the
  hand-written motor map, and its controllability rank check;
- the sign mixer's row count, validated on the vehicle config;
- the configured mode controllers;
- the hover-thrust feedforward of the height loops: its value holds the weight
  of every multirotor preset and of the quadplane's lift rotors, it follows
  the rotors of a changed vehicle, and a height hold does not sag.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import rollout_quadx_mode, rollout_quadx_waypoint
from pydantic import ValidationError

from PyFlyt.core.components.motors import BatterySpec, Motors
from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.controllers.base import (
    FlightControllerConfig,
    ModeController,
    ModeControllerConfig,
)
from PyFlyt.core.vehicles.controllers.pid import PIDConfig
from PyFlyt.core.vehicles.multirotor import (
    GeometryMixerConfig,
    Multirotor,
    MultirotorConfig,
    SignMixerConfig,
)
from PyFlyt.core.vehicles.presets import (
    COAX_X8,
    HEX_X,
    OCT_X,
    QUADPLANE_DEFAULT,
    QUADX_CF2X,
    Y6,
)
from PyFlyt.core.vehicles.quadplane import Quadplane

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

    The mutated config is rebuilt through ``resolve``, exercising the full
    serialize -> edit -> deserialize path.
    """
    assert DroneConfig.resolve(QUADX_CF2X.model_dump()).hash == QUADX_CF2X.hash

    dumped = QUADX_CF2X.model_dump()
    dumped["controller"]["z_vel"]["kp"] = [3.0]
    changed = DroneConfig.resolve(dumped)
    assert changed.hash != QUADX_CF2X.hash


def test_pid_gains_length_mismatch_rejected():
    """PID gain vectors of differing lengths are rejected at construction."""
    with pytest.raises(ValidationError, match="must have the same length"):
        PIDConfig(kp=(1.0, 1.0), ki=(0.0,), kd=(0.0, 0.0), lim=(1.0, 1.0))


# ===========================================================================
# 2. full-trajectory regression vs captured golden fixtures
# ===========================================================================


@pytest.mark.parametrize("mode", [-1, 0, 1, 2, 3, 4, 5, 6, 7])
def test_full_trajectory_matches_golden(mode):
    """The new Multirotor matches its captured golden trajectory per mode.

    :data:`QUADX_CF2X` is driven in ``mode`` through a seeded 2.0 ``AviaryConfig``
    and every ``state`` / ``aux_state`` array is required to equal (floats within the
    golden tolerance) the ``.npz`` fixture captured from the current 2.0 stack (bit-exact to 1.0 in
    git history for modes -1 and 0; modes 1 to 7 add the hover-thrust
    feedforward, which 1.0 lacks). The rollout is the shared
    :func:`rollout_quadx_mode`.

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
    geo_config = QUADX_CF2X.replace({"mixer": GeometryMixerConfig()})
    env = _make_env(geo_config)
    try:
        drone: Any = env.drones[0]
        derived = drone.mixer.matrix
        assert derived.shape == (4, 4)
        assert np.linalg.matrix_rank(derived, tol=1e-9) == 4

        sign_mixer = QUADX_CF2X.mixer
        assert isinstance(sign_mixer, SignMixerConfig)
        sign_matrix = np.array(sign_mixer.matrix)
        np.testing.assert_array_equal(np.sign(derived), np.sign(sign_matrix))
    finally:
        env.disconnect()


def test_geometry_mixer_rejects_degenerate_layout():
    """A rank-deficient rotor layout raises ValueError at instantiation.

    Co-locating all four rotors on one link collapses the roll/pitch/thrust
    rows of the allocation matrix, dropping its rank below 4 so the vehicle
    cannot span all four command axes.
    """
    degenerate_rotors = QUADX_CF2X.rotors.replace(
        {"rotors": [r.replace({"link_id": 0}) for r in QUADX_CF2X.rotors.rotors]}
    )
    degenerate = QUADX_CF2X.replace(
        {"mixer": GeometryMixerConfig(), "rotors": degenerate_rotors}
    )
    with pytest.raises(ValueError, match="rank"):
        _make_env(degenerate)


def test_sign_mixer_row_count_validated_on_config():
    """A sign mixer with the wrong row count is rejected at construction.

    The mixer needs one row per rotor. That is a cross-field invariant of the
    vehicle config, so it fails when the config is built, before any simulation
    exists.
    """
    sign_mixer = QUADX_CF2X.mixer
    assert isinstance(sign_mixer, SignMixerConfig)
    short = SignMixerConfig(matrix=sign_mixer.matrix[:-1])
    with pytest.raises(ValidationError, match="one row per rotor"):
        QUADX_CF2X.replace({"mixer": short})


# ===========================================================================
# 3b. opt-in fidelity effects live on the nested rotor array config
# ===========================================================================


def test_multirotor_nested_rotors_config_reaches_motors():
    """The nested ``RotorsConfig`` is the config of the live Motors array.

    The three opt-in rotor effects are fields of the ``RotorsConfig`` nested in
    the vehicle config, so a preset enables them by config alone
    (``QUADX_CF2X.replace({"rotors": ...})``). A default config leaves every
    effect off; an enabled config surfaces on ``drone.motors``.
    """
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
    rotors = QUADX_CF2X.rotors.replace(
        {
            "rotors": [r.replace({"radius": 0.05}) for r in QUADX_CF2X.rotors.rotors],
            "ground_effect": True,
            "rotor_drag_coef": 0.15,
            "battery": BatterySpec(internal_resistance=0.2),
        }
    )
    enabled = QUADX_CF2X.replace({"rotors": rotors})
    env = _make_env(enabled)
    try:
        drone = env.drones[0]
        motors = drone.motors
        assert motors.config is rotors
        assert motors.ground_effect is True
        assert motors.rotor_drag_coef == 0.15
        assert motors.battery is not None
    finally:
        env.disconnect()


# ===========================================================================
# 4. configured mode controllers (1.0-compatible)
# ===========================================================================


class _QuadxPassthroughConfig(ModeControllerConfig):
    """Config of a trivial mode controller emitting a fixed (4,) command."""

    def instantiate(self, control_period: float) -> _Passthrough:
        """Instantiates the live controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            _Passthrough: the live controller.
        """
        return _Passthrough(self, control_period)


class _Passthrough(ModeController):
    """A trivial custom controller emitting a fixed (4,) command."""

    OUTPUT = np.array([0.1, 0.2, 0.3, 0.4])

    def __init__(self, config: _QuadxPassthroughConfig, control_period: float) -> None:
        """Counts resets so the tests can see the controller being selected.

        Args:
            config (_QuadxPassthroughConfig): the config describing this controller.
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
            np.ndarray: the fixed (4,) command.
        """
        return self.OUTPUT.copy()


def test_mode_controller_from_config():
    """A custom controller at id 8 over base mode -1 drives pwm directly.

    A configured mode controller runs first, and with base mode -1 its (4,) output
    becomes the raw pwm with no mixing or saturation.
    """
    config = QUADX_CF2X.replace(
        {"mode_controllers": [_QuadxPassthroughConfig(mode=8, base_mode=-1)]}
    )
    assert DroneConfig.resolve(config.model_dump()) == config

    env = _make_env(config)
    try:
        drone: Any = env.drones[0]
        env.set_mode(8)
        assert drone.mode_controllers[8].resets == 1
        env.step()
        np.testing.assert_array_equal(drone.pwm, _Passthrough.OUTPUT)
    finally:
        env.disconnect()


def test_mode_controller_ids_validated_on_config():
    """Mode controllers must add a new mode over a built-in one.

    A controller on a built-in mode id, two controllers on one id, and a
    controller cascading into a mode the vehicle does not have are each rejected
    when the vehicle config is built.
    """
    with pytest.raises(ValidationError, match="is a built-in mode"):
        QUADX_CF2X.replace(
            {"mode_controllers": [_QuadxPassthroughConfig(mode=7, base_mode=-1)]}
        )

    with pytest.raises(ValidationError, match="two controllers on `mode` 8"):
        QUADX_CF2X.replace(
            {
                "mode_controllers": [
                    _QuadxPassthroughConfig(mode=8, base_mode=-1),
                    _QuadxPassthroughConfig(mode=8, base_mode=0),
                ]
            }
        )

    with pytest.raises(ValidationError, match="is not a built-in mode"):
        QUADX_CF2X.replace(
            {"mode_controllers": [_QuadxPassthroughConfig(mode=8, base_mode=42)]}
        )


def test_unconfigured_mode_rejected():
    """Selecting a mode that is neither built-in nor configured raises."""
    env = _make_env()
    try:
        with pytest.raises(ValueError, match="`mode` must be one of"):
            env.drones[0].set_mode(8)
    finally:
        env.disconnect()


# ===========================================================================
# 5. hover-thrust feedforward of the height loops
# ===========================================================================

_HOVER_PRESETS = [QUADX_CF2X, HEX_X, OCT_X, COAX_X8, Y6]


def _vertical_thrust(pwm: np.ndarray, motors: Motors) -> float:
    """The total vertical thrust of level rotors at the given pwm, N.

    Args:
        pwm (np.ndarray): (num_rotors,) pwm of each rotor.
        motors (Motors): the live rotors.

    Returns:
        float: the sum of the vertical thrust of the rotors.
    """
    rpm = pwm * motors.max_rpm
    return float(
        np.sum(motors.thrust_coef[:, 0] * rpm**2 * motors.thrust_unit[:, 2, 0])
    )


@pytest.mark.parametrize("preset", _HOVER_PRESETS)
def test_hover_thrust_holds_the_weight(preset: MultirotorConfig):
    """The mixed hover thrust of each multirotor preset lifts its weight."""
    env = _make_env(preset)
    try:
        drone = env.drones[0]
        assert isinstance(drone, Multirotor) and drone.controller is not None
        hover = drone.controller.hover_thrust
        assert 0.0 < hover < 1.0
        pwm = drone.mixer.mix(np.array([0.0, 0.0, 0.0, hover]))
        assert _vertical_thrust(pwm, drone.motors) == pytest.approx(
            drone.weight(), rel=1e-9
        )
    finally:
        env.disconnect()


def test_quadplane_hover_thrust_holds_the_weight():
    """The quadplane's lift rotors at the hover thrust lift the whole airframe."""
    env = AviaryConfig(drones=[QUADPLANE_DEFAULT]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        drone = env.drones[0]
        assert isinstance(drone, Quadplane) and drone.controller is not None
        hover = drone.controller.hover_thrust
        pwm = drone.mixer.mix(np.array([0.0, 0.0, 0.0, hover]))
        assert _vertical_thrust(pwm, drone.lift_motors) == pytest.approx(
            drone.weight(), rel=1e-9
        )
    finally:
        env.disconnect()


def test_hover_thrust_follows_the_rotors():
    """Rotors with 1.21 times the thrust coefficient need 1/1.1 the hover thrust."""
    stronger = QUADX_CF2X.replace(
        {
            "rotors": QUADX_CF2X.rotors.replace(
                {
                    "rotors": [
                        r.replace({"thrust_coef": 1.21 * r.thrust_coef})
                        for r in QUADX_CF2X.rotors.rotors
                    ]
                }
            )
        }
    )
    hovers = []
    for config in (QUADX_CF2X, stronger):
        env = _make_env(config)
        try:
            drone = env.drones[0]
            assert isinstance(drone, Multirotor) and drone.controller is not None
            hovers.append(drone.controller.hover_thrust)
        finally:
            env.disconnect()
    assert hovers[1] == pytest.approx(hovers[0] / 1.1, rel=1e-12)


@pytest.mark.parametrize("preset", [QUADX_CF2X, HEX_X])
def test_height_hold_does_not_sag(preset: MultirotorConfig):
    """In mode 7, a vehicle that holds its spawn pose stays within 1 cm of it for 2 s."""
    env = _make_env(preset)
    try:
        env.set_mode(7)
        start = env.state(0)[3, 2]
        heights = []
        for _ in range(240):
            env.step()
            heights.append(env.state(0)[3, 2])
        assert np.max(np.abs(np.array(heights) - start)) < 0.01
    finally:
        env.disconnect()
