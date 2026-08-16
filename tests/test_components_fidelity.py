"""Tests the three opt-in rotor fidelity effects on the 2.0 motor array.

Each effect lives on :class:`~PyFlyt.core.components.motors.RotorsConfig`, is off
by default, and is verified here on two levels:

- **unit level**: the live :class:`~PyFlyt.core.components.motors.Motors`
  exposes ``_ground_effect_factors``, ``_rotor_drag_forces``, and
  ``_sagged_max_rpm``; these are driven directly against a headless, seeded
  aviary and checked against hand-verified ground-truth values, together with
  the pydantic validation that guards their configuration;
- **regression level**: three seeded drone-level rollouts (mode 6, noise zeroed)
  are compared bit-for-bit against captured golden fixtures via the shared
  :mod:`golden.rollouts` functions, so the recorded trajectories can never drift.
"""

from __future__ import annotations

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import (
    rollout_fidelity_battery_sag,
    rollout_fidelity_ground_effect,
    rollout_fidelity_rotor_drag,
)

from PyFlyt.core.components.base import DroneContext
from PyFlyt.core.components.motors import BatterySpec, Motors, RotorsConfig, RotorSpec
from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X

# seed shared by every headless aviary spun up here; the fidelity methods under
# test never draw from it, so it only fixes the (irrelevant) spawn jitter
_SEED = 42
# a stable rotor radius; the Cheeseman-Bennett factor at rotor height z is
# 1 / (1 - (radius / 4z)^2)
_RADIUS = 0.05


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _quadx_env(pose: tuple[float, float, float]) -> AviaryConfig:
    """Spawns a single seeded, headless ``QUADX_CF2X`` at ``pose``.

    Args:
        pose (tuple[float, float, float]): the spawn position.

    Returns:
        Aviary: the running aviary; the caller must ``disconnect`` it.
    """
    return AviaryConfig(drones=[QUADX_CF2X.with_pose(pose)]).instantiate(
        np_random=np.random.default_rng(_SEED)
    )


def _motor_ctx(env: AviaryConfig) -> DroneContext:
    """Builds a DroneContext bound to the aviary's sole spawned drone.

    Args:
        env (Aviary): the running aviary holding exactly one drone.

    Returns:
        DroneContext: a runtime context for a standalone motor array.
    """
    drone = env.drones[0]
    return DroneContext(
        p=env,
        uav_id=drone.Id,
        physics_period=1.0 / env.physics_hz,
        np_random=np.random.default_rng(0),
    )


def _ground_effect_factors_at(height: float, cap: float = 2.0) -> np.ndarray:
    """Returns the ground-effect thrust multipliers for a quadx spawned at ``height``.

    The cf2x rotor links sit at the spawn height, so ``height`` is the rotor
    height fed into the Cheeseman-Bennett factor.

    Args:
        height (float): spawn (and thus rotor) height in meters.
        cap (float): the ground-effect thrust-multiplier clamp.

    Returns:
        np.ndarray: (num_motors,) per-rotor thrust multipliers.
    """
    env = _quadx_env((0.0, 0.0, height))
    try:
        rotors = [r.model_copy(update={"radius": _RADIUS}) for r in QUADX_CF2X.rotors]
        motors = RotorsConfig(
            rotors=rotors, ground_effect=True, ground_effect_cap=cap
        ).instantiate(_motor_ctx(env))
        return motors._ground_effect_factors()
    finally:
        env.disconnect()


# ===========================================================================
# 1. ground effect
# ===========================================================================


def test_ground_effect_factor_matches_cheeseman_bennett():
    """The factor equals the closed-form value near ground and unity up high."""
    near = _ground_effect_factors_at(0.1)
    far = _ground_effect_factors_at(5.0)

    expected_near = 1.0 / (1.0 - (_RADIUS / (4.0 * 0.1)) ** 2)
    assert near == pytest.approx(expected_near, rel=1e-3)
    assert far == pytest.approx(1.0, rel=1e-3)


def test_ground_effect_decreases_monotonically_with_height():
    """Higher rotors feel weaker ground effect: the factor shrinks with altitude."""
    heights = [0.05, 0.1, 0.5, 1.0, 5.0]
    factors = [float(_ground_effect_factors_at(h)[0]) for h in heights]
    assert all(a > b for a, b in zip(factors, factors[1:]))


def test_ground_effect_factor_never_below_one():
    """Ground effect only augments thrust: every factor is at least 1.0."""
    for height in (0.05, 0.25, 2.0, 10.0):
        assert np.all(_ground_effect_factors_at(height) >= 1.0)


def test_ground_effect_cap_clamps_at_very_low_altitude():
    """Skimming the ground, the singular factor is clamped to the cap."""
    factors = _ground_effect_factors_at(0.01, cap=2.0)
    assert np.all(factors <= 2.0)
    assert factors == pytest.approx(2.0)


def test_ground_effect_requires_radius_on_every_rotor():
    """Enabling ground effect without a rotor radius is rejected at config time."""
    rotors = [
        RotorSpec(link_id=0, thrust_coef=1e-9, torque_coef=1e-11, max_rpm=1000)
    ]
    with pytest.raises(ValueError, match="radius"):
        RotorsConfig(rotors=rotors, ground_effect=True)


# ===========================================================================
# 2. rotor drag
# ===========================================================================


def _drag_forces(coef: float, velocity: list[float]) -> np.ndarray:
    """Returns the per-rotor drag forces at throttle 0.5 under a base velocity.

    Args:
        coef (float): the Faessler rotor-drag coefficient.
        velocity (list[float]): the base linear velocity to impose.

    Returns:
        np.ndarray: (num_motors, 3) per-rotor drag forces in the link frame.
    """
    env = _quadx_env((0.0, 0.0, 1.0))
    try:
        rotors = [r.model_copy(update={"noise_ratio": 0.0}) for r in QUADX_CF2X.rotors]
        motors = RotorsConfig(rotors=rotors, rotor_drag_coef=coef).instantiate(
            _motor_ctx(env)
        )
        motors.reset()
        motors.throttle = np.full(motors.num_motors, 0.5)
        env.resetBaseVelocity(env.drones[0].Id, velocity, [0.0, 0.0, 0.0])
        return motors._rotor_drag_forces()
    finally:
        env.disconnect()


def test_rotor_drag_is_zero_at_rest():
    """With no hub motion there is no in-plane velocity, hence no drag."""
    drag = _drag_forces(0.5, [0.0, 0.0, 0.0])
    assert np.allclose(drag, 0.0)


def test_rotor_drag_opposes_forward_velocity():
    """A forward hub velocity yields a backward drag with the verified magnitude."""
    drag = _drag_forces(0.5, [10.0, 0.0, 0.0])
    assert np.all(drag[:, 0] < 0.0)
    assert drag[:, 0].mean() == pytest.approx(-2.5, rel=1e-3)


def test_rotor_drag_scales_linearly_with_coefficient():
    """Doubling the drag coefficient doubles the drag force."""
    single = _drag_forces(0.5, [10.0, 0.0, 0.0])
    double = _drag_forces(1.0, [10.0, 0.0, 0.0])
    assert np.allclose(double, 2.0 * single)


# ===========================================================================
# 3. battery voltage sag
# ===========================================================================


def _battery_motors(env: AviaryConfig, **battery_kwargs) -> Motors:
    """Instantiates a reset, battery-backed quadx motor array on ``env``.

    Args:
        env (Aviary): the running aviary to bind the motors to.
        **battery_kwargs: fields forwarded to :class:`BatterySpec`.

    Returns:
        Motors: the reset live motor array with a shared battery bus.
    """
    motors = RotorsConfig(
        rotors=QUADX_CF2X.rotors, battery=BatterySpec(**battery_kwargs)
    ).instantiate(_motor_ctx(env))
    motors.reset()
    return motors


def test_battery_voltage_ratio_sags_under_load():
    """A fresh pack under 0.8 load droops to the resistive sag value 1 - IR."""
    env = _quadx_env((0.0, 0.0, 1.0))
    try:
        motors = _battery_motors(
            env, internal_resistance=0.3, discharge_rate=0.05, min_voltage_ratio=0.4
        )
        motors.throttle = np.full(motors.num_motors, 0.8)
        motors._sagged_max_rpm()
        assert motors.voltage_ratio == pytest.approx(0.76)
    finally:
        env.disconnect()


def test_battery_state_of_charge_depletes_monotonically():
    """Repeated loaded steps strictly deplete the state of charge and voltage."""
    env = _quadx_env((0.0, 0.0, 1.0))
    try:
        motors = _battery_motors(
            env, internal_resistance=0.3, discharge_rate=0.05, min_voltage_ratio=0.4
        )
        socs, voltages = [], []
        for _ in range(20):
            motors.throttle = np.full(motors.num_motors, 0.8)
            motors._sagged_max_rpm()
            socs.append(motors.state_of_charge)
            voltages.append(motors.voltage_ratio)

        assert all(a > b for a, b in zip(socs, socs[1:]))
        assert socs[-1] < 1.0
        # after the first (soc == 1) step the sag deepens as charge falls
        assert all(a > b for a, b in zip(voltages[1:], voltages[2:]))
    finally:
        env.disconnect()


def test_battery_voltage_floored_at_minimum_under_extreme_load():
    """A crushing sag cannot drive the voltage ratio below its configured floor."""
    env = _quadx_env((0.0, 0.0, 1.0))
    try:
        motors = _battery_motors(
            env, internal_resistance=5.0, discharge_rate=0.05, min_voltage_ratio=0.4
        )
        motors.throttle = np.full(motors.num_motors, 0.8)
        motors._sagged_max_rpm()
        assert motors.voltage_ratio == pytest.approx(0.4)
    finally:
        env.disconnect()


def test_battery_zero_discharge_holds_full_charge_but_still_sags():
    """A non-depleting pack keeps soc at 1.0 yet still sags under load."""
    env = _quadx_env((0.0, 0.0, 1.0))
    try:
        motors = _battery_motors(
            env, internal_resistance=0.3, discharge_rate=0.0, min_voltage_ratio=0.4
        )
        for _ in range(10):
            motors.throttle = np.full(motors.num_motors, 0.8)
            motors._sagged_max_rpm()
        assert motors.state_of_charge == pytest.approx(1.0)
        assert motors.voltage_ratio == pytest.approx(0.76)
    finally:
        env.disconnect()


def test_battery_spec_rejects_floor_above_nominal():
    """A voltage-ratio floor above the fully-charged nominal is rejected."""
    with pytest.raises(ValueError, match="min_voltage_ratio"):
        BatterySpec(min_voltage_ratio=1.5)


# ===========================================================================
# 4. default-off invariance
# ===========================================================================


def test_fidelity_effects_are_off_by_default():
    """A plain rotor array carries none of the opt-in fidelity effects."""
    cfg = RotorsConfig(
        rotors=[
            RotorSpec(link_id=0, thrust_coef=1e-9, torque_coef=1e-11, max_rpm=1000)
        ]
    )
    assert cfg.battery is None
    assert cfg.ground_effect is False
    assert cfg.rotor_drag_coef == 0.0


# ===========================================================================
# 5. drone-level golden regression
# ===========================================================================


def test_fidelity_ground_effect_matches_golden():
    """A ground-effect quadx flight bit-matches its captured golden trajectory."""
    assert_matches_golden("fidelity_ground_effect", rollout_fidelity_ground_effect())


def test_fidelity_rotor_drag_matches_golden():
    """A rotor-drag quadx flight bit-matches its captured golden trajectory."""
    assert_matches_golden("fidelity_rotor_drag", rollout_fidelity_rotor_drag())


def test_fidelity_battery_sag_matches_golden():
    """A battery-sag quadx flight bit-matches its captured golden trajectory."""
    assert_matches_golden("fidelity_battery_sag", rollout_fidelity_battery_sag())
