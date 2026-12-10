"""An array of brushless-motor-driven propellers at arbitrary drone links.

Beyond the base first-order-lag thrust model (ported verbatim from PyFlyt 1.0),
the array carries four *opt-in* higher-fidelity effects, each off by default so
a default rotor array is bit-identical to 1.0:

- **ground effect** (Cheeseman & Bennett, 1955): thrust augmentation as a rotor
  nears the ground, ``T_ige / T_oge = 1 / (1 - (R / 4z)^2)``;
- **rotor drag** (Faessler et al., 2018, "Differential Flatness of Quadrotor
  Dynamics Subject to Rotor Drag"): a linear in-plane drag force opposing the
  rotor hub's velocity, proportional to rotor speed;
- **battery voltage sag**: a shared bus whose terminal voltage droops under
  current load and as state-of-charge depletes, scaling every rotor's effective
  maximum RPM;
- **rotor faults**: a per-rotor ``RotorFaultSpec`` that, from its onset time on,
  scales the rotor's output or holds its pwm.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field, model_validator

from PyFlyt.base import FrozenModel
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    NonNegativeFloat,
    PositiveFloat,
    StrictBool,
    StrictInt,
    UnitInterval,
    UnitVec3,
)
from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
)
from PyFlyt.core.utils.compile_helpers import jitter


class RotorFaultSpec(FrozenModel):
    """A scheduled fault of one rotor: from `onset` on, the rotor loses thrust or sticks.

    The fault is active at a physics step if the simulation time at the start
    of that step is at least `onset`. A full loss is `effectiveness=0`; a
    partial loss is `0 < effectiveness < 1`; a stuck motor sets `stuck_pwm`.
    The mixer and the flight controller do not see the fault.

    Attributes:
        onset (NonNegativeFloat): simulation time at which the fault starts, s.
        effectiveness (UnitInterval): multiplier on the rotor's thrust, torque
            and rotor drag while the fault is active; 0 is a lost rotor.
        stuck_pwm (None | UnitInterval): if set, the pwm the rotor holds while
            the fault is active, whatever its command.
    """

    onset: NonNegativeFloat
    effectiveness: UnitInterval = 0.0
    stuck_pwm: None | UnitInterval = None

    @model_validator(mode="after")
    def _check_fault_has_effect(self) -> RotorFaultSpec:
        """Rejects a fault that changes nothing.

        Returns:
            RotorFaultSpec: the validated spec.

        Raises:
            ValueError: if ``effectiveness`` is 1 and ``stuck_pwm`` is unset.
        """
        if self.effectiveness == 1.0 and self.stuck_pwm is None:
            raise ValueError(
                "`effectiveness` is 1 and `stuck_pwm` is unset: the fault changes "
                "nothing; lower `effectiveness` or set `stuck_pwm`."
            )
        return self


class RotorSpec(FrozenModel):
    """Physical description of a single motor-driven propeller.

    The maximum RPM can be computed from a thrust target via
    ``max_rpm = sqrt(max_thrust / thrust_coef)``. Counter-rotating rotors
    (producing reversed torque) use negative ``torque_coef`` values, following
    the right-hand rotation rule around ``thrust_unit``.

    Attributes:
        link_id (StrictInt): URDF link ID where this rotor's forces are applied.
        thrust_coef (PositiveFloat): thrust coefficient mapping rpm^2 to thrust.
        torque_coef (float): torque coefficient mapping rpm^2 to axial torque;
            its sign encodes the rotor's spin direction.
        max_rpm (PositiveFloat): maximum RPM at full throttle.
        tau (PositiveFloat): first-order ramp time constant, seconds; must be
            nonzero (``tau = physics_period`` is equivalent to instantaneous).
        noise_ratio (NonNegativeFloat): ratio of noise fluctuation in throttle.
        thrust_unit (UnitVec3): unit vector along which thrust acts, in the
            link frame.
        radius (None | PositiveFloat): rotor disc radius, meters; required only
            when the owning array enables ``ground_effect``.
        fault (None | RotorFaultSpec): an optional scheduled fault of this
            rotor; ``None`` is a healthy rotor.
    """

    link_id: StrictInt
    thrust_coef: PositiveFloat
    torque_coef: float
    max_rpm: PositiveFloat
    tau: PositiveFloat = 0.01
    noise_ratio: NonNegativeFloat = 0.0
    thrust_unit: UnitVec3 = (0.0, 0.0, 1.0)
    radius: None | PositiveFloat = None
    fault: None | RotorFaultSpec = None


class BatterySpec(FrozenModel):
    """A shared battery bus whose voltage sags under load and with depletion.

    The bus terminal-voltage *ratio* (relative to nominal, fully-charged) is
    ``v = clip(soc - internal_resistance * load, min_voltage_ratio, 1)``, where
    ``load`` is the mean rotor throttle (a normalized current proxy) and ``soc``
    is the state of charge. It multiplies every rotor's effective maximum RPM,
    so a heavily-loaded or nearly-empty pack cannot reach full thrust. State of
    charge depletes as ``soc -= discharge_rate * load * dt``.

    Attributes:
        internal_resistance (NonNegativeFloat): voltage-ratio droop per unit
            normalized load (dimensionless); the ``I R`` sag term.
        discharge_rate (NonNegativeFloat): state-of-charge lost per unit load
            per second; ``0`` models an ideal, non-depleting pack.
        min_voltage_ratio (PositiveFloat): floor on the voltage ratio, so a
            sagging pack still turns the rotors; must be in ``(0, 1]``.
    """

    internal_resistance: NonNegativeFloat = 0.0
    discharge_rate: NonNegativeFloat = 0.0
    min_voltage_ratio: PositiveFloat = 0.5

    @model_validator(mode="after")
    def _check_floor(self) -> BatterySpec:
        """Rejects a voltage-ratio floor above the fully-charged nominal.

        Returns:
            BatterySpec: the validated spec.

        Raises:
            ValueError: if ``min_voltage_ratio > 1``.
        """
        if self.min_voltage_ratio > 1.0:
            raise ValueError(
                f"`min_voltage_ratio` must be in (0, 1], got {self.min_voltage_ratio}."
            )
        return self


class RotorsConfig(ComponentConfig):
    """Config for an array of motor-driven propellers.

    Attributes:
        rotors (FrozenSequence[RotorSpec]): one spec per rotor; order defines the
            command (pwm) ordering.
        ground_effect (StrictBool): enable Cheeseman-Bennett ground-effect thrust
            augmentation; requires every rotor to set ``radius``.
        ground_effect_cap (PositiveFloat): upper clamp on the ground-effect
            thrust multiplier, guarding the singularity at ``z -> 0``.
        rotor_drag_coef (NonNegativeFloat): Faessler linear rotor-drag
            coefficient; ``0`` disables the in-plane drag force.
        battery (None | BatterySpec): optional shared battery bus modeling
            voltage sag; ``None`` is an ideal, stiff supply.
    """

    rotors: FrozenSequence[RotorSpec] = Field(min_length=1)
    ground_effect: StrictBool = False
    ground_effect_cap: PositiveFloat = 2.0
    rotor_drag_coef: NonNegativeFloat = 0.0
    battery: None | BatterySpec = None

    @model_validator(mode="after")
    def _check_ground_effect_radii(self) -> RotorsConfig:
        """Requires a rotor radius on every rotor when ground effect is on.

        Returns:
            RotorsConfig: the validated config.

        Raises:
            ValueError: if ``ground_effect`` is set but some rotor omits
                ``radius``.
        """
        if self.ground_effect and any(r.radius is None for r in self.rotors):
            raise ValueError(
                "`ground_effect` requires every rotor to set `radius`, but at "
                "least one rotor left it unset."
            )
        return self

    def instantiate(self, ctx: DroneContext) -> Motors:
        """Instantiates the vectorized motor array.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            Motors: the live component.
        """
        return Motors(self, ctx)


class Motors(ComponentInstance):
    """Simulates an array of brushless motor driven propellers.

    Each motor ramps its throttle through a first-order ODE with time constant
    ``tau``, optionally perturbed by multiplicative noise, then converts RPM to
    thrust and torque quadratically.
    """

    def __init__(self, config: RotorsConfig, ctx: DroneContext) -> None:
        """Stacks the rotor specs into vectorized arrays.

        Args:
            config (RotorsConfig): the config describing this motor array.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        super().__init__(config, ctx)
        rotors = config.rotors

        self.num_motors = len(rotors)
        self.motor_ids = [r.link_id for r in rotors]

        # motor constants, stacked once; trailing axes ease jitted broadcasting
        self.tau = np.array([r.tau for r in rotors])
        self.max_rpm = np.array([r.max_rpm for r in rotors])
        self.thrust_coef = np.array([r.thrust_coef for r in rotors])[..., None]
        self.torque_coef = np.array([r.torque_coef for r in rotors])[..., None]
        self.thrust_unit = np.array([r.thrust_unit for r in rotors])[..., None]
        self.noise_ratio = np.array([r.noise_ratio for r in rotors])

        # opt-in fidelity effects (all no-ops unless enabled in the config)
        self.ground_effect = config.ground_effect
        self.ground_effect_cap = config.ground_effect_cap
        self.rotor_drag_coef = config.rotor_drag_coef
        self.battery = config.battery
        # rotor radius array is only meaningful (and validated present) under
        # ground effect; radius**2 is what the Cheeseman-Bennett factor needs
        if self.ground_effect:
            self.radius_sq = np.array([r.radius for r in rotors]) ** 2
        # unit thrust axis in the flat (num_motors, 3) shape rotor drag needs
        self.thrust_axis = self.thrust_unit[..., 0]

        # opt-in rotor faults: constants stacked once; a healthy rotor never activates
        faults = [r.fault for r in rotors]
        self.has_faults = any(f is not None for f in faults)
        self.fault_onset = np.array([np.inf if f is None else f.onset for f in faults])
        self.fault_effectiveness = np.array(
            [1.0 if f is None else f.effectiveness for f in faults]
        )
        self.fault_stuck = np.array(
            [f is not None and f.stuck_pwm is not None for f in faults]
        )
        self.fault_stuck_pwm = np.array(
            [0.0 if f is None or f.stuck_pwm is None else f.stuck_pwm for f in faults]
        )

    def reset(self) -> None:
        """Reset the motors (and, if present, the battery to full charge)."""
        self.throttle = np.zeros((self.num_motors,))
        self.state_of_charge = 1.0
        self.voltage_ratio = 1.0

    def get_states(self) -> FloatArray:
        """Gets the current state of the components.

        Returns:
            FloatArray: an (num_motors, ) array for the current throttle level
                of each motor.
        """
        return self.throttle.flatten()

    def physics_update(
        self, pwm: FloatArray, rotation: None | FloatArray = None
    ) -> None:
        """Converts motor PWM values to forces, this motor allows negative thrust.

        Args:
            pwm (FloatArray): [num_motors, ] array defining the pwm values of
                each motor from -1 to 1.
            rotation (FloatArray): (num_motors, 3, 3) rotation matrices to
                rotate each motor's thrust axis around, this is readily
                obtained from the `gimbals` component.
        """
        assert np.all(pwm >= -1.0) and np.all(pwm <= 1.0), (
            f"`{pwm=} has values out of bounds of -1.0 and 1.0.`"
        )
        if rotation is not None:
            assert rotation.shape == (
                self.num_motors,
                3,
                3,
            ), f"`rotation` should be of shape (num_motors, 3, 3), got {rotation.shape}"

        # rotor faults: a stuck rotor ignores its command once its fault is
        # active, and an active fault scales the rotor's output below
        fault_scale: None | FloatArray = None
        if self.has_faults:
            pwm, fault_scale = self._fault_pwm_and_scale(pwm)

        # model the motor using first order ODE, y' = T/tau * (setpoint - y)
        self.throttle += (self.ctx.physics_period / self.tau) * (pwm - self.throttle)

        # noise in the motor: per-element zero-mean Gaussian, scaled by throttle
        self.throttle += (
            self.ctx.np_random.normal(size=self.throttle.shape)
            * self.throttle
            * self.noise_ratio
        )

        # battery voltage sag scales the effective max rpm the rotors can reach
        max_rpm = self.max_rpm if self.battery is None else self._sagged_max_rpm()

        # resolve the (possibly gimbal-vectored) thrust axis in numpy: numba
        # cannot do the batched (n, 3, 3) @ (n, 3, 1) matmul, and Boosters
        # vector their thrust axis the same way.
        if rotation is None:
            thrust_axis = self.thrust_axis
        else:
            thrust_axis = (rotation @ self.thrust_unit)[..., 0]

        # compute thrust and torque in jitted manner
        (thrust, torque) = self._jitted_compute_thrust_torque(
            self.throttle,
            max_rpm,
            thrust_axis,
            self.thrust_coef,
            self.torque_coef,
        )

        # ground effect augments each rotor's thrust as it nears the ground
        if self.ground_effect:
            thrust = thrust * self._ground_effect_factors()[..., None]

        # an active rotor fault scales that rotor's thrust and torque
        if fault_scale is not None:
            thrust, torque = thrust * fault_scale, torque * fault_scale

        # apply the forces
        for idx, thr, tor in zip(self.motor_ids, thrust, torque):
            self.ctx.p.applyExternalForce(
                self.ctx.uav_id, idx, thr, [0.0, 0.0, 0.0], self.ctx.p.LINK_FRAME
            )
            self.ctx.p.applyExternalTorque(
                self.ctx.uav_id, idx, tor, self.ctx.p.LINK_FRAME
            )

        # Faessler linear rotor drag: an in-plane force opposing hub motion
        if self.rotor_drag_coef > 0.0:
            drag = self._rotor_drag_forces()
            if fault_scale is not None:
                drag = drag * fault_scale
            for idx, force in zip(self.motor_ids, drag):
                self.ctx.p.applyExternalForce(
                    self.ctx.uav_id, idx, force, [0.0, 0.0, 0.0], self.ctx.p.LINK_FRAME
                )

    def _fault_pwm_and_scale(self, pwm: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Applies the active rotor faults to the commanded pwm.

        A rotor whose fault is active and stuck ignores its command and holds
        its stuck pwm; every active fault scales that rotor's output by its
        effectiveness.

        Args:
            pwm (FloatArray): (num_motors,) commanded pwm values.

        Returns:
            tuple[FloatArray, FloatArray]: the (num_motors,) pwm after stuck
                overrides, and the (num_motors, 1) output scale.
        """
        fault_active = self.ctx.p.elapsed_time >= self.fault_onset
        pwm = np.where(fault_active & self.fault_stuck, self.fault_stuck_pwm, pwm)
        fault_scale = np.where(fault_active, self.fault_effectiveness, 1.0)[..., None]
        return pwm, fault_scale

    def _sagged_max_rpm(self) -> FloatArray:
        """Effective per-rotor max RPM after battery voltage sag.

        Advances the state of charge and computes the terminal-voltage ratio
        under the current mean-throttle load, then scales the nominal max RPM.

        Returns:
            FloatArray: (num_motors,) effective maximum RPM this step.
        """
        assert self.battery is not None
        load = float(np.mean(self.throttle))
        self.voltage_ratio = float(
            np.clip(
                self.state_of_charge - self.battery.internal_resistance * load,
                self.battery.min_voltage_ratio,
                1.0,
            )
        )
        self.state_of_charge = max(
            0.0,
            self.state_of_charge
            - self.battery.discharge_rate * load * self.ctx.physics_period,
        )
        return self.max_rpm * self.voltage_ratio

    def _ground_effect_factors(self) -> FloatArray:
        """Per-rotor Cheeseman-Bennett thrust multipliers from rotor heights.

        Reads each rotor link's world height ``z`` and returns
        ``1 / (1 - (R / 4z)^2)`` clamped to ``[1, ground_effect_cap]``; well
        above the ground the factor tends to 1 (no effect).

        Returns:
            FloatArray: (num_motors,) thrust multipliers, all >= 1.
        """
        link_states = self.ctx.p.getLinkStates(self.ctx.uav_id, self.motor_ids)
        heights = np.array([state[0][2] for state in link_states])
        # ratio (R / 4z)^2; guard z -> 0 by flooring it, the cap handles the rest
        ratio_sq = self.radius_sq / (4.0 * np.maximum(heights, 1e-6)) ** 2
        factors = np.where(
            ratio_sq < 1.0, 1.0 / (1.0 - ratio_sq), self.ground_effect_cap
        )
        return np.clip(factors, 1.0, self.ground_effect_cap)

    def _rotor_drag_forces(self) -> FloatArray:
        """Per-rotor Faessler linear rotor-drag forces, in each link's frame.

        The drag opposes the in-plane (perpendicular to the thrust axis)
        component of the rotor hub's velocity and scales with rotor speed
        (throttle): ``F = -k * throttle * v_in_plane``. Wind is included when the
        aviary provides a wind field.

        Returns:
            FloatArray: (num_motors, 3) drag forces in the link frame.
        """
        link_states = self.ctx.p.getLinkStates(
            self.ctx.uav_id, self.motor_ids, computeLinkVelocity=True
        )
        world_vel = np.array([state[-2] for state in link_states])
        if self.ctx.p.wind_field is not None:
            world_pos = np.array([state[0] for state in link_states])
            world_vel = world_vel - self.ctx.p.wind_field(
                self.ctx.p.elapsed_time, world_pos
            )

        # rotate each hub velocity into its link frame
        local_vel = np.empty_like(world_vel)
        for i, state in enumerate(link_states):
            rot = np.array(self.ctx.p.getMatrixFromQuaternion(state[1])).reshape(3, 3)
            local_vel[i] = rot.T @ world_vel[i]

        # keep only the component in the rotor plane (drop the thrust-axis part)
        axial = np.sum(local_vel * self.thrust_axis, axis=1, keepdims=True)
        in_plane = local_vel - axial * self.thrust_axis
        return -self.rotor_drag_coef * self.throttle[..., None] * in_plane

    @staticmethod
    @jitter
    def _jitted_compute_thrust_torque(
        throttle: FloatArray,
        max_rpm: FloatArray,
        thrust_axis: FloatArray,
        thrust_coef: FloatArray,
        torque_coef: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Computes the thrusts and torques for the array of motors.

        Args:
            throttle (FloatArray): throttle from self
            max_rpm (FloatArray): max_rpm from self
            thrust_axis (FloatArray): (num_motors, 3) resolved thrust axis, with
                any gimbal rotation already applied by the caller
            thrust_coef (FloatArray): thrust_coef from self
            torque_coef (FloatArray): torque_coef from self

        Returns:
            tuple[FloatArray, FloatArray]:
        """
        # throttle to rpm
        rpm = (throttle * max_rpm)[..., None]

        # rpm to thrust and torque
        rpm_const = (rpm**2) * np.sign(rpm) * thrust_axis
        thrust = rpm_const * thrust_coef
        torque = rpm_const * torque_coef

        return thrust, torque
