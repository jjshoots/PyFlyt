"""An array of brushless-motor-driven propellers at arbitrary drone links."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveFloat

from PyFlyt.base import UnitVec3
from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
)
from PyFlyt.core.utils.compile_helpers import jitter


class RotorSpec(BaseModel):
    """Physical description of a single motor-driven propeller.

    The maximum RPM can be computed from a thrust target via
    ``max_rpm = sqrt(max_thrust / thrust_coef)``. Counter-rotating rotors
    (producing reversed torque) use negative ``torque_coef`` values, following
    the right-hand rotation rule around ``thrust_unit``.

    Attributes:
        link_id (int): URDF link ID where this rotor's forces are applied.
        thrust_coef (PositiveFloat): thrust coefficient mapping rpm^2 to thrust.
        torque_coef (float): torque coefficient mapping rpm^2 to axial torque;
            its sign encodes the rotor's spin direction.
        max_rpm (PositiveFloat): maximum RPM at full throttle.
        tau (PositiveFloat): first-order ramp time constant, seconds; must be
            nonzero (``tau = physics_period`` is equivalent to instantaneous).
        noise_ratio (NonNegativeFloat): ratio of noise fluctuation in throttle.
        thrust_unit (UnitVec3): unit vector along which thrust acts, in the
            link frame.
    """

    link_id: int
    thrust_coef: PositiveFloat
    torque_coef: float
    max_rpm: PositiveFloat
    tau: PositiveFloat = 0.01
    noise_ratio: NonNegativeFloat = 0.0
    thrust_unit: UnitVec3 = (0.0, 0.0, 1.0)


class RotorsConfig(ComponentConfig):
    """Config for an array of motor-driven propellers.

    Attributes:
        rotors (list[RotorSpec]): one spec per rotor; order defines the
            command (pwm) ordering.
    """

    rotors: list[RotorSpec] = Field(min_length=1)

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

    def reset(self) -> None:
        """Reset the motors."""
        self.throttle = np.zeros((self.num_motors,))

    def get_states(self) -> np.ndarray:
        """Gets the current state of the components.

        Returns:
            np.ndarray: an (num_motors, ) array for the current throttle level
                of each motor.
        """
        return self.throttle.flatten()

    def physics_update(
        self, pwm: np.ndarray, rotation: None | np.ndarray = None
    ) -> None:
        """Converts motor PWM values to forces, this motor allows negative thrust.

        Args:
            pwm (np.ndarray): [num_motors, ] array defining the pwm values of
                each motor from -1 to 1.
            rotation (np.ndarray): (num_motors, 3, 3) rotation matrices to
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

        # model the motor using first order ODE, y' = T/tau * (setpoint - y)
        self.throttle += (self.ctx.physics_period / self.tau) * (pwm - self.throttle)

        # noise in the motor: per-element zero-mean Gaussian, scaled by throttle
        self.throttle += (
            self.ctx.np_random.normal(size=self.throttle.shape)
            * self.throttle
            * self.noise_ratio
        )

        # compute thrust and torque in jitted manner
        (thrust, torque) = self._jitted_compute_thrust_torque(
            rotation,
            self.throttle,
            self.max_rpm,
            self.thrust_unit,
            self.thrust_coef,
            self.torque_coef,
        )

        # apply the forces
        for idx, thr, tor in zip(self.motor_ids, thrust, torque):
            self.ctx.p.applyExternalForce(
                self.ctx.uav_id, idx, thr, [0.0, 0.0, 0.0], self.ctx.p.LINK_FRAME
            )
            self.ctx.p.applyExternalTorque(
                self.ctx.uav_id, idx, tor, self.ctx.p.LINK_FRAME
            )

    @staticmethod
    @jitter
    def _jitted_compute_thrust_torque(
        rotation: None | np.ndarray,
        throttle: np.ndarray,
        max_rpm: np.ndarray,
        thrust_unit: np.ndarray,
        thrust_coef: np.ndarray,
        torque_coef: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes the thrusts and torques for the array of motors.

        Args:
            rotation (None | np.ndarray): rotation
            throttle (np.ndarray): throttle from self
            max_rpm (np.ndarray): max_rpm from self
            thrust_unit (np.ndarray): thrust_unit from self
            thrust_coef (np.ndarray): thrust_coef from self
            torque_coef (np.ndarray): torque_coef from self

        Returns:
            tuple[np.ndarray, np.ndarray]:
        """
        # throttle to rpm
        rpm = (throttle * max_rpm)[..., None]

        # handle rotation, `[..., 0]` is basically squeeze but numba friendly
        if rotation is not None:
            thrust_unit = (rotation @ thrust_unit)[..., 0]
        else:
            thrust_unit = thrust_unit[..., 0]

        # rpm to thrust and torque
        rpm_const = (rpm**2) * np.sign(rpm) * thrust_unit
        thrust = rpm_const * thrust_coef
        torque = rpm_const * torque_coef

        return thrust, torque
