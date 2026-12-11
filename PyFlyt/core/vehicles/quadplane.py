"""The quadplane VTOL: a lift-rotor multirotor fused with a fixed wing.

A quadplane is the honest hybrid of the two vehicles PyFlyt already models. It
composes, on one airframe and entirely from data:

- a group of **lift rotors** (thrust up), flown in hover exactly as a
  :class:`~PyFlyt.core.vehicles.multirotor.Multirotor` is — a mixer maps a
  compact ``[roll, pitch, yaw, thrust]`` command to per-rotor pwm and a cascaded
  PID closes the loop;
- a group of **cruise rotors** (thrust forward) that provide wing-borne
  airspeed;
- an array of **lifting surfaces** (wing, tail, ailerons) that carry the
  aircraft once it is moving.

Flight modes:

- ``-1``: raw per-actuator commands over ``[lift rotors, cruise rotors,
  surfaces]`` in that order — the interface a transition/cruise policy drives.
- ``0..7``: the hover autopilot (identical to the multirotor's built-in modes),
  driving only the lift rotors; the cruise rotors and surfaces are held neutral.

Transition (hover -> wing-borne flight) is deliberately left to the raw
interface: it is a control-research problem, and the reusable contribution here
is the *composed vehicle* — lift-rotor, cruise-rotor, and aerodynamic forces all
acting on one body — not a bespoke transition autopilot.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import model_validator

from PyFlyt.base.types import FloatArray, NonNegativeFloat, Vec3
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfaces,
    LiftingSurfacesConfig,
)
from PyFlyt.core.components.motors import Motors, RotorsConfig
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance
from PyFlyt.core.vehicles.controllers.base import AnyFlightControllerConfig
from PyFlyt.core.vehicles.multirotor import AnyMixerConfig, hover_thrust


class QuadplaneConfig(DroneConfig):
    """A quadplane VTOL described entirely by data.

    Attributes:
        lift_rotors (RotorsConfig): the vertical VTOL rotors; the hover mixer
            and controller act on exactly these, in the order of its ``rotors``
            list.
        cruise_rotors (RotorsConfig): the forward-thrust cruise rotor(s).
        surfaces (LiftingSurfacesConfig): the aerodynamic surfaces.
        hover_mixer (AnyMixerConfig): maps the hover ``[roll, pitch, yaw,
            thrust]`` command to per-lift-rotor pwm.
        hover_controller (None | AnyFlightControllerConfig): the hover flight
            controller (modes 0..7); ``None`` restricts the vehicle to mode -1.
        pwm_floor (NonNegativeFloat): idle-throttle lower pwm bound applied to
            the lift rotors after mixing in hover modes.
        starting_velocity (Vec3): world-frame linear velocity imparted at reset;
            a quadplane starts at hover, so this defaults to zero.
    """

    lift_rotors: RotorsConfig
    cruise_rotors: RotorsConfig
    surfaces: LiftingSurfacesConfig
    hover_mixer: AnyMixerConfig
    hover_controller: None | AnyFlightControllerConfig = None
    pwm_floor: NonNegativeFloat = 0.05
    starting_velocity: Vec3 = (0.0, 0.0, 0.0)

    @model_validator(mode="after")
    def _check_hover_mixer_rotors(self) -> QuadplaneConfig:
        """Requires the hover mixer to be able to mix over the lift rotors.

        Returns:
            QuadplaneConfig: the validated config.

        Raises:
            ValueError: if ``hover_mixer`` rejects ``lift_rotors`` (for example
                a sign mixer whose row count differs from the lift-rotor count).
        """
        self.hover_mixer.check_rotors(self.lift_rotors.rotors)
        return self

    def builtin_modes(self) -> Sequence[int]:
        """The flight modes this vehicle implements itself.

        Returns:
            Sequence[int]: mode -1 (raw per-actuator commands), then the modes
                of the configured hover controller, if any.
        """
        if self.hover_controller is None:
            return (-1,)
        return (-1, *self.hover_controller.valid_modes())

    def instantiate(self, ctx: AviaryContext) -> Quadplane:
        """Instantiates the live quadplane.

        Args:
            ctx (AviaryContext): runtime handles from the aviary.

        Returns:
            Quadplane: the live vehicle.
        """
        return Quadplane(self, ctx)


class Quadplane(DroneInstance):
    """A live quadplane VTOL composing lift rotors, cruise rotors, and a wing."""

    def __init__(self, config: QuadplaneConfig, ctx: AviaryContext) -> None:
        """Instantiates the lift/cruise motor groups, surfaces, mixer, controller.

        Args:
            config (QuadplaneConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        super().__init__(config, ctx)
        self.config: QuadplaneConfig = config

        self.lift_motors: Motors = config.lift_rotors.instantiate(self.drone_ctx)
        self.cruise_motors: Motors = config.cruise_rotors.instantiate(self.drone_ctx)
        self.surfaces: LiftingSurfaces = config.surfaces.instantiate(self.drone_ctx)
        self.mixer = config.hover_mixer.instantiate(
            self.drone_ctx, config.lift_rotors.rotors
        )
        # the lift rotors hold up the whole airframe in hover
        self.controller = (
            config.hover_controller.instantiate(
                self.control_period,
                hover_thrust(self.mixer, self.lift_motors, self.weight()),
            )
            if config.hover_controller is not None
            else None
        )

        # aux-state order: lift rotors, cruise rotors, surfaces
        self.components.append(self.lift_motors)
        self.components.append(self.cruise_motors)
        self.components.append(self.surfaces)

        self.n_lift = len(config.lift_rotors.rotors)
        self.n_cruise = len(config.cruise_rotors.rotors)
        self.n_surf = len(config.surfaces.surfaces)
        self.num_actuators = self.n_lift + self.n_cruise + self.n_surf

        self.starting_velocity = np.asarray(config.starting_velocity)
        self.lift_pwm = np.zeros(self.n_lift)
        self.cruise_pwm = np.zeros(self.n_cruise)
        self.surf_cmd = np.zeros(self.n_surf)

    def _reset_hook(self) -> None:
        """Imparts the starting velocity, sets the default mode, zeros commands."""
        self.p.client.resetBaseVelocity(
            self.Id, self.starting_velocity, [0.0, 0.0, 0.0]
        )
        self.set_mode(0 if self.controller is not None else -1)
        self.lift_pwm = np.zeros(self.n_lift)
        self.cruise_pwm = np.zeros(self.n_cruise)
        self.surf_cmd = np.zeros(self.n_surf)

    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        Mode -1 is raw per-actuator control over ``[lift rotors, cruise rotors,
        surfaces]``; modes 0..7 are the hover autopilot on the lift rotors.

        Args:
            mode (int): flight mode.

        Raises:
            ValueError: if ``mode`` is neither -1, a hover controller mode, nor
                the mode of a configured mode controller.
        """
        mode = self._select_mode(mode)

        if mode == -1:
            self.setpoint = np.zeros(self.num_actuators)
            return

        assert self.controller is not None
        self.setpoint = self.controller.default_setpoint(mode, self.state)
        self.controller.reset(mode)

    def update_control(self, physics_step: int) -> None:
        """Runs the flight control laws at the control looprate.

        Args:
            physics_step (int): the current physics step.
        """
        if physics_step % self.physics_control_ratio != 0:
            return

        # a mode controller, if the mode has one, runs ahead of its base mode
        mode, setpoint = self._cascade_mode_controller()
        if self.mode in self.mode_controllers:
            expected = (self.num_actuators,) if mode == -1 else (4,)
            assert setpoint.shape == expected, (
                f"mode controller outputting wrong shape, expected {expected} "
                f"but got {setpoint.shape}."
            )

        # mode -1: raw per-actuator commands over [lift, cruise, surfaces]
        if mode == -1:
            raw = np.asarray(setpoint, dtype=float)
            self.lift_pwm = raw[: self.n_lift]
            self.cruise_pwm = raw[self.n_lift : self.n_lift + self.n_cruise]
            self.surf_cmd = raw[self.n_lift + self.n_cruise :]
            return

        # hover modes 0..7: cascade + mixer on the lift rotors only
        assert self.controller is not None
        cmd = self.controller.step(mode, self.state, setpoint)
        self.lift_pwm = self._saturate(self.mixer.mix(cmd))
        self.cruise_pwm = np.zeros(self.n_cruise)
        self.surf_cmd = np.zeros(self.n_surf)

    def _saturate(self, pwm: FloatArray) -> FloatArray:
        """Saturates lift-rotor pwm, preserving spread where possible.

        Verbatim of the multirotor's motor-saturation handling: shift the
        command so both the min and max stay within ``[pwm_floor, 1]`` before a
        final clip.

        Args:
            pwm (FloatArray): raw per-lift-rotor pwm from the mixer.

        Returns:
            FloatArray: saturated pwm in ``[pwm_floor, 1]``.
        """
        high, low = np.max(pwm), np.min(pwm)
        if high != low:
            pwm_max, pwm_min = min(high, 1.0), max(low, self.config.pwm_floor)
            add = (pwm_min - low) / (pwm_max - low) * (pwm_max - pwm)
            sub = (high - pwm_max) / (high - pwm_min) * (pwm - pwm_min)
            pwm = pwm + add - sub
        return np.clip(pwm, self.config.pwm_floor, 1.0)

    def update_physics(self) -> None:
        """Applies lift-rotor, cruise-rotor, and aerodynamic forces."""
        self.lift_motors.physics_update(self.lift_pwm)
        self.cruise_motors.physics_update(self.cruise_pwm)
        self.surfaces.physics_update(self.surf_cmd)

    def _component_state_update(self, rotation: FloatArray) -> None:
        """Feeds the current rotation to the lifting surfaces.

        Args:
            rotation (FloatArray): (3, 3) world-to-local rotation matrix.
        """
        self.surfaces.state_update(rotation)
