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

from typing import TYPE_CHECKING

import numpy as np

from PyFlyt.base import AnyVariant, NonNegativeFloat, Vec3
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfaces,
    LiftingSurfacesConfig,
    LiftingSurfaceSpec,
)
from PyFlyt.core.components.motors import Motors, RotorsConfig, RotorSpec
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance
from PyFlyt.core.vehicles.controllers.base import FlightControllerConfig
from PyFlyt.core.vehicles.multirotor import MixerConfig

if TYPE_CHECKING:
    AnyMixerConfig = MixerConfig
    AnyFlightControllerConfig = FlightControllerConfig
else:
    AnyMixerConfig = AnyVariant(MixerConfig)
    AnyFlightControllerConfig = AnyVariant(FlightControllerConfig)


class QuadplaneConfig(DroneConfig):
    """A quadplane VTOL described entirely by data.

    Attributes:
        lift_rotors (list[RotorSpec]): the vertical VTOL rotors; the hover mixer
            and controller act on exactly these, in this order.
        cruise_rotors (list[RotorSpec]): the forward-thrust cruise rotor(s).
        surfaces (list[LiftingSurfaceSpec]): the aerodynamic surfaces.
        hover_mixer (AnyMixerConfig): maps the hover ``[roll, pitch, yaw,
            thrust]`` command to per-lift-rotor pwm.
        hover_controller (None | AnyFlightControllerConfig): the hover flight
            controller (modes 0..7); ``None`` restricts the vehicle to mode -1.
        pwm_floor (NonNegativeFloat): idle-throttle lower pwm bound applied to
            the lift rotors after mixing in hover modes.
        starting_velocity (Vec3): world-frame linear velocity imparted at reset;
            a quadplane starts at hover, so this defaults to zero.
    """

    lift_rotors: list[RotorSpec]
    cruise_rotors: list[RotorSpec]
    surfaces: list[LiftingSurfaceSpec]
    hover_mixer: AnyMixerConfig
    hover_controller: None | AnyFlightControllerConfig = None
    pwm_floor: NonNegativeFloat = 0.05
    starting_velocity: Vec3 = (0.0, 0.0, 0.0)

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

        self.lift_motors: Motors = RotorsConfig(rotors=config.lift_rotors).instantiate(
            self.drone_ctx
        )
        self.cruise_motors: Motors = RotorsConfig(
            rotors=config.cruise_rotors
        ).instantiate(self.drone_ctx)
        self.surfaces: LiftingSurfaces = LiftingSurfacesConfig(
            surfaces=config.surfaces
        ).instantiate(self.drone_ctx)
        self.mixer = config.hover_mixer.instantiate(self.drone_ctx, config.lift_rotors)
        self.controller = (
            config.hover_controller.instantiate(self.control_period)
            if config.hover_controller is not None
            else None
        )

        # aux-state order: lift rotors, cruise rotors, surfaces
        self.components.append(self.lift_motors)
        self.components.append(self.cruise_motors)
        self.components.append(self.surfaces)

        self.n_lift = len(config.lift_rotors)
        self.n_cruise = len(config.cruise_rotors)
        self.n_surf = len(config.surfaces)
        self.num_actuators = self.n_lift + self.n_cruise + self.n_surf

        self.starting_velocity = np.asarray(config.starting_velocity)
        self.lift_pwm = np.zeros(self.n_lift)
        self.cruise_pwm = np.zeros(self.n_cruise)
        self.surf_cmd = np.zeros(self.n_surf)

    def _reset_hook(self) -> None:
        """Imparts the starting velocity, sets the default mode, zeros commands."""
        self.p.resetBaseVelocity(self.Id, self.starting_velocity, [0.0, 0.0, 0.0])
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
                a registered custom-controller id.
        """
        valid = {-1} | (
            set(self.controller.valid_modes) if self.controller is not None else set()
        )
        if mode not in valid and mode not in self.registered_controllers:
            raise ValueError(
                f"`mode` must be one of {sorted(valid)} or be registered in "
                f"{self.registered_controllers.keys()=}, got {mode}."
            )

        self.mode = mode

        # custom controllers wrap a base mode
        if mode in self.registered_controllers:
            self.instanced_controllers[mode] = self.registered_controllers[mode]()
            mode = self.registered_base_modes[mode]

        if mode == -1:
            self.setpoint = np.zeros(self.num_actuators)
            return

        assert self.controller is not None
        state = getattr(self, "state", np.zeros((4, 3)))
        self.setpoint = self.controller.default_setpoint(mode, state)
        self.controller.reset(mode)

    def update_control(self, physics_step: int) -> None:
        """Runs the flight control laws at the control looprate.

        Args:
            physics_step (int): the current physics step.
        """
        if physics_step % self.physics_control_ratio != 0:
            return

        setpoint = self.setpoint
        mode = self.mode

        # custom controllers run first if any
        if mode in self.registered_controllers:
            setpoint = self.instanced_controllers[mode].step(self.state, setpoint)
            mode = self.registered_base_modes[mode]
            expected = (self.num_actuators,) if mode == -1 else (4,)
            assert setpoint.shape == expected, (
                f"custom controller outputting wrong shape, expected {expected} "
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

    def _saturate(self, pwm: np.ndarray) -> np.ndarray:
        """Saturates lift-rotor pwm, preserving spread where possible.

        Verbatim of the multirotor's motor-saturation handling: shift the
        command so both the min and max stay within ``[pwm_floor, 1]`` before a
        final clip.

        Args:
            pwm (np.ndarray): raw per-lift-rotor pwm from the mixer.

        Returns:
            np.ndarray: saturated pwm in ``[pwm_floor, 1]``.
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

    def _component_state_update(self, rotation: np.ndarray) -> None:
        """Feeds the current rotation to the lifting surfaces.

        Args:
            rotation (np.ndarray): (3, 3) world-to-local rotation matrix.
        """
        self.surfaces.state_update(rotation)
