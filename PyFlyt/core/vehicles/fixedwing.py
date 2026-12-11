"""The config-driven fixed-wing aircraft, port of PyFlyt 1.0's ``Fixedwing``.

A fixed-wing plane is described entirely by data: an array of aerodynamic
surfaces (:class:`~PyFlyt.core.components.lifting_surfaces.LiftingSurfacesConfig`)
and an optional array of one (or more) rotors
(:class:`~PyFlyt.core.components.motors.RotorsConfig`; none for a glider),
plus a mode-0 actuation map turning a compact ``[roll, pitch, yaw, thrust]`` command into per-actuator
deflections. The physics and control laws are a verbatim port of 1.0's
``Fixedwing`` (modes -1 and 0 only, plus configured mode controllers); the
2.0 change is construction — config-driven, no YAML/path conventions — with URDF
loading, base state estimation, aux-state assembly, and camera capture inherited
from :class:`~PyFlyt.core.vehicles.base.DroneInstance`.

The bundled 1.0 planes are reproduced as presets in
:mod:`PyFlyt.core.vehicles.presets`:

- :data:`~PyFlyt.core.vehicles.presets.FIXEDWING_DEFAULT` — the plane that
  1.0's ``drone_type="fixedwing"`` loaded, with the same parameters.
- :data:`~PyFlyt.core.vehicles.presets.ACROWING` — the aerobatic plane,
  ``acrowing`` in 1.0: the same class and surface layout, a stronger motor and
  other surface parameters.
- :data:`~PyFlyt.core.vehicles.presets.GLIDER` — an unpowered glider: the
  default airframe without its motor.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import model_validator

from PyFlyt.base.types import FloatArray, FrozenSequence, StrictInt, Vec3
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfaces,
    LiftingSurfacesConfig,
)
from PyFlyt.core.components.motors import Motors, RotorsConfig
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance


class FixedwingConfig(DroneConfig):
    """A generic fixed-wing aircraft described entirely by data.

    Attributes:
        surfaces (LiftingSurfacesConfig): the aerodynamic surfaces; the order
            of its ``surfaces`` list *is* the actuation order — the first
            entries of the actuator command vector, in this order, feed these
            surfaces.
        rotors (None | RotorsConfig): the propelling rotors, appended after the
            surfaces in the actuator command vector (motors last); ``None`` for
            an unpowered glider, whose mode-0 thrust channel then drives
            nothing. The standard plane has exactly one.
        actuation_map (FrozenSequence[tuple[StrictInt, float]]): the mode-0 mapping, one
            ``(source_channel, sign)`` pair per actuator in actuation order
            (surfaces first, motors last). Under mode 0 the actuator command is
            ``setpoint[source_channel] * sign``, where ``setpoint`` is the
            compact ``[roll, pitch, yaw, thrust]`` command. This is 1.0's
            ``surface_assist_ids`` / ``surface_assist_signs`` fused into one
            table and extended to cover the motor(s).
        starting_velocity (Vec3): world-frame linear velocity imparted at reset;
            fixed wings need forward airspeed to fly (1.0 default ``(20, 0, 0)``).
    """

    surfaces: LiftingSurfacesConfig
    rotors: None | RotorsConfig = None
    actuation_map: FrozenSequence[tuple[StrictInt, float]]
    starting_velocity: Vec3 = (20.0, 0.0, 0.0)

    @model_validator(mode="after")
    def _check_actuation_map(self) -> FixedwingConfig:
        """Checks the actuation map has one entry per actuator.

        Returns:
            FixedwingConfig: the validated config.

        Raises:
            ValueError: if ``actuation_map`` does not have exactly
                ``num_actuators`` entries.
        """
        n_surfaces = len(self.surfaces.surfaces)
        n_rotors = 0 if self.rotors is None else len(self.rotors.rotors)
        expected = self.num_actuators
        if len(self.actuation_map) != expected:
            raise ValueError(
                f"`actuation_map` must have one entry per actuator "
                f"({expected} = {n_surfaces} surfaces + "
                f"{n_rotors} rotors), got {len(self.actuation_map)}."
            )
        return self

    @property
    def num_actuators(self) -> int:
        """Surfaces plus rotors: the length of the mode -1 command and of the auxiliary state.

        Returns:
            int: the number of actuators.
        """
        n_rotors = 0 if self.rotors is None else len(self.rotors.rotors)
        return len(self.surfaces.surfaces) + n_rotors

    def builtin_modes(self) -> Sequence[int]:
        """The flight modes this vehicle implements itself.

        Returns:
            Sequence[int]: mode -1 (raw per-actuator commands) and mode 0 (the
                compact ``[roll, pitch, yaw, thrust]`` command).
        """
        return (-1, 0)

    def instantiate(self, ctx: AviaryContext) -> Fixedwing:
        """Instantiates the live fixed-wing aircraft.

        Args:
            ctx (AviaryContext): runtime handles from the aviary.

        Returns:
            Fixedwing: the live vehicle.
        """
        return Fixedwing(self, ctx)


class Fixedwing(DroneInstance):
    """A live fixed-wing aircraft with any surface/rotor layout.

    Flight modes:

    - ``-1``: raw per-actuator commands, one per actuator in actuation order
      (surfaces first, motors last), each in ``[-1, 1]``.
    - ``0``: the compact ``[roll, pitch, yaw, thrust]`` command, expanded to
      per-actuator deflections through the config's ``actuation_map``.
    - the mode of any configured mode controller, cascading into a base mode
      exactly as :class:`~PyFlyt.core.vehicles.multirotor.Multirotor` does.
    """

    def __init__(self, config: FixedwingConfig, ctx: AviaryContext) -> None:
        """Instantiates the lifting surfaces and motors in aux-state order.

        Args:
            config (FixedwingConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        super().__init__(config, ctx)
        self.config: FixedwingConfig = config

        self.lifting_surfaces: LiftingSurfaces = config.surfaces.instantiate(
            self.drone_ctx
        )
        self.motors: None | Motors = (
            config.rotors.instantiate(self.drone_ctx)
            if config.rotors is not None
            else None
        )

        # aux-state order: lifting surfaces first, then motors (mirrors 1.0's
        # `concatenate((lifting_surfaces.get_states(), motors.get_states()))`)
        self.components.append(self.lifting_surfaces)
        if self.motors is not None:
            self.components.append(self.motors)

        self.num_surfaces = len(config.surfaces.surfaces)
        self.num_actuators = config.num_actuators

        # mode-0 actuation map, split into vectorized source/sign arrays
        self.actuation_source = np.array([m[0] for m in config.actuation_map])
        self.actuation_sign = np.array([m[1] for m in config.actuation_map])

        self.starting_velocity = np.asarray(config.starting_velocity)
        self.cmd = np.zeros(self.num_actuators)

    def _reset_hook(self) -> None:
        """Imparts the starting velocity, sets mode 0, and zeros commands."""
        self.p.client.resetBaseVelocity(
            self.Id, self.starting_velocity, [0.0, 0.0, 0.0]
        )
        self.set_mode(0)
        self.cmd = np.zeros(self.num_actuators)

    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        Mode -1 takes raw per-actuator commands; mode 0 takes the compact
        ``[roll, pitch, yaw, thrust]`` command. A mode added by a mode
        controller cascades into one of these base modes.

        Args:
            mode (int): flight mode.

        Raises:
            ValueError: if ``mode`` is neither -1, 0, nor the mode of a
                configured mode controller.
        """
        mode = self._select_mode(mode)

        # preset the setpoint to the base mode's shape (1.0 semantics)
        if mode == -1:
            self.setpoint = np.zeros(self.num_actuators)
        else:
            self.setpoint = np.zeros(4)

    def update_control(self, physics_step: int) -> None:
        """Runs through the controllers.

        Args:
            physics_step (int): the current physics step.
        """
        # skip control if we don't have enough physics steps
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

        # mode -1 means raw per-actuator commands
        if mode == -1:
            self.cmd = np.asarray(setpoint, dtype=float)
            return

        # mode 0 expands the compact command through the actuation map
        self.cmd = setpoint[self.actuation_source] * self.actuation_sign

    def update_physics(self) -> None:
        """Updates the physics of the vehicle: surfaces first, then motors."""
        self.lifting_surfaces.physics_update(self.cmd[: self.num_surfaces])
        if self.motors is not None:
            self.motors.physics_update(self.cmd[self.num_surfaces :])

    def _component_state_update(self, rotation: FloatArray) -> None:
        """Feeds the current rotation to the lifting surfaces.

        Only the lifting surfaces need simulation state (their local surface
        velocities); the motors do not, exactly as in 1.0.

        Args:
            rotation (FloatArray): (3, 3) world-to-local rotation matrix.
        """
        self.lifting_surfaces.state_update(rotation)
