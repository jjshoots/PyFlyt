"""The config-driven fixed-wing aircraft, port of PyFlyt 1.0's ``Fixedwing``.

A fixed-wing plane is described entirely by data: an ordered list of aerodynamic
:class:`~PyFlyt.core.components.lifting_surfaces.LiftingSurfaceSpec` and one (or
more) :class:`~PyFlyt.core.components.motors.RotorSpec`, plus a mode-0 actuation
map turning a compact ``[roll, pitch, yaw, thrust]`` command into per-actuator
deflections. The physics and control laws are a verbatim port of 1.0's
``Fixedwing`` (modes -1 and 0 only, plus the custom-controller escape hatch); the
2.0 change is construction — config-driven, no YAML/path conventions — with URDF
loading, base state estimation, aux-state assembly, and camera capture inherited
from :class:`~PyFlyt.core.vehicles.base.DroneInstance`.

The bundled 1.0 planes are reproduced as module-level configs:

- :data:`FIXEDWING_DEFAULT` — the 2.0 twin of 1.0's ``drone_type="fixedwing"``.
- :data:`ACROWING` — the aerobatic ``acrowing`` model; the yaml schema is
  identical to fixedwing's (same six parameter blocks, same surface layout), so
  the 1.0 ``Fixedwing`` class drives it unchanged via ``drone_model="acrowing"``.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import model_validator

from PyFlyt.base import Vec3
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfaces,
    LiftingSurfacesConfig,
    LiftingSurfaceSpec,
)
from PyFlyt.core.components.motors import Motors, RotorsConfig, RotorSpec
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance


class FixedwingConfig(DroneConfig):
    """A generic fixed-wing aircraft described entirely by data.

    Attributes:
        surfaces (list[LiftingSurfaceSpec]): the aerodynamic surfaces; list
            order *is* the actuation order — the first ``len(surfaces)`` entries
            of the actuator command vector, in this order, feed these surfaces.
        rotors (list[RotorSpec]): the propelling rotors; appended after the
            surfaces in the actuator command vector (motors last). The standard
            plane has exactly one.
        actuation_map (tuple[tuple[int, float], ...]): the mode-0 mapping, one
            ``(source_channel, sign)`` pair per actuator in actuation order
            (surfaces first, motors last). Under mode 0 the actuator command is
            ``setpoint[source_channel] * sign``, where ``setpoint`` is the
            compact ``[roll, pitch, yaw, thrust]`` command. This is 1.0's
            ``surface_assist_ids`` / ``surface_assist_signs`` fused into one
            table and extended to cover the motor(s).
        starting_velocity (Vec3): world-frame linear velocity imparted at reset;
            fixed wings need forward airspeed to fly (1.0 default ``(20, 0, 0)``).
    """

    surfaces: list[LiftingSurfaceSpec]
    rotors: list[RotorSpec]
    actuation_map: tuple[tuple[int, float], ...]
    starting_velocity: Vec3 = (20.0, 0.0, 0.0)

    @model_validator(mode="after")
    def _check_actuation_map(self) -> FixedwingConfig:
        """Checks the actuation map has one entry per actuator.

        Returns:
            FixedwingConfig: the validated config.

        Raises:
            ValueError: if ``actuation_map`` does not have exactly
                ``len(surfaces) + len(rotors)`` entries.
        """
        expected = len(self.surfaces) + len(self.rotors)
        if len(self.actuation_map) != expected:
            raise ValueError(
                f"`actuation_map` must have one entry per actuator "
                f"({expected} = {len(self.surfaces)} surfaces + "
                f"{len(self.rotors)} rotors), got {len(self.actuation_map)}."
            )
        return self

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
    - any registered custom controller id, cascading into a base mode exactly
      as :class:`~PyFlyt.core.vehicles.multirotor.Multirotor` does.
    """

    def __init__(self, config: FixedwingConfig, ctx: AviaryContext) -> None:
        """Instantiates the lifting surfaces and motors in aux-state order.

        Args:
            config (FixedwingConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        super().__init__(config, ctx)
        self.config: FixedwingConfig = config

        self.lifting_surfaces: LiftingSurfaces = LiftingSurfacesConfig(
            surfaces=config.surfaces
        ).instantiate(self.drone_ctx)
        self.motors: Motors = RotorsConfig(rotors=config.rotors).instantiate(
            self.drone_ctx
        )

        # aux-state order: lifting surfaces first, then motors (mirrors 1.0's
        # `concatenate((lifting_surfaces.get_states(), motors.get_states()))`)
        self.components.append(self.lifting_surfaces)
        self.components.append(self.motors)

        self.num_surfaces = len(config.surfaces)
        self.num_actuators = len(config.surfaces) + len(config.rotors)

        # mode-0 actuation map, split into vectorized source/sign arrays
        self.actuation_source = np.array([m[0] for m in config.actuation_map])
        self.actuation_sign = np.array([m[1] for m in config.actuation_map])

        self.starting_velocity = np.asarray(config.starting_velocity)
        self.cmd = np.zeros(self.num_actuators)

    def _reset_hook(self) -> None:
        """Imparts the starting velocity, sets mode 0, and zeros commands."""
        self.p.resetBaseVelocity(self.Id, self.starting_velocity, [0.0, 0.0, 0.0])
        self.set_mode(0)
        self.cmd = np.zeros(self.num_actuators)

    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        Mode -1 takes raw per-actuator commands; mode 0 takes the compact
        ``[roll, pitch, yaw, thrust]`` command. Registered custom controllers
        wrap one of these base modes.

        Args:
            mode (int): flight mode.

        Raises:
            ValueError: if ``mode`` is neither -1, 0, nor a registered
                controller id.
        """
        if mode not in (-1, 0) and mode not in self.registered_controllers:
            raise ValueError(
                f"`mode` must be -1 or 0 or be registered in "
                f"{self.registered_controllers.keys()=}, got {mode}."
            )

        self.mode = mode

        # custom controllers wrap a base mode
        if mode in self.registered_controllers:
            self.instanced_controllers[mode] = self.registered_controllers[mode]()
            mode = self.registered_base_modes[mode]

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

        # mode -1 means raw per-actuator commands
        if mode == -1:
            self.cmd = np.asarray(setpoint, dtype=float)
            return

        # mode 0 expands the compact command through the actuation map
        self.cmd = setpoint[self.actuation_source] * self.actuation_sign

    def update_physics(self) -> None:
        """Updates the physics of the vehicle: surfaces first, then motors."""
        self.lifting_surfaces.physics_update(self.cmd[: self.num_surfaces])
        self.motors.physics_update(self.cmd[self.num_surfaces :])

    def _component_state_update(self, rotation: np.ndarray) -> None:
        """Feeds the current rotation to the lifting surfaces.

        Only the lifting surfaces need simulation state (their local surface
        velocities); the motors do not, exactly as in 1.0.

        Args:
            rotation (np.ndarray): (3, 3) world-to-local rotation matrix.
        """
        self.lifting_surfaces.state_update(rotation)


# ===========================================================================
# bundled 1.0 planes as ready-made configs
# ===========================================================================

# mode-0 actuation map shared by both bundled planes; one (channel, sign) pair
# per actuator in actuation order: LeftAil, RightAil, HorTail, VertTail,
# MainWing, Motor. Channels index the compact [roll, pitch, yaw, thrust]
# command. This fuses 1.0's `surface_assist_ids = [0, 0, 1, 2, 1, 3]` and
# `surface_assist_signs = [1, -1, 1, -1, -1, 1]`.
_ACTUATION_MAP: tuple[tuple[int, float], ...] = (
    (0, +1.0),  # left aileron   <- +roll
    (0, -1.0),  # right aileron  <- -roll
    (1, +1.0),  # horizontal tail <- +pitch
    (2, -1.0),  # vertical tail  <- -yaw
    (1, -1.0),  # main wing      <- -pitch
    (3, +1.0),  # motor          <- +thrust
)

# motor constants from models/vehicles/fixedwing/fixedwing.yaml (motor_params);
# max_rpm derived as 1.0 does: sqrt(total_thrust / thrust_coef) for one motor.
_FW_THRUST_COEF = 3.16e-10
_FW_TORQUE_COEF = 7.94e-12
_FW_TOTAL_THRUST = 18.0
_FW_MAX_RPM = math.sqrt(_FW_TOTAL_THRUST / _FW_THRUST_COEF)

FIXEDWING_DEFAULT: FixedwingConfig = FixedwingConfig(
    urdf_path="vehicles/fixedwing/fixedwing.urdf",
    control_hz=120,
    # surfaces in 1.0's actuation order: left aileron (link 3), right aileron
    # (link 4), horizontal tail (link 1), vertical tail (link 2), main wing
    # (link 5). Units and per-surface params baked from fixedwing.yaml.
    surfaces=[
        LiftingSurfaceSpec(
            link_id=3,
            lifting_unit=(0.0, 0.0, 1.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.3,
            span=0.3,
            flap_to_chord=0.3,
            eta=0.65,
            alpha_0_base=-2.0,
            alpha_stall_P_base=14.0,
            alpha_stall_N_base=-9.0,
            Cd_0=0.01,
            deflection_limit=30.0,
            tau=0.05,
        ),
        LiftingSurfaceSpec(
            link_id=4,
            lifting_unit=(0.0, 0.0, 1.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.3,
            span=0.3,
            flap_to_chord=0.3,
            eta=0.65,
            alpha_0_base=-2.0,
            alpha_stall_P_base=14.0,
            alpha_stall_N_base=-9.0,
            Cd_0=0.01,
            deflection_limit=30.0,
            tau=0.05,
        ),
        LiftingSurfaceSpec(
            link_id=1,
            lifting_unit=(0.0, 0.0, 1.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.2,
            span=0.625,
            flap_to_chord=0.3,
            eta=0.65,
            alpha_0_base=0.0,
            alpha_stall_P_base=9.0,
            alpha_stall_N_base=-9.0,
            Cd_0=0.01,
            deflection_limit=20.0,
            tau=0.05,
        ),
        LiftingSurfaceSpec(
            link_id=2,
            lifting_unit=(0.0, 1.0, 0.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.2,
            span=0.312,
            flap_to_chord=0.3,
            eta=0.65,
            alpha_0_base=0.0,
            alpha_stall_P_base=9.0,
            alpha_stall_N_base=-9.0,
            Cd_0=0.01,
            deflection_limit=20.0,
            tau=0.05,
        ),
        LiftingSurfaceSpec(
            link_id=5,
            lifting_unit=(0.0, 0.0, 1.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.3,
            span=1.6,
            flap_to_chord=0.3,
            eta=0.65,
            alpha_0_base=-2.0,
            alpha_stall_P_base=14.0,
            alpha_stall_N_base=-9.0,
            Cd_0=0.01,
            deflection_limit=0.0,
            tau=0.05,
        ),
    ],
    # single pusher motor on link 0, thrust along +x
    rotors=[
        RotorSpec(
            link_id=0,
            thrust_coef=_FW_THRUST_COEF,
            torque_coef=_FW_TORQUE_COEF,
            max_rpm=_FW_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(1.0, 0.0, 0.0),
        )
    ],
    actuation_map=_ACTUATION_MAP,
)
"""The default fixed-wing plane — 2.0 twin of 1.0's ``fixedwing``."""


# motor constants from models/vehicles/acrowing/acrowing.yaml (motor_params).
_ACRO_TOTAL_THRUST = 30.0
_ACRO_MAX_RPM = math.sqrt(_ACRO_TOTAL_THRUST / _FW_THRUST_COEF)

ACROWING: FixedwingConfig = FixedwingConfig(
    urdf_path="vehicles/acrowing/acrowing.urdf",
    control_hz=120,
    # same surface layout (links 3, 4, 1, 2, 5) and units as the default plane;
    # only the per-surface parameters differ, baked from acrowing.yaml.
    surfaces=[
        LiftingSurfaceSpec(
            link_id=3,
            lifting_unit=(0.0, 0.0, 1.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.3,
            span=0.3,
            flap_to_chord=0.3,
            eta=0.65,
            alpha_0_base=0.0,
            alpha_stall_P_base=16.0,
            alpha_stall_N_base=-12.0,
            Cd_0=0.01,
            deflection_limit=30.0,
            tau=0.05,
        ),
        LiftingSurfaceSpec(
            link_id=4,
            lifting_unit=(0.0, 0.0, 1.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.3,
            span=0.3,
            flap_to_chord=0.3,
            eta=0.65,
            alpha_0_base=0.0,
            alpha_stall_P_base=16.0,
            alpha_stall_N_base=-12.0,
            Cd_0=0.01,
            deflection_limit=30.0,
            tau=0.05,
        ),
        LiftingSurfaceSpec(
            link_id=1,
            lifting_unit=(0.0, 0.0, 1.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.3,
            span=0.8,
            flap_to_chord=0.5,
            eta=0.65,
            alpha_0_base=0.0,
            alpha_stall_P_base=11.0,
            alpha_stall_N_base=-11.0,
            Cd_0=0.01,
            deflection_limit=20.0,
            tau=0.05,
        ),
        LiftingSurfaceSpec(
            link_id=2,
            lifting_unit=(0.0, 1.0, 0.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.4,
            span=0.4,
            flap_to_chord=0.4,
            eta=0.65,
            alpha_0_base=0.0,
            alpha_stall_P_base=11.0,
            alpha_stall_N_base=-11.0,
            Cd_0=0.01,
            deflection_limit=35.0,
            tau=0.05,
        ),
        LiftingSurfaceSpec(
            link_id=5,
            lifting_unit=(0.0, 0.0, 1.0),
            forward_unit=(1.0, 0.0, 0.0),
            Cl_alpha_2D=6.283,
            chord=0.3,
            span=1.6,
            flap_to_chord=0.1,
            eta=0.65,
            alpha_0_base=-2.0,
            alpha_stall_P_base=16.0,
            alpha_stall_N_base=-10.0,
            Cd_0=0.01,
            deflection_limit=15.0,
            tau=0.05,
        ),
    ],
    rotors=[
        RotorSpec(
            link_id=0,
            thrust_coef=_FW_THRUST_COEF,
            torque_coef=_FW_TORQUE_COEF,
            max_rpm=_ACRO_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(1.0, 0.0, 0.0),
        )
    ],
    actuation_map=_ACTUATION_MAP,
)
"""The aerobatic ``acrowing`` plane — same class and layout, different params."""
