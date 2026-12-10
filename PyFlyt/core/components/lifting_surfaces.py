"""An array of aerodynamic lifting surfaces attached to arbitrary drone links.

Ported verbatim from PyFlyt 1.0. The aerodynamic model follows
"Real-time modeling of agile fixed-wing UAV aerodynamics, Khan et. al.". The
per-surface physics is untouched; only construction-time validation moved into
the pydantic spec, and the 1.0 warn-and-normalize / warn-on-non-orthogonal
blocks became, respectively, silent :data:`~PyFlyt.base.UnitVec3` normalization
and a hard :class:`ValueError`.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field, model_validator

from PyFlyt.base import FrozenModel
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    PositiveFloat,
    StrictInt,
    UnitVec3,
)
from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
)
from PyFlyt.core.utils.compile_helpers import jitter


class LiftingSurfaceSpec(FrozenModel):
    """Physical description of a single aerodynamic lifting surface.

    Parameter names are kept identical to PyFlyt 1.0's ``LiftingSurface`` so
    YAML-era parameter blocks map across one-to-one.

    Tightening relative to 1.0: ``lifting_unit`` and ``forward_unit`` are
    :data:`~PyFlyt.base.UnitVec3`, so they are silently normalized on
    validation (1.0 emitted a warning and normalized in place). Additionally,
    where 1.0 only *warned* when the two were non-orthogonal, this spec
    **raises** :class:`ValueError` if ``|lifting_unit . forward_unit| > 1e-6``
    after normalization.

    Attributes:
        link_id (StrictInt): URDF link ID where this surface's forces are applied.
        lifting_unit (UnitVec3): unit vector along which lift acts, link frame.
        forward_unit (UnitVec3): unit vector along the direction of travel,
            link frame; must be orthogonal to ``lifting_unit``.
        Cl_alpha_2D (float): lift coefficient slope under a no-stall condition.
        chord (PositiveFloat): chord of the lifting surface, meters.
        span (PositiveFloat): span of the lifting surface, meters.
        flap_to_chord (float): ratio of the wing that is an actuated flap,
            expected in ``[0, 1]``.
        eta (float): correction factor for viscosity effects, usually 0.65.
        alpha_0_base (float): zero-lift angle-of-attack, degrees.
        alpha_stall_P_base (float): positive stall angle, degrees.
        alpha_stall_N_base (float): negative stall angle, degrees.
        Cd_0 (float): drag coefficient at zero angle-of-attack.
        deflection_limit (float): maximum flap deflection limit, degrees.
        tau (PositiveFloat): actuation ramp time constant, seconds; must be
            nonzero (``tau = physics_period`` is equivalent to instantaneous).
    """

    link_id: StrictInt
    lifting_unit: UnitVec3 = (0.0, 0.0, 1.0)
    forward_unit: UnitVec3 = (1.0, 0.0, 0.0)
    Cl_alpha_2D: float
    chord: PositiveFloat
    span: PositiveFloat
    flap_to_chord: float
    eta: float
    alpha_0_base: float
    alpha_stall_P_base: float
    alpha_stall_N_base: float
    Cd_0: float
    deflection_limit: float
    tau: PositiveFloat = 0.01

    @model_validator(mode="after")
    def _check_orthogonal(self) -> LiftingSurfaceSpec:
        """Rejects non-orthogonal lift/forward units after normalization.

        Returns:
            LiftingSurfaceSpec: the validated spec.

        Raises:
            ValueError: if the lifting and forward units are not orthogonal to
                within a ``1e-6`` tolerance on their dot product.
        """
        lift = self.lifting_unit
        forward = self.forward_unit
        dot = lift[0] * forward[0] + lift[1] * forward[1] + lift[2] * forward[2]
        if abs(dot) > 1e-6:
            raise ValueError(
                f"`forward_unit={forward}` and `lifting_unit={lift}` must be "
                f"orthogonal, but their dot product is {dot}."
            )
        return self


class LiftingSurfacesConfig(ComponentConfig):
    """Config for an array of aerodynamic lifting surfaces.

    Attributes:
        surfaces (FrozenSequence[LiftingSurfaceSpec]): one spec per surface; order
            defines the command ordering used by ``physics_update``.
    """

    surfaces: FrozenSequence[LiftingSurfaceSpec] = Field(min_length=1)

    def instantiate(self, ctx: DroneContext) -> LiftingSurfaces:
        """Instantiates the array of lifting surfaces.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            LiftingSurfaces: the live component.
        """
        return LiftingSurfaces(self, ctx)


class _LiftingSurface:
    """A single lifting surface worker holding one surface's precomputed state.

    This mirrors PyFlyt 1.0's ``LiftingSurface`` verbatim: the aerodynamic math
    is not vectorized across surfaces, so the 2.0 :class:`LiftingSurfaces`
    instance keeps one worker per surface exactly as the 1.0 container did.
    """

    def __init__(self, spec: LiftingSurfaceSpec, ctx: DroneContext) -> None:
        """Precomputes the aerodynamic constants for one surface.

        Args:
            spec (LiftingSurfaceSpec): the physical description of this surface.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        self.ctx = ctx
        self.surface_id = spec.link_id

        # get the lift, drag, and torque units (already normalized by UnitVec3)
        lifting_unit = np.array(spec.lifting_unit)
        forward_unit = np.array(spec.forward_unit)
        self.lift_unit = lifting_unit
        self.drag_unit = forward_unit
        self.torque_unit = np.cross(lifting_unit, forward_unit)

        # wing parameters
        self.Cl_alpha_2D = spec.Cl_alpha_2D
        self.chord = spec.chord
        self.span = spec.span
        self.flap_to_chord = spec.flap_to_chord
        self.eta = spec.eta
        self.alpha_0_base = spec.alpha_0_base
        self.alpha_stall_P_base = spec.alpha_stall_P_base
        self.alpha_stall_N_base = spec.alpha_stall_N_base
        self.Cd_0 = spec.Cd_0
        self.deflection_limit = spec.deflection_limit
        self.cmd_tau = spec.tau

        # precompute some constants
        self.half_rho = 0.5 * 1.225
        self.area = self.chord * self.span
        self.aspect = self.span / self.chord
        self.alpha_stall_P_base = np.deg2rad(self.alpha_stall_P_base)
        self.alpha_stall_N_base = np.deg2rad(self.alpha_stall_N_base)
        self.alpha_0_base = np.deg2rad(self.alpha_0_base)
        self.Cl_alpha_3D = self.Cl_alpha_2D * (
            self.aspect
            / (self.aspect + ((2.0 * (self.aspect + 4.0)) / (self.aspect + 2.0)))
        )
        self.theta_f = np.arccos(2.0 * self.flap_to_chord - 1.0)
        self.aero_tau = 1 - ((self.theta_f - np.sin(self.theta_f)) / np.pi)

        # runtime parameters
        self.local_surface_velocity = np.array([0.0, 0.0, 0.0])

    def reset(self) -> None:
        """Reset the lifting surface."""
        self.actuation = 0.0

    def state_update(self, surface_velocity: FloatArray) -> None:
        """Updates the local surface velocity of the lifting surface.

        Args:
            surface_velocity (FloatArray): the (3,) local surface velocity.
        """
        self.local_surface_velocity = surface_velocity

    def physics_update(self, cmd: float) -> None:
        """Converts a commanded actuation state into forces on the surface.

        Args:
            cmd (float): normalized actuation in ``[-1, 1]``.
        """
        # model the deflection using first order ODE, y' = T/tau * (setpoint - y)
        self.actuation += (self.ctx.physics_period / self.cmd_tau) * (
            cmd - self.actuation
        )

        # compute angle of attack and freestream velocity
        (alpha, freestream_speed) = self._compute_aoa_freestream(
            self.local_surface_velocity, self.lift_unit, self.drag_unit
        )

        # compute aerofoil parameters
        (Cl, Cd, CM) = self._jitted_compute_aero_data(
            alpha,
            self.aspect,
            self.flap_to_chord,
            self.aero_tau,
            self.actuation,
            self.deflection_limit,
            self.eta,
            self.Cl_alpha_3D,
            self.alpha_stall_P_base,
            self.alpha_0_base,
            self.alpha_stall_N_base,
            self.Cd_0,
        )

        # compute the forces and torques
        (force, torque) = self._jitted_compute_force_torque(
            alpha,
            freestream_speed,
            Cl,
            Cd,
            CM,
            self.half_rho,
            self.area,
            self.chord,
            self.lift_unit,
            self.drag_unit,
            self.torque_unit,
        )

        self.ctx.p.applyExternalForce(
            self.ctx.uav_id,
            self.surface_id,
            force,
            [0.0, 0.0, 0.0],
            self.ctx.p.LINK_FRAME,
        )
        self.ctx.p.applyExternalTorque(
            self.ctx.uav_id, self.surface_id, torque, self.ctx.p.LINK_FRAME
        )

    @staticmethod
    @jitter
    def _compute_aoa_freestream(
        local_surface_velocity: FloatArray, lift_unit: FloatArray, drag_unit: FloatArray
    ) -> tuple[float, float]:
        """Computes the angle of attack (alpha) and the freestream speed.

        Args:
            local_surface_velocity (FloatArray): local_surface_velocity from self
            lift_unit (FloatArray): lift_unit from self
            drag_unit (FloatArray): drag_unit from self

        Returns:
            tuple[float, float]: the angle of attack and freestream speed.
        """
        freestream_speed = np.linalg.norm(local_surface_velocity).item()
        lifting_airspeed = np.dot(local_surface_velocity, lift_unit)
        forward_airspeed = np.dot(local_surface_velocity, drag_unit)
        alpha = np.arctan2(-lifting_airspeed, forward_airspeed)

        return alpha, freestream_speed

    @staticmethod
    @jitter
    def _jitted_compute_aero_data(
        alpha: float,
        aspect: float,
        flap_to_chord: float,
        aero_tau: float,
        actuation: float,
        deflection_limit: float,
        eta: float,
        Cl_alpha_3D: float,
        alpha_stall_P_base: float,
        alpha_0_base: float,
        alpha_stall_N_base: float,
        Cd_0: float,
    ) -> tuple[float, float, float]:
        """Computes the aerodynamic coefficients for the surface's state.

        Args:
            alpha (float): alpha
            aspect (float): aspect from self
            flap_to_chord (float): flap_to_chord from self
            aero_tau (float): aero_tau from self
            actuation (float): actuation from self
            deflection_limit (float): deflection_limit from self
            eta (float): eta from self
            Cl_alpha_3D (float): Cl_alpha_3D from self
            alpha_stall_P_base (float): alpha_stall_P_base from self
            alpha_0_base (float): alpha_0_base from self
            alpha_stall_N_base (float): alpha_stall_N_base from self
            Cd_0 (float): Cd_0 from self

        Returns:
            tuple[float, float, float]: the Cl, Cd, and CM coefficients.
        """
        # deflection must be in degrees because engineering uses degrees
        deflection_radians = np.deg2rad(actuation * deflection_limit)

        delta_Cl = Cl_alpha_3D * aero_tau * eta * deflection_radians
        delta_Cl_max = flap_to_chord * delta_Cl
        Cl_max_P = Cl_alpha_3D * (alpha_stall_P_base - alpha_0_base) + delta_Cl_max
        Cl_max_N = Cl_alpha_3D * (alpha_stall_N_base - alpha_0_base) + delta_Cl_max
        alpha_0 = alpha_0_base - (delta_Cl / Cl_alpha_3D)
        alpha_stall_P = alpha_0 + (Cl_max_P / Cl_alpha_3D)
        alpha_stall_N = alpha_0 + (Cl_max_N / Cl_alpha_3D)

        # no stall condition
        if alpha_stall_N < alpha and alpha < alpha_stall_P:
            Cl = Cl_alpha_3D * (alpha - alpha_0)
            alpha_i = Cl / (np.pi * aspect)
            alpha_eff = alpha - alpha_0 - alpha_i
            CT = Cd_0 * np.cos(alpha_eff)
            CN = (Cl + (CT * np.sin(alpha_eff))) / np.cos(alpha_eff)
            Cd = (CN * np.sin(alpha_eff)) + (CT * np.cos(alpha_eff))
            CM = -CN * (0.25 - (0.175 * (1.0 - ((2.0 * alpha_eff) / np.pi))))

            return Cl, Cd, CM

        # positive stall
        if alpha > 0.0:
            # Stall calculations to find alpha_i at stall
            Cl_stall = Cl_alpha_3D * (alpha_stall_P - alpha_0)
            alpha_i_at_stall = Cl_stall / (np.pi * aspect)
            # alpha_i post-stall Pos
            alpha_i = np.interp(
                alpha, [alpha_stall_P, np.pi / 2.0], [alpha_i_at_stall, 0.0]
            )
        # negative stall
        else:
            # Stall calculations to find alpha_i at stall
            Cl_stall = Cl_alpha_3D * (alpha_stall_N - alpha_0)
            alpha_i_at_stall = Cl_stall / (np.pi * aspect)
            # alpha_i post-stall Neg
            alpha_i = np.interp(
                alpha, [-np.pi / 2.0, alpha_stall_N], [0.0, alpha_i_at_stall]
            )

        alpha_eff = alpha - alpha_0 - alpha_i

        # Drag coefficient at 90 deg dependent on deflection angle
        Cd_90 = (
            ((-4.26 * (10**-2)) * (deflection_radians**2))
            + ((2.1 * (10**-1)) * deflection_radians)
            + 1.98
        )
        CN = (
            Cd_90
            * np.sin(alpha_eff)
            * (
                1.0 / (0.56 + 0.44 * abs(np.sin(alpha_eff)))
                - 0.41 * (1.0 - np.exp(-17.0 / aspect))
            )
        )
        CT = 0.5 * Cd_0 * np.cos(alpha_eff)
        Cl = (CN * np.cos(alpha_eff)) - (CT * np.sin(alpha_eff))
        Cd = (CN * np.sin(alpha_eff)) + (CT * np.cos(alpha_eff))
        CM = -CN * (0.25 - (0.175 * (1.0 - ((2.0 * abs(alpha_eff)) / np.pi))))

        return Cl, Cd, CM

    @staticmethod
    @jitter
    def _jitted_compute_force_torque(
        alpha: float,
        freestream_speed: float,
        Cl: float,
        Cd: float,
        CM: float,
        half_rho: float,
        area: float,
        chord: float,
        lift_unit: FloatArray,
        drag_unit: FloatArray,
        torque_unit: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute the force and torque vectors on the surface.

        Args:
            alpha (float): alpha
            freestream_speed (float): freestream_speed
            Cl (float): Cl
            Cd (float): Cd
            CM (float): CM
            half_rho (float): half_rho from self
            area (float): area from self
            chord (float): chord from self
            lift_unit (FloatArray): lift_unit from self
            drag_unit (FloatArray): drag_unit from self
            torque_unit (FloatArray): torque_unit from self

        Returns:
            tuple[FloatArray, FloatArray]: the force and torque vectors.
        """
        # compute dynamic pressure
        Q = half_rho * np.square(freestream_speed)
        Q_area = Q * area

        # compute lift and drag
        lift = Cl * Q_area
        drag = Cd * Q_area
        force_normal = (lift * np.cos(alpha)) + (drag * np.sin(alpha))
        force_parallel = (lift * np.sin(alpha)) - (drag * np.cos(alpha))

        # compute forces and torques
        force = lift_unit * force_normal + drag_unit * force_parallel
        torque = Q_area * CM * chord * torque_unit

        return force, torque


class LiftingSurfaces(ComponentInstance):
    """Simulates an array of aerodynamic lifting surfaces.

    This keeps one :class:`_LiftingSurface` worker per surface, mirroring the
    non-vectorized per-surface structure of PyFlyt 1.0's ``LiftingSurfaces``.
    """

    def __init__(self, config: LiftingSurfacesConfig, ctx: DroneContext) -> None:
        """Builds one worker per surface spec.

        Args:
            config (LiftingSurfacesConfig): the config describing the surfaces.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        super().__init__(config, ctx)
        self.surfaces: list[_LiftingSurface] = [
            _LiftingSurface(spec, ctx) for spec in config.surfaces
        ]
        self.surface_ids = np.array([s.surface_id for s in self.surfaces])

    def reset(self) -> None:
        """Resets all lifting surfaces."""
        for surface in self.surfaces:
            surface.reset()

    def get_states(self) -> FloatArray:
        """Gets the current state of the components.

        Returns:
            FloatArray: a (num_surfaces,) array of the actuation state of each
                surface.
        """
        return np.array([surface.actuation for surface in self.surfaces])

    def state_update(self, rotation_matrix: FloatArray) -> None:
        """Updates all local surface velocities of the lifting surfaces.

        Args:
            rotation_matrix (FloatArray): (3, 3) OR (num_surfaces, 3, 3)
                rotation matrix expressing world velocities in the local frame.

        Raises:
            ValueError: if ``rotation_matrix`` is not (3, 3) or
                (num_surfaces, 3, 3).
        """
        # get all the states for all the surfaces
        link_states = self.ctx.p.getLinkStates(
            self.ctx.uav_id, self.surface_ids, computeLinkVelocity=True
        )

        # get all the velocities
        surface_velocities = np.array([item[-2] for item in link_states])

        # query for wind if available and add to surface velocities
        if self.ctx.p.wind_field is not None:
            surface_positions = np.array([item[0] for item in link_states])
            surface_velocities -= self.ctx.p.wind_field(
                self.ctx.p.elapsed_time, surface_positions
            )

        # convert all to local velocities, depending on rotation matrix style
        if rotation_matrix.shape == (len(self.surfaces), 3, 3):
            surface_velocities = np.matmul(
                rotation_matrix, surface_velocities[..., None]
            ).squeeze(-1)
        elif rotation_matrix.shape == (3, 3):
            surface_velocities = np.matmul(rotation_matrix, surface_velocities.T).T
        else:
            raise ValueError(
                "Only accept (num_surfaces, 3, 3) or (3, 3) array for "
                f"`rotation_matrix`, got {rotation_matrix.shape}."
            )

        # update the velocities of all surfaces
        surface_velocities = np.ascontiguousarray(surface_velocities)
        for surface, velocity in zip(self.surfaces, surface_velocities):
            surface.state_update(velocity)

    def physics_update(self, cmd: FloatArray) -> None:
        """Converts actuation commands into forces on the lifting surfaces.

        Args:
            cmd (FloatArray): the full command array, normalized in ``[-1, 1]``,
                one element per surface in spec order.
        """
        assert len(cmd.shape) == 1, f"`{cmd=}` must be 1D array."
        assert cmd.shape[0] == len(self.surfaces), (
            f"`{cmd=}` must have same number of elements as surfaces ({len(self.surfaces)})."
        )
        assert np.all(cmd >= -1.0) and np.all(cmd <= 1.0), (
            f"`{cmd=} has values out of bounds of -1.0 and 1.0.`"
        )

        for surface, actuation in zip(self.surfaces, cmd):
            surface.physics_update(actuation)
