"""An array of plain bodies experiencing quadratic aerodynamic drag.

Ported verbatim from PyFlyt 1.0. A "boring body" is a plain link
that only feels drag as it moves through the air. The vectorized physics is
untouched; only construction-time validation moved into the pydantic spec.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from PyFlyt.base import FrozenModel
from PyFlyt.base.types import FloatArray, FrozenSequence, NonNegativeVec3, StrictInt
from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
)


class BoringBodySpec(FrozenModel):
    """Physical description of a single plain body moving through the air.

    Attributes:
        link_id (StrictInt): URDF link ID representing the body.
        drag_coefs (NonNegativeVec3): dimensionless drag coefficients, one
            per axis (x, y, z) of the vehicle's body frame.
        normal_areas (NonNegativeVec3): reference areas, m^2, one per body
            axis (x, y, z): the area the body presents to air flowing along
            that axis.

    On each axis ``i`` the body feels a force, in newtons, of
    ``-sign(v_i) * 0.5 * 1.225 * drag_coefs[i] * normal_areas[i] * v_i**2``,
    where ``v`` is the link's velocity relative to the wind, expressed in the
    vehicle's body frame, and 1.225 kg/m^3 is a fixed air density. The force
    is applied at the link origin, along the link's own axes, which are the
    body axes for a link fixed without rotation to the base.
    """

    link_id: StrictInt
    drag_coefs: NonNegativeVec3
    normal_areas: NonNegativeVec3


class BoringBodiesConfig(ComponentConfig):
    """Config for an array of plain bodies experiencing drag.

    Attributes:
        bodies (FrozenSequence[BoringBodySpec]): one spec per body.
    """

    bodies: FrozenSequence[BoringBodySpec] = Field(min_length=1)

    def instantiate(self, ctx: DroneContext) -> BoringBodies:
        """Instantiates the vectorized array of boring bodies.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            BoringBodies: the live component.
        """
        return BoringBodies(self, ctx)


class BoringBodies(ComponentInstance):
    """Vectorized implementation of a series of plain bodies feeling drag.

    Each body feels a quadratic drag force opposing its velocity relative to
    the wind, scaled by ``0.5 * rho * drag_coef * normal_area`` per axis. The
    velocity is not taken in each link's own frame: :meth:`state_update`
    rotates it with the rotation the vehicle passes in, which every bundled
    vehicle sets to the rotation of its base. :meth:`physics_update` then
    applies the force along the link's own axes (``LINK_FRAME``). The two
    frames agree for a link fixed to the base without rotation, as in every
    preset.
    """

    def __init__(self, config: BoringBodiesConfig, ctx: DroneContext) -> None:
        """Stacks the body specs into vectorized arrays.

        Args:
            config (BoringBodiesConfig): the config describing the bodies.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        super().__init__(config, ctx)
        bodies = config.bodies

        self.body_ids = np.array([b.link_id for b in bodies])
        drag_coefs = np.array([b.drag_coefs for b in bodies])
        normal_areas = np.array([b.normal_areas for b in bodies])

        # constants
        self.drag_consts = 0.5 * 1.225 * drag_coefs * normal_areas

        # runtime parameters
        self.local_body_velocities = np.zeros((len(self.body_ids), 3))

    def reset(self) -> None:
        """Reset the boring bodies."""
        self.local_body_velocities = np.zeros((len(self.body_ids), 3))

    def get_states(self) -> FloatArray:
        """Gets the current state of the components.

        Boring bodies have no actuation state; PyFlyt 1.0 raised
        ``NotImplementedError`` here. For a uniform component protocol, 2.0
        instead returns an empty array.

        Returns:
            FloatArray: an empty ``(0,)`` array.
        """
        return np.zeros((0,))

    def state_update(self, rotation_matrix: FloatArray) -> None:
        """Updates the velocities of the boring bodies, in the given frame.

        Each body's world velocity, less the wind, is rotated by
        ``rotation_matrix``; the link's own orientation is not read.

        Args:
            rotation_matrix (FloatArray): (3, 3) rotation matrix expressing
                world vectors in the frame of the base (the vehicle's body
                frame; what every bundled vehicle passes), OR a
                (num_bodies, 3, 3) array of one such matrix per body.

        Raises:
            ValueError: if ``rotation_matrix`` is not (3, 3) or
                (num_bodies, 3, 3).
        """
        # get all the states for all the bodies
        link_states = self.ctx.p.getLinkStates(
            self.ctx.uav_id, self.body_ids, computeLinkVelocity=True
        )

        # get all the velocities
        body_velocities = np.array([item[-2] for item in link_states])

        # query for wind if available and add to surface velocities
        if self.ctx.p.wind_field is not None:
            body_positions = np.array([item[0] for item in link_states])
            body_velocities -= self.ctx.p.wind_field(
                self.ctx.p.elapsed_time, body_positions
            )

        # rotate all velocities to be in body frame
        if rotation_matrix.shape == (len(self.body_ids), 3, 3):
            body_velocities = np.matmul(
                rotation_matrix, body_velocities[..., None]
            ).squeeze(-1)
        elif rotation_matrix.shape == (3, 3):
            body_velocities = np.matmul(rotation_matrix, body_velocities.T).T
        else:
            raise ValueError(
                "Only accept (num_bodies, 3, 3) or (3, 3) array for "
                f"`rotation_matrix`, got {rotation_matrix.shape}."
            )

        # update the variable
        self.local_body_velocities = body_velocities

    def physics_update(self) -> None:
        """Applies drag forces from the rotated velocities, along each link's axes."""
        forces = (
            -np.sign(self.local_body_velocities)
            * self.drag_consts
            * self.local_body_velocities**2
        )
        for i, force in enumerate(forces):
            self.ctx.p.applyExternalForce(
                self.ctx.uav_id,
                self.body_ids[i],
                force,
                [0.0, 0.0, 0.0],
                self.ctx.p.LINK_FRAME,
            )
