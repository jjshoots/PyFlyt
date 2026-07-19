"""An array of plain bodies experiencing quadratic aerodynamic drag.

Ported verbatim from PyFlyt 1.0's
:mod:`PyFlyt.core.abstractions.boring_bodies`. A "boring body" is a plain link
that only feels drag as it moves through the air. The vectorized physics is
untouched; only construction-time validation moved into the pydantic spec.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field, NonNegativeFloat

from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
)

NonNegativeVec3 = tuple[NonNegativeFloat, NonNegativeFloat, NonNegativeFloat]
"""A 3-vector whose every component is nonnegative."""


class BoringBodySpec(BaseModel):
    """Physical description of a single plain body moving through the air.

    Attributes:
        link_id (int): URDF link ID representing the body.
        drag_coefs (NonNegativeVec3): drag coefficients in the link-referenced
            XYZ directions.
        normal_areas (NonNegativeVec3): frontal areas in the link-referenced
            XYZ directions.
    """

    link_id: int
    drag_coefs: NonNegativeVec3
    normal_areas: NonNegativeVec3


class BoringBodiesConfig(ComponentConfig):
    """Config for an array of plain bodies experiencing drag.

    Attributes:
        bodies (list[BoringBodySpec]): one spec per body.
    """

    bodies: list[BoringBodySpec] = Field(min_length=1)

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

    Each body feels a quadratic drag force opposing its local velocity, scaled
    by ``0.5 * rho * drag_coef * normal_area`` per axis.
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

    def get_states(self) -> np.ndarray:
        """Gets the current state of the components.

        Boring bodies have no actuation state; PyFlyt 1.0 raised
        ``NotImplementedError`` here. For a uniform component protocol, 2.0
        instead returns an empty array.

        Returns:
            np.ndarray: an empty ``(0,)`` array.
        """
        return np.zeros((0,))

    def state_update(self, rotation_matrix: np.ndarray) -> None:
        """Updates the local velocities of the boring bodies.

        Args:
            rotation_matrix (np.ndarray): (3, 3) OR (num_bodies, 3, 3) rotation
                matrix expressing world velocities in the local frame.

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
        """Applies drag forces depending on the bodies' local velocities."""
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
