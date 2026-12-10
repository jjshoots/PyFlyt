"""An array of buoyant bodies (a lighter-than-air envelope's displaced volume).

A buoyant body displaces a fixed volume of ambient fluid and feels the fluid's
weight as a constant upward force, Archimedes' principle:

    F = fluid_density * volume * gravity   (world +Z)

applied at the body's centre of buoyancy (its link's centre of mass). The force
is expressed in the *world* frame, so it stays vertical no matter how the body
pitches or rolls; placing the buoyant link above the vehicle's overall centre of
mass therefore produces a passive pendulum-righting moment, exactly as a real
airship's envelope stabilises its gondola.

This is the one genuinely new physics primitive an airship needs; propulsion
(``Motors``, optionally vectored by ``Gimbals``) and aerodynamic drag
(``BoringBodies``) are reused unchanged.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from PyFlyt.base import FrozenModel
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    NonNegativeFloat,
    PositiveFloat,
    StrictInt,
)
from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
)


class BuoyancySpec(FrozenModel):
    """Physical description of a single buoyant body.

    Attributes:
        link_id (StrictInt): URDF link ID whose displaced volume is buoyant; ``-1``
            addresses the base link. The lift acts at this link's centre of
            mass, so for pendulum stability it should sit above the vehicle's
            overall centre of mass.
        volume (PositiveFloat): displaced fluid volume, cubic metres.
    """

    link_id: StrictInt
    volume: PositiveFloat


class BuoyancyConfig(ComponentConfig):
    """Config for an array of buoyant bodies sharing an ambient fluid.

    Attributes:
        bodies (FrozenSequence[BuoyancySpec]): one spec per buoyant body.
        fluid_density (NonNegativeFloat): ambient fluid density, kg/m^3; the
            default ``1.225`` is sea-level air, so the *net* lift is the
            classic difference between displaced-air weight and the vehicle's
            (URDF) weight. ``0`` disables buoyancy.
        gravity (PositiveFloat): gravitational acceleration magnitude, m/s^2;
            should match the aviary's gravity so displaced-fluid weight and the
            vehicle's own weight are computed consistently.
    """

    bodies: FrozenSequence[BuoyancySpec] = Field(min_length=1)
    fluid_density: NonNegativeFloat = 1.225
    gravity: PositiveFloat = 9.81

    def instantiate(self, ctx: DroneContext) -> Buoyancy:
        """Instantiates the vectorized array of buoyant bodies.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            Buoyancy: the live component.
        """
        return Buoyancy(self, ctx)


class Buoyancy(ComponentInstance):
    """Vectorized implementation of a series of buoyant bodies.

    Each body feels a constant world-frame upward force equal to the weight of
    the fluid it displaces, applied at the body's world centre of mass.
    """

    def __init__(self, config: BuoyancyConfig, ctx: DroneContext) -> None:
        """Precomputes each body's buoyant force magnitude.

        Args:
            config (BuoyancyConfig): the config describing the buoyant bodies.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        super().__init__(config, ctx)
        bodies = config.bodies

        self.body_ids = [b.link_id for b in bodies]
        volumes = np.array([b.volume for b in bodies])

        # buoyant force magnitude per body, F = rho * V * g, along world +Z
        self.forces = config.fluid_density * volumes * config.gravity

    def reset(self) -> None:
        """Reset the buoyant bodies (they carry no dynamic state)."""

    def get_states(self) -> FloatArray:
        """Gets the current state of the components.

        Buoyant bodies have no actuation state; for a uniform component
        protocol this returns an empty array (as ``BoringBodies`` does).

        Returns:
            FloatArray: an empty ``(0,)`` array.
        """
        return np.zeros((0,))

    def physics_update(self) -> None:
        """Applies each body's constant world-up buoyant force at its CoM."""
        for link_id, force in zip(self.body_ids, self.forces):
            # the force must stay vertical regardless of the body's attitude, so
            # it is applied in the world frame at the body's world centre of mass
            if link_id == -1:
                position, _ = self.ctx.p.getBasePositionAndOrientation(self.ctx.uav_id)
            else:
                position = self.ctx.p.getLinkState(self.ctx.uav_id, link_id)[0]
            self.ctx.p.applyExternalForce(
                self.ctx.uav_id,
                link_id,
                [0.0, 0.0, float(force)],
                position,
                self.ctx.p.WORLD_FRAME,
            )
