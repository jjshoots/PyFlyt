"""Handler for rope tethers between two bodies of a simulation.

A tether is a rope: it goes slack when its two ends come closer than its
length, and it does not stretch beyond its length. Each tether is one small
body with two nodes, joined by a prismatic joint whose upper limit is the
length; each node is joined to one end body by a point-to-point constraint.
The nodes carry a small collision sphere, which gives them an inertia, but the
tether never collides with anything.
"""

from __future__ import annotations

import math

import numpy as np

from PyFlyt.base import ClassConfig, ClassInstance
from PyFlyt.base.types import FloatArray, PositiveFloat, Vec3, Vec4
from PyFlyt.core.simulation import Aviary

_NODE_RADIUS = 0.005
"""Radius of the collision sphere of each node, m; it gives the node an
inertia and never collides."""

_VISUAL_RADIUS = 0.002
"""Radius of the drawn rope, m."""

_VISUAL_RGBA = (0.1, 0.1, 0.1, 1.0)
"""Colour of the drawn rope."""

_EPS = 1e-9
"""Tolerance on distances and on the cross product of the orientation."""


class TetherHandlerConfig(ClassConfig):
    """Config of the tethers of an env: one rope spec, used for each tether.

    Attributes:
        length (PositiveFloat): taut length of one tether, m. The tether goes
            slack when its ends come closer; it does not stretch beyond this
            length.
        mass (PositiveFloat): mass of one tether, kg, split equally between
            its two end nodes.
        parent_offset (Vec3): attachment point on the parent body, in the
            parent's base frame, m.
        child_offset (Vec3): attachment point on the child body, in the
            child's base frame, m.
    """

    length: PositiveFloat = 0.5
    mass: PositiveFloat = 0.001
    parent_offset: Vec3 = (0.0, 0.0, 0.0)
    child_offset: Vec3 = (0.0, 0.0, 0.0)

    def instantiate(self) -> TetherHandler:
        """Instantiates the handler.

        The handler needs no runtime handle at construction: the simulation
        of each episode is given to :meth:`TetherHandler.reset`.

        Returns:
            TetherHandler: the handler.
        """
        return TetherHandler(self)


class TetherHandler(ClassInstance):
    """Spawns rope tethers between bodies of a simulation and measures them."""

    def __init__(self, config: TetherHandlerConfig) -> None:
        """Stores the config; the per-episode state is created in ``reset``.

        Args:
            config (TetherHandlerConfig): the config describing each tether.
        """
        super().__init__(config)
        self.config: TetherHandlerConfig = config
        self.live_aviary: None | Aviary = None
        self.tether_ids: list[int] = []
        self.ends: list[tuple[int, int]] = []

    def reset(self, aviary: Aviary) -> None:
        """Forgets the tethers of the last episode and takes the new simulation.

        Args:
            aviary (Aviary): the simulation of the new episode.
        """
        self.live_aviary = aviary
        self.tether_ids = []
        self.ends = []

    @property
    def aviary(self) -> Aviary:
        """The simulation of the current episode.

        Returns:
            Aviary: the simulation given to the last ``reset``.

        Raises:
            RuntimeError: if the handler has not been reset yet.
        """
        if self.live_aviary is None:
            raise RuntimeError("The tether handler has no simulation, call `reset()`.")
        return self.live_aviary

    @property
    def num_tethers(self) -> int:
        """Number of tethers spawned this episode.

        Returns:
            int: the count of calls to :meth:`attach` since the last reset.
        """
        return len(self.tether_ids)

    def _attachment_points(
        self, parent_id: int, child_id: int
    ) -> tuple[FloatArray, FloatArray]:
        """The world positions of the two attachment points of a tether.

        Args:
            parent_id (int): body id of the parent.
            child_id (int): body id of the child.

        Returns:
            tuple[FloatArray, FloatArray]: (3,) point on the parent and (3,)
                point on the child, ground frame, m.
        """
        client = self.aviary.client
        points: list[FloatArray] = []
        for body_id, offset in (
            (parent_id, self.config.parent_offset),
            (child_id, self.config.child_offset),
        ):
            position, orientation = client.getBasePositionAndOrientation(body_id)
            rotation = np.array(client.getMatrixFromQuaternion(orientation)).reshape(
                3, 3
            )
            points.append(np.array(position) + rotation @ np.array(offset))
        return points[0], points[1]

    def _orientation(self, direction: FloatArray) -> Vec4:
        """The quaternion that turns the base +z axis onto a unit direction.

        Args:
            direction (FloatArray): (3,) unit vector.

        Returns:
            Vec4: the quaternion, (x, y, z, w).
        """
        axis = np.cross(np.array([0.0, 0.0, 1.0]), direction)
        sin_angle = float(np.linalg.norm(axis))
        if sin_angle < _EPS:
            # parallel: identity when along +z, half a turn about x when along -z
            return (0.0, 0.0, 0.0, 1.0) if direction[2] > 0.0 else (1.0, 0.0, 0.0, 0.0)
        angle = math.atan2(sin_angle, float(direction[2]))
        return self.aviary.client.getQuaternionFromAxisAngle(axis / sin_angle, angle)

    def attach(self, parent_id: int, child_id: int) -> int:
        """Spawns one tether from the parent body to the child body.

        The tether starts at the current distance of its attachment points
        and is at most `length` long. The caller registers the new body with
        the simulation (``aviary.register_all_new_bodies()``).

        Args:
            parent_id (int): body id of the parent; the tether's base node
                sits at its attachment point.
            child_id (int): body id of the child; the tether's link node sits
                at its attachment point.

        Returns:
            int: the body id of the tether.

        Raises:
            ValueError: if the attachment points are farther apart than
                `length`.
        """
        client = self.aviary.client
        length = self.config.length
        half_mass = self.config.mass / 2.0

        # the two ends, and the direction from the child up to the parent
        parent_point, child_point = self._attachment_points(parent_id, child_id)
        separation = parent_point - child_point
        distance = float(np.linalg.norm(separation))
        if distance > length + _EPS:
            raise ValueError(
                f"The attachment points of bodies {parent_id} and {child_id} are "
                f"{distance:.4f} m apart, more than the tether `length` "
                f"({length} m)."
            )
        orientation = (
            (0.0, 0.0, 0.0, 1.0)
            if distance < _EPS
            else self._orientation(separation / distance)
        )

        # a node shape for inertia, and the drawn rope hanging from the base
        node = client.createCollisionShape(client.GEOM_SPHERE, radius=_NODE_RADIUS)
        visual = client.createVisualShape(
            client.GEOM_CYLINDER,
            radius=_VISUAL_RADIUS,
            length=length,
            visualFramePosition=[0.0, 0.0, -length / 2.0],
            rgbaColor=_VISUAL_RGBA,
        )
        tether_id: int = client.createMultiBody(
            baseMass=half_mass,
            baseCollisionShapeIndex=node,
            baseVisualShapeIndex=visual,
            basePosition=parent_point,
            baseOrientation=orientation,
            linkMasses=[half_mass],
            linkCollisionShapeIndices=[node],
            linkVisualShapeIndices=[-1],
            linkPositions=[[0.0, 0.0, 0.0]],
            linkOrientations=[[0.0, 0.0, 0.0, 1.0]],
            linkInertialFramePositions=[[0.0, 0.0, 0.0]],
            linkInertialFrameOrientations=[[0.0, 0.0, 0.0, 1.0]],
            linkParentIndices=[0],
            linkJointTypes=[client.JOINT_PRISMATIC],
            linkJointAxis=[[0.0, 0.0, -1.0]],
        )

        # the tether never collides
        client.setCollisionFilterGroupMask(tether_id, -1, 0, 0)
        client.setCollisionFilterGroupMask(tether_id, 0, 0, 0)

        # slack below `length`, a hard stop at `length`, no joint motor
        client.changeDynamics(tether_id, 0, jointLowerLimit=0.0, jointUpperLimit=length)
        client.resetJointState(tether_id, 0, distance)
        client.setJointMotorControl2(tether_id, 0, client.VELOCITY_CONTROL, force=0)

        # pin the base node to the parent and the link node to the child
        zeros = [0.0, 0.0, 0.0]
        client.createConstraint(
            parentBodyUniqueId=parent_id,
            parentLinkIndex=-1,
            childBodyUniqueId=tether_id,
            childLinkIndex=-1,
            jointType=client.JOINT_POINT2POINT,
            jointAxis=zeros,
            parentFramePosition=self.config.parent_offset,
            childFramePosition=zeros,
        )
        client.createConstraint(
            parentBodyUniqueId=tether_id,
            parentLinkIndex=0,
            childBodyUniqueId=child_id,
            childLinkIndex=-1,
            jointType=client.JOINT_POINT2POINT,
            jointAxis=zeros,
            parentFramePosition=zeros,
            childFramePosition=self.config.child_offset,
        )

        self.tether_ids.append(tether_id)
        self.ends.append((parent_id, child_id))
        return tether_id

    def end_distances(self) -> FloatArray:
        """The current distance between the two attachment points of each tether.

        Returns:
            FloatArray: (num_tethers,) distances, m; at most `length` up to
                the constraint error of the solver.
        """
        distances = [
            float(np.linalg.norm(parent - child))
            for parent, child in (
                self._attachment_points(parent_id, child_id)
                for parent_id, child_id in self.ends
            )
        ]
        return np.array(distances, dtype=np.float64)
