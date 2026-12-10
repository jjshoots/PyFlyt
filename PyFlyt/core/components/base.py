"""Domain bases for drone components: configs, instances, and runtime context.

A *component* is a physics element attached to a drone (rotors, lifting
surfaces, boosters, ...). Components follow the config instance pattern:

- a per-item **Spec** (a ``FrozenModel``) describes one physical element —
  one rotor, one lifting surface;
- a **Config** (member of the :class:`ComponentConfig` variant family) holds a
  list of specs and instantiates the component;
- an **Instance** (:class:`ComponentInstance`) is the live, vectorized
  simulation object — specs are stacked into ``(n, ...)`` numpy arrays exactly
  once at construction.

Instances are constructed with a :class:`DroneContext` carrying the runtime
handles (physics client, body id, ...) that must never appear in a config.

Most components are *appliers*: their ``physics_update`` pushes forces into
the simulation. A few are *modulators*: they produce values consumed by other
components instead (e.g. ``Gimbals`` computes rotation matrices that the
owning drone feeds into ``Boosters.physics_update``). Modulators participate
in the reset/state protocol like any component, but have no ``physics_update``
— the drone's ``update_physics`` wires their output explicitly.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import NamedTuple, Protocol

import numpy as np
import numpy.typing as npt

from PyFlyt.base import ClassConfig, ClassInstance
from PyFlyt.base.types import FloatArray, IntArray, Vec3, Vec4, VectorLike
from PyFlyt.core.wind.base import WindFunction

LinkState = tuple[tuple[float, ...], ...]
"""One link's state as PyBullet returns it.

``(world_position, world_orientation, local_inertial_position,
local_inertial_orientation, frame_position, frame_orientation)``, followed by
``(linear_velocity, angular_velocity)`` when ``computeLinkVelocity`` is set.
"""

DynamicsInfo = tuple[
    float, float, Vec3, Vec3, Vec4, float, float, float, float, float, int, float
]
"""A link's dynamics as PyBullet returns them.

``(mass, lateral_friction, local_inertia_diagonal, local_inertial_position,
local_inertial_orientation, restitution, rolling_friction, spinning_friction,
contact_damping, contact_stiffness, body_type, collision_margin)``.
"""


CameraImage = tuple[
    int, int, npt.NDArray[np.uint8], npt.NDArray[np.float32], npt.NDArray[np.int32]
]
"""A rendered frame as PyBullet returns it.

``(width, height, rgba_pixels, depth_pixels, segmentation_mask)``; the three
images are arrays only with a numpy-enabled PyBullet build.
"""


class SimulationHandle(Protocol):
    """The slice of the simulation a component acts on: ``DroneContext.p``.

    It declares exactly what the consumers of a ``DroneContext`` (components,
    control mixers and the onboard camera) use: a subset of the PyBullet
    client API (names and argument order are PyBullet's), plus the simulation
    clock and wind. PyBullet ships no types, so the signatures here are the
    typed boundary; the ``Aviary`` satisfies this protocol.
    """

    LINK_FRAME: int
    WORLD_FRAME: int

    @property
    def elapsed_time(self) -> float:
        """Simulation time in seconds since the last reset."""
        ...

    @property
    def wind_field(self) -> None | WindFunction:
        """The active wind model, or ``None`` for still air."""
        ...

    def applyExternalForce(
        self,
        objectUniqueId: int,
        linkIndex: int,
        forceObj: VectorLike,
        posObj: VectorLike,
        flags: int,
    ) -> None:
        """Applies a force to a link for the next physics step.

        Args:
            objectUniqueId (int): body id.
            linkIndex (int): link index, -1 for the base.
            forceObj (VectorLike): (3,) force vector.
            posObj (VectorLike): (3,) point of application.
            flags (int): ``LINK_FRAME`` or ``WORLD_FRAME``, the frame of both
                vectors.
        """
        ...

    def applyExternalTorque(
        self, objectUniqueId: int, linkIndex: int, torqueObj: VectorLike, flags: int
    ) -> None:
        """Applies a torque to a link for the next physics step.

        Args:
            objectUniqueId (int): body id.
            linkIndex (int): link index, -1 for the base.
            torqueObj (VectorLike): (3,) torque vector.
            flags (int): ``LINK_FRAME`` or ``WORLD_FRAME``, the frame of the
                vector.
        """
        ...

    def changeDynamics(
        self,
        bodyUniqueId: int,
        linkIndex: int,
        *,
        mass: float,
        localInertiaDiagonal: VectorLike,
    ) -> None:
        """Sets the mass and inertia of a link.

        Args:
            bodyUniqueId (int): body id.
            linkIndex (int): link index, -1 for the base.
            mass (float): the new mass.
            localInertiaDiagonal (VectorLike): (3,) diagonal of the new inertia
                tensor.
        """
        ...

    def computeProjectionMatrixFOV(
        self, fov: float, aspect: float, nearVal: float, farVal: float
    ) -> tuple[float, ...]:
        """Computes a perspective projection matrix from a field of view.

        Args:
            fov (float): vertical field of view, in degrees.
            aspect (float): aspect ratio, width over height.
            nearVal (float): distance of the near clipping plane.
            farVal (float): distance of the far clipping plane.

        Returns:
            tuple[float, ...]: the (4, 4) projection matrix, flattened.
        """
        ...

    def computeViewMatrix(
        self,
        cameraEyePosition: VectorLike,
        cameraTargetPosition: VectorLike,
        cameraUpVector: VectorLike,
    ) -> tuple[float, ...]:
        """Computes the view matrix of a camera looking at a target.

        Args:
            cameraEyePosition (VectorLike): (3,) world position of the eye.
            cameraTargetPosition (VectorLike): (3,) world position of the
                focus point.
            cameraUpVector (VectorLike): (3,) up direction of the camera.

        Returns:
            tuple[float, ...]: the (4, 4) view matrix, flattened.
        """
        ...

    def getBasePositionAndOrientation(self, bodyUniqueId: int) -> tuple[Vec3, Vec4]:
        """Gets the world pose of a body's base.

        Args:
            bodyUniqueId (int): body id.

        Returns:
            tuple[Vec3, Vec4]: position and orientation quaternion.
        """
        ...

    def getCameraImage(
        self,
        width: int,
        height: int,
        viewMatrix: Sequence[float],
        projectionMatrix: Sequence[float],
    ) -> CameraImage:
        """Renders one frame.

        Args:
            width (int): horizontal resolution, in pixels.
            height (int): vertical resolution, in pixels.
            viewMatrix (Sequence[float]): the (4, 4) view matrix, flattened.
            projectionMatrix (Sequence[float]): the (4, 4) projection matrix,
                flattened.

        Returns:
            CameraImage: the frame's size, colour, depth and segmentation.
        """
        ...

    def getDynamicsInfo(self, bodyUniqueId: int, linkIndex: int) -> DynamicsInfo:
        """Gets the mass and contact properties of a link.

        Args:
            bodyUniqueId (int): body id.
            linkIndex (int): link index, -1 for the base.

        Returns:
            DynamicsInfo: the link's dynamics.
        """
        ...

    def getEulerFromQuaternion(self, quaternion: VectorLike) -> Vec3:
        """Converts a quaternion to Euler angles.

        Args:
            quaternion (VectorLike): (4,) quaternion.

        Returns:
            Vec3: roll, pitch and yaw, in radians.
        """
        ...

    def getLinkState(self, bodyUniqueId: int, linkIndex: int) -> LinkState:
        """Gets the state of one link.

        Args:
            bodyUniqueId (int): body id.
            linkIndex (int): link index.

        Returns:
            LinkState: the link's state.
        """
        ...

    def getLinkStates(
        self,
        bodyUniqueId: int,
        linkIndices: Sequence[int] | IntArray,
        computeLinkVelocity: int = 0,
    ) -> tuple[LinkState, ...]:
        """Gets the states of several links in one call.

        Args:
            bodyUniqueId (int): body id.
            linkIndices (Sequence[int] | IntArray): link indices.
            computeLinkVelocity (int): nonzero to append the link velocities
                to each state.

        Returns:
            tuple[LinkState, ...]: one state per link, in order.
        """
        ...

    def getMatrixFromQuaternion(self, quaternion: VectorLike) -> tuple[float, ...]:
        """Converts a quaternion to a rotation matrix.

        Args:
            quaternion (VectorLike): (4,) quaternion.

        Returns:
            tuple[float, ...]: the (3, 3) rotation matrix, flattened row-major.
        """
        ...

    def getNumJoints(self, bodyUniqueId: int) -> int:
        """Gets the number of joints (and so of non-base links) of a body.

        Args:
            bodyUniqueId (int): body id.

        Returns:
            int: the joint count.
        """
        ...

    def getQuaternionFromEuler(self, eulerAngles: VectorLike) -> Vec4:
        """Converts Euler angles to a quaternion.

        Args:
            eulerAngles (VectorLike): (3,) roll, pitch and yaw, in radians.

        Returns:
            Vec4: the quaternion.
        """
        ...


class DroneContext(NamedTuple):
    """Runtime handles a component needs to act on the simulation.

    This is runtime-only state — it is never serialized and never part of a
    config's hash.

    Attributes:
        p (SimulationHandle): the simulation the component acts on (the 2.0
            ``Aviary``): PyBullet calls, the simulation clock and the wind.
        uav_id (int): PyBullet body ID of the drone the component belongs to.
        physics_period (float): seconds per physics step.
        np_random (np.random.Generator): the simulation's random generator.
    """

    p: SimulationHandle
    uav_id: int
    physics_period: float
    np_random: np.random.Generator


class ComponentConfig(ClassConfig):
    """Family root for all drone component configs."""

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.components._registry"

    @abstractmethod
    def instantiate(self, ctx: DroneContext) -> ComponentInstance:
        """Instantiates the live component this config describes.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            ComponentInstance: the live component.
        """
        raise NotImplementedError


class ComponentInstance(ClassInstance):
    """A live, vectorized drone component.

    The owning drone drives every component uniformly through ``reset`` and
    ``get_states``. The per-step methods are not part of this base, because
    their arguments differ per component: an applier defines its own
    ``physics_update(...)`` (and ``state_update(...)`` if it needs simulation
    state), and the drone calls those on the concrete component.
    """

    def __init__(self, config: ComponentConfig, ctx: DroneContext) -> None:
        """Stores the config and context; subclasses stack spec arrays here.

        Args:
            config (ComponentConfig): the config describing this component.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        self.config = config
        self.ctx = ctx

    @abstractmethod
    def reset(self) -> None:
        """Resets the component to its initial state."""
        raise NotImplementedError

    @abstractmethod
    def get_states(self) -> FloatArray:
        """Gets the component's state vector.

        Returns:
            FloatArray: flattened state contribution of this component.
        """
        raise NotImplementedError
