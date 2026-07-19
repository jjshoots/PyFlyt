"""Domain bases for vehicles: drone configs, instances, and the driver protocol.

A *vehicle* (drone) is described entirely by a :class:`DroneConfig` — URDF
path, components, controller, sensors, spawn pose — and comes alive as a
:class:`DroneInstance`.

The instance keeps PyFlyt 1.0's five-method driver protocol (``reset``,
``update_control``, ``update_physics``, ``update_state``, ``update_last``)
because that protocol *is* the Aviary <-> drone contract; what 2.0 changes is
construction (config-driven, no YAML/path conventions) and how much machinery
lives in the base: state estimation, component bookkeeping, custom-controller
dispatch, and camera capture are implemented exactly once here.
"""

from __future__ import annotations

import os
from abc import abstractmethod
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from PyFlyt.base import ClassConfig, ClassInstance, PositiveInt, Vec3
from PyFlyt.core.components.base import ComponentInstance, DroneContext
from PyFlyt.core.vehicles.camera import CameraConfig
from PyFlyt.core.vehicles.controllers.base import ControlClass

if TYPE_CHECKING:
    from pybullet_utils import bullet_client


class AviaryContext(NamedTuple):
    """Runtime handles the aviary provides when instantiating a drone.

    Runtime-only state — never serialized, never part of a config's hash.

    Attributes:
        p (bullet_client.BulletClient): PyBullet physics client.
        physics_hz (int): physics looprate of the simulation.
        np_random (np.random.Generator): the simulation's random generator.
    """

    p: bullet_client.BulletClient
    physics_hz: int
    np_random: np.random.Generator


class DroneConfig(ClassConfig):
    """Family root for all vehicle configs.

    Attributes:
        urdf_path (str): path to the vehicle's URDF; absolute, or relative to
            PyFlyt's bundled ``models/`` directory.
        start_pos (Vec3): spawn position; part of the config tree so an
            experiment's hash captures placement.
        start_orn_euler (Vec3): spawn orientation in Euler angles (radians).
        control_hz (PositiveInt): control looprate; must divide the aviary's
            ``physics_hz`` (checked at instantiation).
        camera (None | CameraConfig): optional onboard camera.
    """

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.vehicles._registry"

    urdf_path: str
    start_pos: Vec3 = (0.0, 0.0, 1.0)
    start_orn_euler: Vec3 = (0.0, 0.0, 0.0)
    control_hz: PositiveInt = 120
    camera: None | CameraConfig = None

    def with_pose(self, start_pos: Vec3, start_orn_euler: Vec3 = (0.0, 0.0, 0.0)):
        """Returns a copy of this config with a new spawn pose.

        Args:
            start_pos (Vec3): spawn position.
            start_orn_euler (Vec3): spawn orientation in Euler angles (radians).

        Returns:
            DroneConfig: a copy with the new pose.
        """
        return self.model_copy(
            update={"start_pos": start_pos, "start_orn_euler": start_orn_euler}
        )

    def resolved_urdf_path(self) -> str:
        """Resolves ``urdf_path`` against PyFlyt's bundled models directory.

        Returns:
            str: an absolute path to the URDF file.
        """
        if os.path.isabs(self.urdf_path):
            return self.urdf_path
        return os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "../../models/", self.urdf_path
        )

    @abstractmethod
    def instantiate(self, ctx: AviaryContext) -> DroneInstance:
        """Instantiates the live drone this config describes.

        Args:
            ctx (AviaryContext): runtime handles from the aviary.

        Returns:
            DroneInstance: the live drone.
        """
        raise NotImplementedError


class DroneInstance(ClassInstance):
    """A live vehicle following the five-method driver protocol.

    The base implements everything common to all vehicles: URDF loading,
    component bookkeeping (uniform reset and aux-state assembly over
    ``self.components``), base state estimation, custom-controller dispatch,
    and fps-gated camera capture. Subclasses implement ``update_control``
    and ``update_physics``, and may extend ``_component_state_update``.
    """

    def __init__(self, config: DroneConfig, ctx: AviaryContext) -> None:
        """Loads the URDF and prepares all common vehicle machinery.

        Args:
            config (DroneConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        if ctx.physics_hz % config.control_hz != 0:
            raise ValueError(
                f"`physics_hz` ({ctx.physics_hz}) must be a multiple of "
                f"`control_hz` ({config.control_hz})."
            )
        self.config = config
        self.p = ctx.p
        self.np_random = ctx.np_random
        self.physics_hz = ctx.physics_hz
        self.physics_control_ratio = int(ctx.physics_hz / config.control_hz)
        self.physics_period = 1.0 / ctx.physics_hz
        self.control_period = 1.0 / config.control_hz

        # spawn
        self.start_pos = np.asarray(config.start_pos)
        self.start_orn = self.p.getQuaternionFromEuler(config.start_orn_euler)
        self.Id: int = self.p.loadURDF(
            config.resolved_urdf_path(),
            basePosition=self.start_pos,
            baseOrientation=self.start_orn,
            useFixedBase=False,
            flags=self.p.URDF_USE_INERTIA_FROM_FILE,
        )

        # the context components are instantiated against
        self.drone_ctx = DroneContext(
            p=ctx.p,
            uav_id=self.Id,
            physics_period=self.physics_period,
            np_random=ctx.np_random,
        )

        # subclasses append instantiated components here, in aux-state order
        self.components: list[ComponentInstance] = []

        # state and setpoint, populated by reset()/update_state()
        self.state: np.ndarray
        self.aux_state: np.ndarray
        self.setpoint: np.ndarray
        self.mode: int

        # custom controllers (1.0-compatible escape hatch)
        self.registered_controllers: dict[int, type[ControlClass]] = dict()
        self.instanced_controllers: dict[int, ControlClass] = dict()
        self.registered_base_modes: dict[int, int] = dict()

        # camera
        self.camera = (
            config.camera.instantiate(self.drone_ctx)
            if config.camera is not None
            else None
        )
        self.rgbaImg: np.ndarray
        self.depthImg: np.ndarray
        self.segImg: np.ndarray
        if config.camera is not None and config.camera.fps is not None:
            if ctx.physics_hz % config.camera.fps != 0:
                raise ValueError(
                    f"`camera.fps` ({config.camera.fps}) must roundly divide "
                    f"`physics_hz` ({ctx.physics_hz})."
                )
            self.physics_camera_ratio = int(ctx.physics_hz / config.camera.fps)
        else:
            self.physics_camera_ratio = 1

    # ------------------------------------------------------------------ #
    # the five-method driver protocol
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Resets the vehicle: pose, damping, components, then subclass hook."""
        self.p.resetBasePositionAndOrientation(self.Id, self.start_pos, self.start_orn)
        self.disable_artificial_damping()
        for component in self.components:
            component.reset()
        self._reset_hook()

    @abstractmethod
    def _reset_hook(self) -> None:
        """Subclass reset: set mode, zero setpoints/commands, reset controllers."""
        raise NotImplementedError

    @abstractmethod
    def update_control(self, physics_step: int) -> None:
        """Updates the flight control laws at the rate given by ``control_hz``.

        Args:
            physics_step (int): the current physics step; implementations
                return early unless ``physics_step % physics_control_ratio == 0``.
        """
        raise NotImplementedError

    @abstractmethod
    def update_physics(self) -> None:
        """Applies one physics step of all component forces."""
        raise NotImplementedError

    def update_state(self) -> None:
        """Reads the base state from the simulation; identical for all vehicles.

        Produces ``self.state`` as a (4, 3) array of [ang_vel, ang_pos,
        lin_vel, lin_pos] with velocities in the local frame, then hands the
        rotation matrix to ``_component_state_update`` and assembles
        ``self.aux_state`` by concatenating every component's ``get_states()``.
        """
        lin_pos, ang_pos = self.p.getBasePositionAndOrientation(self.Id)
        lin_vel, ang_vel = self.p.getBaseVelocity(self.Id)

        # express vels in local frame
        rotation = np.array(self.p.getMatrixFromQuaternion(ang_pos)).reshape(3, 3).T
        lin_vel = np.matmul(rotation, lin_vel)
        ang_vel = np.matmul(rotation, ang_vel)

        # ang_pos in euler form
        ang_pos = self.p.getEulerFromQuaternion(ang_pos)

        self.state = np.stack([ang_vel, ang_pos, lin_vel, lin_pos], axis=0)

        self._component_state_update(rotation)

        aux = [component.get_states() for component in self.components]
        self.aux_state = np.concatenate(aux) if aux else np.zeros((0,))

    def _component_state_update(self, rotation: np.ndarray) -> None:
        """Updates components that need simulation state; no-op by default.

        Args:
            rotation (np.ndarray): (3, 3) rotation matrix expressing world
                vectors in the local frame.
        """

    def update_last(self, physics_step: int) -> None:
        """Captures the camera image at the configured fps, if any.

        Args:
            physics_step (int): the current physics step.
        """
        if self.camera is not None and (physics_step % self.physics_camera_ratio == 0):
            self.rgbaImg, self.depthImg, self.segImg = self.camera.capture_image()

    # ------------------------------------------------------------------ #
    # modes and custom controllers (1.0-compatible)
    # ------------------------------------------------------------------ #

    @abstractmethod
    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        Args:
            mode (int): flight mode; valid values are vehicle-specific.
        """
        raise NotImplementedError

    def register_controller(
        self,
        controller_id: int,
        controller_constructor: type[ControlClass],
        base_mode: int,
    ) -> None:
        """Registers a custom controller that cascades into a base flight mode.

        Args:
            controller_id (int): mode ID to bind this controller to; must not
                collide with the vehicle's built-in modes.
            controller_constructor (type[ControlClass]): the controller class.
            base_mode (int): the built-in mode this controller's outputs are
                interpreted in.
        """
        self.registered_controllers[controller_id] = controller_constructor
        self.registered_base_modes[controller_id] = base_mode

    # ------------------------------------------------------------------ #
    # utilities (1.0-compatible)
    # ------------------------------------------------------------------ #

    def get_joint_info(self) -> None:
        """Debugging function displaying all joint IDs and names from the URDF."""
        infos = dict()
        for idx in range(self.p.getNumJoints(self.Id)):
            info = self.p.getJointInfo(self.Id, idx)
            infos[idx] = info[12]
        infos[-1] = "base"

        from pprint import pprint

        pprint(infos)

    def disable_artificial_damping(self) -> None:
        """Disables pybullet's artificial damping for accurate aerodynamics."""
        for idx in range(-1, self.p.getNumJoints(self.Id)):
            self.p.changeDynamics(self.Id, idx, linearDamping=0.0, angularDamping=0.0)
