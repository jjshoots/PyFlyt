"""Domain bases for vehicles: drone configs, instances, and the driver protocol.

A *vehicle* (drone) is described entirely by a :class:`DroneConfig` — URDF
path, components, controller, sensors, spawn pose — and comes alive as a
:class:`DroneInstance`.

The instance keeps PyFlyt 1.0's five-method driver protocol (``reset``,
``update_control``, ``update_physics``, ``update_state``, ``update_last``)
because that protocol *is* the Aviary <-> drone contract; what 2.0 changes is
construction (config-driven, no YAML/path conventions) and how much machinery
lives in the base: state estimation, component bookkeeping, mode-controller
dispatch, and camera capture are implemented exactly once here.
"""

from __future__ import annotations

import os
from abc import abstractmethod
from collections.abc import Sequence
from pprint import pprint
from typing import NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
from pybullet_utils import bullet_client
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base import ClassConfig, ClassInstance
from PyFlyt.base.types import FloatArray, PositiveInt, StrictStr, Vec3
from PyFlyt.core.components.base import (
    ComponentInstance,
    DroneContext,
    SimulationHandle,
)
from PyFlyt.core.vehicles.camera import Camera, CameraConfig
from PyFlyt.core.vehicles.controllers.base import (
    AnyModeControllerConfig,
    ModeController,
)


class AviaryHandle(SimulationHandle, Protocol):
    """What a drone needs of the simulation that spawns it.

    The ``SimulationHandle`` its components act through, plus the raw PyBullet
    client for the calls only a vehicle makes (loading its URDF, reading its
    base velocity, resetting its pose). The ``Aviary`` satisfies this
    protocol; naming it here instead of importing the ``Aviary`` keeps the
    vehicle layer below the simulation layer.

    Attributes:
        client (bullet_client.BulletClient): the owned PyBullet client.
    """

    client: bullet_client.BulletClient


class AviaryContext(NamedTuple):
    """Runtime handles the aviary provides when instantiating a drone.

    Runtime-only state — never serialized, never part of a config's hash.

    Attributes:
        p (AviaryHandle): the aviary spawning the drone. It is the
            ``SimulationHandle`` the drone's components act through, and owns
            the raw PyBullet client as ``p.client``.
        physics_hz (int): physics looprate of the simulation.
        np_random (np.random.Generator): the simulation's random generator.
    """

    p: AviaryHandle
    physics_hz: int
    np_random: np.random.Generator


class DroneConfig(ClassConfig):
    """Family root for all vehicle configs.

    Attributes:
        urdf_path (StrictStr): path to the vehicle's URDF; absolute, or relative to
            PyFlyt's bundled ``models/`` directory.
        start_pos (Vec3): spawn position; part of the config tree so an
            experiment's hash captures placement.
        start_orn_euler (Vec3): spawn orientation in Euler angles (radians).
        control_hz (PositiveInt): control looprate; must divide the aviary's
            ``physics_hz`` (checked at instantiation).
        camera (None | CameraConfig): optional onboard camera.
        mode_controllers (tuple[AnyModeControllerConfig, ...]): custom flight
            modes; each controller adds its ``mode`` id to the vehicle and
            cascades into one of the built-in modes.
    """

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.vehicles._registry"

    urdf_path: StrictStr
    start_pos: Vec3 = (0.0, 0.0, 1.0)
    start_orn_euler: Vec3 = (0.0, 0.0, 0.0)
    control_hz: PositiveInt = 120
    camera: None | CameraConfig = None
    # `tuple[...]`, not `FrozenSequence`: the type checker's view of
    # `FrozenSequence` is a descriptor, which cannot take the `()` default
    mode_controllers: tuple[AnyModeControllerConfig, ...] = ()

    @abstractmethod
    def builtin_modes(self) -> Sequence[int]:
        """The flight modes this vehicle implements itself.

        Custom ``mode_controllers`` add modes on top of these and cascade into
        them.

        Returns:
            Sequence[int]: the built-in flight mode ids.
        """
        raise NotImplementedError

    def flight_modes(self) -> tuple[int, ...]:
        """Every flight mode this vehicle accepts in ``set_mode``.

        Returns:
            tuple[int, ...]: the built-in modes, then the modes of the
                configured ``mode_controllers``.
        """
        return (
            *self.builtin_modes(),
            *(controller.mode for controller in self.mode_controllers),
        )

    @model_validator(mode="after")
    def _check_mode_controllers(self) -> DroneConfig:
        """Requires each mode controller to add a new mode over a built-in one.

        Returns:
            DroneConfig: the validated config.

        Raises:
            ValueError: if a controller's ``mode`` is a built-in mode or is
                used by two controllers, or if its ``base_mode`` is not a
                built-in mode.
        """
        builtin = sorted(self.builtin_modes())
        taken: set[int] = set()
        for controller in self.mode_controllers:
            if controller.mode in builtin:
                raise ValueError(
                    f"`mode_controllers` has a controller on `mode` "
                    f"{controller.mode}, which is a built-in mode of this "
                    f"vehicle ({builtin}); pick an unused mode id."
                )
            if controller.mode in taken:
                raise ValueError(
                    f"`mode_controllers` has two controllers on `mode` "
                    f"{controller.mode}; each needs its own mode id."
                )
            if controller.base_mode not in builtin:
                raise ValueError(
                    f"`mode_controllers` has a controller with `base_mode` "
                    f"{controller.base_mode}, which is not a built-in mode of "
                    f"this vehicle ({builtin})."
                )
            taken.add(controller.mode)
        return self

    def with_pose(
        self, start_pos: Vec3, start_orn_euler: Vec3 = (0.0, 0.0, 0.0)
    ) -> Self:
        """Returns a copy of this config with a new spawn pose.

        Args:
            start_pos (Vec3): spawn position.
            start_orn_euler (Vec3): spawn orientation in Euler angles (radians).

        Returns:
            Self: a copy with the new pose, of the same vehicle class.
        """
        return self.replace(
            {"start_pos": start_pos, "start_orn_euler": start_orn_euler}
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
    ``self.components``), base state estimation, mode-controller dispatch,
    and fps-gated camera capture. Subclasses implement ``update_control``
    and ``update_physics``, and may extend ``_component_state_update``.
    """

    def __init__(self, config: DroneConfig, ctx: AviaryContext) -> None:
        """Loads the URDF and prepares all common vehicle machinery.

        Args:
            config (DroneConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        # checked here, not on the config: `physics_hz` belongs to the aviary
        # and is only known through the runtime context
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
        self.start_orn = self.p.client.getQuaternionFromEuler(config.start_orn_euler)
        self.Id: int = self.p.client.loadURDF(
            config.resolved_urdf_path(),
            basePosition=self.start_pos,
            baseOrientation=self.start_orn,
            useFixedBase=False,
            flags=self.p.client.URDF_USE_INERTIA_FROM_FILE,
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

        # the base state is zero until the first update_state(), so a mode
        # change during the first reset() presets its setpoint from zeros
        self.state: FloatArray = np.zeros((4, 3))
        self.aux_state: FloatArray
        self.setpoint: FloatArray
        self.mode: int

        # custom flight modes, keyed by the mode id each controller adds
        self.mode_controllers: dict[int, ModeController] = {
            controller.mode: controller.instantiate(self.control_period)
            for controller in config.mode_controllers
        }

        # camera
        self.camera: None | Camera = (
            config.camera.instantiate(self.drone_ctx)
            if config.camera is not None
            else None
        )
        self.rgbaImg: npt.NDArray[np.uint8]
        self.depthImg: npt.NDArray[np.float32]
        self.segImg: npt.NDArray[np.int32]
        if config.camera is not None and config.camera.fps is not None:
            # checked here for the same reason as `control_hz` above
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
        self.p.client.resetBasePositionAndOrientation(
            self.Id, self.start_pos, self.start_orn
        )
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
        lin_vel, ang_vel = self.p.client.getBaseVelocity(self.Id)

        # express vels in local frame
        rotation = np.array(self.p.getMatrixFromQuaternion(ang_pos)).reshape(3, 3).T
        lin_vel = np.matmul(rotation, lin_vel)
        ang_vel = np.matmul(rotation, ang_vel)

        # ang_pos in euler form
        ang_pos = self.p.client.getEulerFromQuaternion(ang_pos)

        self.state = np.stack([ang_vel, ang_pos, lin_vel, lin_pos], axis=0)

        self._component_state_update(rotation)

        aux = [component.get_states() for component in self.components]
        self.aux_state = np.concatenate(aux) if aux else np.zeros((0,))

    def _component_state_update(self, rotation: FloatArray) -> None:
        """Updates components that need simulation state; no-op by default.

        Args:
            rotation (FloatArray): (3, 3) rotation matrix expressing world
                vectors in the local frame.
        """

    def update_last(self, physics_step: int) -> None:
        """Captures the camera image at the configured fps, if any.

        Args:
            physics_step (int): the current physics step.
        """
        if self.camera is not None and (physics_step % self.physics_camera_ratio == 0):
            self.rgbaImg, self.depthImg, self.segImg = self.camera.capture_image()

    def weight(self) -> float:
        """The weight of the vehicle: its whole-body mass times gravity.

        Both are read from the simulation: the mass of the base and every link
        of the loaded body, and the downward gravity the aviary set.

        Returns:
            float: the weight, N; zero if gravity does not point down.
        """
        mass = sum(
            self.p.getDynamicsInfo(self.Id, link)[0]
            for link in range(-1, self.p.getNumJoints(self.Id))
        )
        gravity = self.p.client.getPhysicsEngineParameters()["gravityAccelerationZ"]
        return float(mass * max(0.0, -gravity))

    # ------------------------------------------------------------------ #
    # modes and mode controllers
    # ------------------------------------------------------------------ #

    @abstractmethod
    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        Args:
            mode (int): flight mode; valid values are vehicle-specific.
        """
        raise NotImplementedError

    def _select_mode(self, mode: int) -> int:
        """Stores a valid ``mode`` and resolves it to a built-in mode.

        A mode added by a mode controller resets that controller and resolves
        to the built-in mode it cascades into; a built-in mode resolves to
        itself.

        Args:
            mode (int): the flight mode being selected.

        Returns:
            int: the built-in mode that ``mode`` resolves to.

        Raises:
            ValueError: if ``mode`` is neither a built-in mode nor the mode of
                one of the configured ``mode_controllers``.
        """
        valid = set(self.config.flight_modes())
        if mode not in valid:
            raise ValueError(
                f"`mode` must be one of {sorted(valid)} (built-in modes and "
                f"configured `mode_controllers`), got {mode}."
            )

        self.mode = mode

        controller = self.mode_controllers.get(mode)
        if controller is None:
            return mode
        controller.reset()
        return controller.config.base_mode

    def _cascade_mode_controller(self) -> tuple[int, FloatArray]:
        """Runs the selected mode's controller, if the mode has one.

        Returns:
            tuple[int, FloatArray]: the built-in mode to run and its setpoint:
                the controller's base mode and output, or the current mode and
                setpoint unchanged when the mode is built-in.
        """
        controller = self.mode_controllers.get(self.mode)
        if controller is None:
            return self.mode, self.setpoint
        return controller.config.base_mode, controller.step(self.state, self.setpoint)

    # ------------------------------------------------------------------ #
    # utilities (1.0-compatible)
    # ------------------------------------------------------------------ #

    def get_joint_info(self) -> None:
        """Debugging function displaying all joint IDs and names from the URDF."""
        infos: dict[int, str] = {}
        for idx in range(self.p.getNumJoints(self.Id)):
            info = self.p.client.getJointInfo(self.Id, idx)
            infos[idx] = info[12]
        infos[-1] = "base"
        pprint(infos)

    def disable_artificial_damping(self) -> None:
        """Disables pybullet's artificial damping for accurate aerodynamics."""
        for idx in range(-1, self.p.getNumJoints(self.Id)):
            # a vehicle-only use of `changeDynamics` (the handle types the
            # mass-properties form that components call), so go to the client
            self.p.client.changeDynamics(
                self.Id, idx, linearDamping=0.0, angularDamping=0.0
            )
