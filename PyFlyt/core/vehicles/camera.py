"""The onboard camera: a config and the live sensor it instantiates.

A :class:`Camera` simulates a camera attached to a link on the drone. It can be
gimballed for a horizon-lock effect, and its field of view, tilt angle,
resolution and offset from the link are configurable. On capture it returns an
RGBA image, a depth map, and a segmentation map whose pixel values are the IDs
of the objects in view.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import numpy.typing as npt

from PyFlyt.base import ClassConfig, ClassInstance
from PyFlyt.base.types import (
    PositiveInt,
    StrictBool,
    StrictInt,
    Vec3,
)
from PyFlyt.core.components.base import DroneContext
from PyFlyt.core.utils.compile_helpers import check_numpy


class CameraConfig(ClassConfig):
    """Config for a vehicle-mounted camera.

    A camera is a sensor, not a physics component — it lives directly on the
    drone config rather than in the ``ComponentConfig`` family. (If more
    sensors arrive — IMU, lidar — they get their own family.)

    Attributes:
        fps (None | PositiveInt): capture rate; must roundly divide the
            aviary's ``physics_hz`` (validated at drone instantiation).
            ``None`` captures every physics step.
        link_id (StrictInt): URDF link the camera is attached to.
        use_gimbal (StrictBool): whether to lock the camera horizon.
        FOV_degrees (float): field of view.
        angle_degrees (float): downtilt from horizon when gimballed, else
            uptilt from horizon.
        resolution (tuple[PositiveInt, PositiveInt]): (height, width) of the
            captured images, in pixels. Note the order: rows first.
        position_offset (Vec3): camera offset from the link center.
        is_tracking_camera (StrictBool): focus on the vehicle body instead of
            at infinity.
        cinematic (StrictBool): it's not a bug, it's a feature.
    """

    fps: None | PositiveInt = None
    link_id: StrictInt = 0
    use_gimbal: StrictBool = False
    FOV_degrees: float = 90.0
    angle_degrees: float = 0.0
    resolution: tuple[PositiveInt, PositiveInt] = (128, 128)
    position_offset: Vec3 = (0.0, 0.0, 0.0)
    is_tracking_camera: StrictBool = False
    cinematic: StrictBool = False

    def instantiate(self, ctx: DroneContext) -> Camera:
        """Instantiates the live camera.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            Camera: the live camera.
        """
        return Camera(self, ctx)


class Camera(ClassInstance):
    """A live camera attached to a link of the owning drone.

    The projection matrix is fixed at construction; the view matrix follows the
    link's pose and is recomputed on every access.
    """

    def __init__(self, config: CameraConfig, ctx: DroneContext) -> None:
        """Precomputes the projection matrix and the offset arrays.

        Args:
            config (CameraConfig): the config describing this camera.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        check_numpy()
        if config.is_tracking_camera and config.use_gimbal:
            warnings.warn(
                "Use_gimbal and is_tracking_camera are both enabled. This will lead to funky behaviour."
            )

        self.config = config
        self.ctx = ctx

        self.resolution = np.array(config.resolution)
        self.proj_mat = ctx.p.computeProjectionMatrixFOV(
            fov=config.FOV_degrees,
            aspect=float(config.resolution[1] / config.resolution[0]),
            nearVal=0.1,
            farVal=255.0,
        )

        # an offset from the link center moves the eye; skip the math when zero
        self.position_offset = np.asarray(config.position_offset)
        self.has_position_offset = bool(np.sum(np.abs(self.position_offset)) != 0.0)

    @property
    def view_mat(self) -> tuple[float, ...]:
        """The view matrix for the camera's current pose.

        Returns:
            tuple[float, ...]: the (4, 4) view matrix, flattened.
        """
        p = self.ctx.p

        # get the state of the camera on the robot
        camera_state = p.getLinkState(self.ctx.uav_id, self.config.link_id)

        # pose and rot depends on offset if any
        position = np.array(camera_state[0])
        if self.has_position_offset:
            offset_rotation = np.array(
                p.getMatrixFromQuaternion(camera_state[1])
            ).reshape(3, 3)
            offset_rotation = (
                offset_rotation.T if self.config.cinematic else offset_rotation
            )
            position += np.matmul(offset_rotation, self.position_offset)

        # simulate gimballed camera if needed
        rotation = np.array(p.getEulerFromQuaternion(camera_state[1]))
        if self.config.use_gimbal:
            # camera tilted downward for gimballed mode
            rotation[0] = 0.0
            rotation[1] = -self.config.angle_degrees / 180 * math.pi
        else:
            # camera tilted upward for FPV mode
            rotation[1] += self.config.angle_degrees / 180 * math.pi
        rotation = np.array(p.getQuaternionFromEuler(rotation))
        rotation = np.array(p.getMatrixFromQuaternion(rotation)).reshape(3, 3)
        up_vector = np.matmul(rotation, np.array([0.0, 0.0, 1.0]))

        # where does the camera have the best focus
        if self.config.is_tracking_camera:
            target = camera_state[0]
        else:
            target = np.matmul(rotation, np.array([1000, 0, 0])) + position

        return p.computeViewMatrix(
            cameraEyePosition=position,
            cameraTargetPosition=target,
            cameraUpVector=up_vector,
        )

    def capture_image(
        self,
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32], npt.NDArray[np.int32]]:
        """Captures the 3 relevant images from the camera.

        Returns:
            tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32], npt.NDArray[np.int32]]:
                rgbaImg, depthImg, segImg, each (height, width, channels).
        """
        _, _, rgbaImg, depthImg, segImg = self.ctx.p.getCameraImage(
            height=self.resolution[0],
            width=self.resolution[1],
            viewMatrix=self.view_mat,
            projectionMatrix=self.proj_mat,
        )

        rgbaImg = np.asarray(rgbaImg).reshape(
            self.resolution[0], self.resolution[1], -1
        )
        depthImg = np.asarray(depthImg).reshape(
            self.resolution[0], self.resolution[1], -1
        )
        segImg = np.asarray(segImg).reshape(self.resolution[0], self.resolution[1], -1)

        return rgbaImg, depthImg, segImg
