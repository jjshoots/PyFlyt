"""Onboard camera as a config, wrapping the 1.0 camera implementation."""

from __future__ import annotations

from PyFlyt.base import (
    ClassConfig,
    PositiveInt,
    StrictBool,
    StrictInt,
    Vec3,
)

# the camera implementation is unchanged from 1.0; the class physically moves
# here when `core.abstractions` is retired
from PyFlyt.core.abstractions.camera import Camera as Camera
from PyFlyt.core.components.base import DroneContext


class CameraConfig(ClassConfig):
    """Config for a drone-mounted camera.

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
        resolution (tuple[PositiveInt, PositiveInt]): [width, height].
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
        import numpy as np

        return Camera(
            p=ctx.p,
            uav_id=ctx.uav_id,
            camera_id=self.link_id,
            use_gimbal=self.use_gimbal,
            camera_FOV_degrees=self.FOV_degrees,
            camera_angle_degrees=self.angle_degrees,
            camera_resolution=self.resolution,
            camera_position_offset=np.asarray(self.position_offset),
            is_tracking_camera=self.is_tracking_camera,
            cinematic=self.cinematic,
        )
