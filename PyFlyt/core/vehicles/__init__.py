"""Vehicles for PyFlyt 2.0: config-driven drones following the driver protocol."""

from PyFlyt.core.vehicles.airship import (
    Airship,
    AirshipConfig,
)
from PyFlyt.core.vehicles.base import (
    AviaryContext,
    AviaryHandle,
    DroneConfig,
    DroneInstance,
)
from PyFlyt.core.vehicles.camera import (
    Camera,
    CameraConfig,
)
from PyFlyt.core.vehicles.controllers import (
    PID,
    FlightController,
    FlightControllerConfig,
    ModeController,
    ModeControllerConfig,
    PIDConfig,
    QuadXCascade,
    QuadXCascadeConfig,
    SetpointBounds,
)
from PyFlyt.core.vehicles.fixedwing import (
    Fixedwing,
    FixedwingConfig,
)
from PyFlyt.core.vehicles.multirotor import (
    GeometryMixerConfig,
    Mixer,
    MixerConfig,
    Multirotor,
    MultirotorConfig,
    SignMixerConfig,
)
from PyFlyt.core.vehicles.presets import (
    ACROWING,
    AIRSHIP_DEFAULT,
    FIXEDWING_DEFAULT,
    GLIDER,
    MORPHOLOGY_FRAMES,
    QUADPLANE_DEFAULT,
    QUADX_CF2X,
    ROCKET_DEFAULT,
)
from PyFlyt.core.vehicles.quadplane import (
    Quadplane,
    QuadplaneConfig,
)
from PyFlyt.core.vehicles.rocket import (
    Rocket,
    RocketConfig,
)

__all__ = [
    "ACROWING",
    "AIRSHIP_DEFAULT",
    "Airship",
    "AirshipConfig",
    "AviaryContext",
    "AviaryHandle",
    "Camera",
    "CameraConfig",
    "DroneConfig",
    "DroneInstance",
    "FIXEDWING_DEFAULT",
    "Fixedwing",
    "FixedwingConfig",
    "FlightController",
    "FlightControllerConfig",
    "GLIDER",
    "GeometryMixerConfig",
    "MORPHOLOGY_FRAMES",
    "Mixer",
    "MixerConfig",
    "ModeController",
    "ModeControllerConfig",
    "Multirotor",
    "MultirotorConfig",
    "PID",
    "PIDConfig",
    "QUADPLANE_DEFAULT",
    "QUADX_CF2X",
    "QuadXCascade",
    "QuadXCascadeConfig",
    "Quadplane",
    "QuadplaneConfig",
    "ROCKET_DEFAULT",
    "Rocket",
    "RocketConfig",
    "SetpointBounds",
    "SignMixerConfig",
]
