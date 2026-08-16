"""Vehicles for PyFlyt 2.0: config-driven drones following the driver protocol."""

from PyFlyt.core.vehicles.airship import Airship, AirshipConfig
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance
from PyFlyt.core.vehicles.camera import CameraConfig
from PyFlyt.core.vehicles.fixedwing import Fixedwing, FixedwingConfig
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
    QUADPLANE_DEFAULT,
    QUADX_CF2X,
    ROCKET_DEFAULT,
)
from PyFlyt.core.vehicles.quadplane import Quadplane, QuadplaneConfig
from PyFlyt.core.vehicles.rocket import Rocket, RocketConfig
