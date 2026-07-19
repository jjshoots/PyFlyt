"""Vehicles for PyFlyt 2.0: config-driven drones following the driver protocol."""

from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance
from PyFlyt.core.vehicles.camera import CameraConfig
from PyFlyt.core.vehicles.multirotor import (
    GeometryMixerConfig,
    Mixer,
    MixerConfig,
    Multirotor,
    MultirotorConfig,
    SignMixerConfig,
)
