"""Import trigger for vehicle and mixer configs.

Importing this module defines every vehicle/mixer config subclass, which
registers them in their family registries. It is auto-imported by the variant
machinery on a registry miss.
"""

from PyFlyt.core.vehicles.airship import AirshipConfig as AirshipConfig
from PyFlyt.core.vehicles.fixedwing import FixedwingConfig as FixedwingConfig
from PyFlyt.core.vehicles.multirotor import (
    GeometryMixerConfig as GeometryMixerConfig,
)
from PyFlyt.core.vehicles.multirotor import (
    MultirotorConfig as MultirotorConfig,
)
from PyFlyt.core.vehicles.multirotor import (
    SignMixerConfig as SignMixerConfig,
)
from PyFlyt.core.vehicles.quadplane import QuadplaneConfig as QuadplaneConfig
from PyFlyt.core.vehicles.rocket import RocketConfig as RocketConfig
