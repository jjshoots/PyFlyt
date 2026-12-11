"""PyFlyt core: the config-driven simulation and the primitives to build vehicles.

The simulation entry points are exported here. Vehicles and their presets are
in :mod:`PyFlyt.core.vehicles`, components in :mod:`PyFlyt.core.components`,
and wind fields in :mod:`PyFlyt.core.wind`.
"""

from PyFlyt.core.simulation import Aviary, AviaryConfig, ObstacleShape, ObstacleSpec
from PyFlyt.core.utils.load_objs import loadOBJ, obj_collision, obj_visual

__all__ = [
    "Aviary",
    "AviaryConfig",
    "ObstacleShape",
    "ObstacleSpec",
    "loadOBJ",
    "obj_collision",
    "obj_visual",
]
