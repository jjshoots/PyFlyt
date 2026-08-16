"""Import trigger for component configs.

Importing this module defines every component config subclass, which registers
each of them in the :class:`~PyFlyt.core.components.base.ComponentConfig`
family registry. It is auto-imported by the variant machinery on a registry
miss.
"""

from PyFlyt.core.components.boosters import BoostersConfig as BoostersConfig
from PyFlyt.core.components.boring_bodies import (
    BoringBodiesConfig as BoringBodiesConfig,
)
from PyFlyt.core.components.buoyancy import BuoyancyConfig as BuoyancyConfig
from PyFlyt.core.components.gimbals import GimbalsConfig as GimbalsConfig
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfacesConfig as LiftingSurfacesConfig,
)
from PyFlyt.core.components.motors import RotorsConfig as RotorsConfig
