"""Drone components for PyFlyt 2.0: config-driven, vectorized physics elements."""

from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
    SimulationHandle,
)
from PyFlyt.core.components.boosters import (
    Boosters,
    BoostersConfig,
    BoosterSpec,
)
from PyFlyt.core.components.boring_bodies import (
    BoringBodies,
    BoringBodiesConfig,
    BoringBodySpec,
)
from PyFlyt.core.components.buoyancy import (
    Buoyancy,
    BuoyancyConfig,
    BuoyancySpec,
)
from PyFlyt.core.components.gimbals import (
    Gimbals,
    GimbalsConfig,
    GimbalSpec,
)
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfaces,
    LiftingSurfacesConfig,
    LiftingSurfaceSpec,
)
from PyFlyt.core.components.motors import (
    BatterySpec,
    Motors,
    RotorFaultSpec,
    RotorsConfig,
    RotorSpec,
)

__all__ = [
    "BatterySpec",
    "BoosterSpec",
    "Boosters",
    "BoostersConfig",
    "BoringBodies",
    "BoringBodiesConfig",
    "BoringBodySpec",
    "Buoyancy",
    "BuoyancyConfig",
    "BuoyancySpec",
    "ComponentConfig",
    "ComponentInstance",
    "DroneContext",
    "GimbalSpec",
    "Gimbals",
    "GimbalsConfig",
    "LiftingSurfaceSpec",
    "LiftingSurfaces",
    "LiftingSurfacesConfig",
    "Motors",
    "RotorFaultSpec",
    "RotorSpec",
    "RotorsConfig",
    "SimulationHandle",
]
