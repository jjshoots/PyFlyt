# Variant families

Some fields accept more than one Config class. A variant family makes this possible and keeps the field serializable.

For example, the `drones` field of an `AviaryConfig` accepts multirotors, fixed-wing vehicles and rockets.
Its `wind` field accepts each wind field Config.
The snippets of this page run in order as one script.

## The `variant` field

A variant family has a root Config class.
PyFlyt registers each subclass of the root under a string.
That string is the variant, and each subclass holds it in the `variant` field.

```python
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X, DroneConfig

print(QUADX_CF2X.variant)  # multirotor
print(FIXEDWING_DEFAULT.variant)  # fixedwing
print(sorted(DroneConfig.__registry__))
```

PyFlyt derives the variant from the class name.
It removes the `Config` suffix and converts the remainder to snake case.
Thus `MultirotorConfig` gives `multirotor`, and `QuadXCascadeConfig` gives `quad_x_cascade`.

The field tables of the documentation do not show the `variant` field, because the class sets it.
The line `Variant:` below the name of a class gives its variant.

Python registers a class when it defines the class.
Thus your own Config class is in its variant family after Python imports its module.

## The variant families of PyFlyt

| Root | Module | Variants |
| --- | --- | --- |
| `DroneConfig` | `PyFlyt.core.vehicles` | `multirotor`, `fixedwing`, `rocket`, `quadplane`, `airship` |
| `ComponentConfig` | `PyFlyt.core.components` | `rotors`, `lifting_surfaces`, `boring_bodies`, `boosters`, `gimbals`, `buoyancy` |
| `MixerConfig` | `PyFlyt.core.vehicles` | `sign_mixer`, `geometry_mixer` |
| `FlightControllerConfig` | `PyFlyt.core.vehicles.controllers` | `quad_x_cascade` |
| `ModeControllerConfig` | `PyFlyt.core.vehicles.controllers` | None. You add them. See [Add a mode controller](../how_to/custom_mode_controller). |
| `WindFieldConfig` | `PyFlyt.core.wind` | `constant_wind`, `power_law_wind`, `gust_wind`, `thermal_wind` |
| `DistributionConfig` | `PyFlyt.base` | `uniform`, `normal`, `scaled`, `shifted`, `choice` |

## The `resolve` method

When you dump a Config, the dump contains the `variant`.
Sometimes you know only the variant family of the data.
In that case, call `resolve` on the root.
`resolve` finds the class of the variant and validates the data against that class.

```{pyflyt-diagram} variant_dispatch
:alt: JSON data with the variant fixedwing goes to the registry of DroneConfig. The registry maps each variant to a Config class. The entry fixedwing selects FixedwingConfig, which validates the data.

How `DroneConfig.resolve` selects a class. The `variant` in the data is the key into the registry of the variant family.
```

```python
data = QUADX_CF2X.model_dump()
print(data["variant"])  # multirotor

loaded = DroneConfig.resolve(data)
print(type(loaded).__name__, loaded == QUADX_CF2X)  # MultirotorConfig True
```

Do not call `model_validate` on a root.
It validates against the fields of the root only.
Thus it rejects each field of the subclass as unknown.

```python
import pydantic

try:
    DroneConfig.model_validate(data)
except pydantic.ValidationError as error:
    print(error.error_count(), "errors")
```

Do not call the constructor of a root.
`WindFieldConfig(...)` raises `TypeError` and names `resolve`.
To make a member from data, call `resolve` on the root.
To make a member in code, call the constructor of the subclass.

```python
from PyFlyt.core.wind import ConstantWindConfig, WindFieldConfig

wind = WindFieldConfig.resolve({"variant": "constant_wind", "velocity": (1.0, 0.0, 0.0)})
print(type(wind).__name__)  # ConstantWindConfig
print(wind == ConstantWindConfig(velocity=(1.0, 0.0, 0.0)))  # True

try:
    WindFieldConfig(variant="constant_wind")
except TypeError as error:
    print("TypeError")
```

## Fields that accept each variant: `AnyVariant`

A field that accepts each member of a variant family has an `Any*Config` alias as its type.
At runtime, the alias is `AnyVariant(Root)`.
It converts an input dict to the class that the `variant` names.
It dumps each field of the concrete subclass.
A type checker sees the root class only.

```python
from typing import TYPE_CHECKING

from PyFlyt.base import AnyVariant, FrozenModel

if TYPE_CHECKING:
    AnyDroneConfig = DroneConfig
else:
    AnyDroneConfig = AnyVariant(DroneConfig)


class Hangar(FrozenModel):
    """A list of vehicles of each kind.

    Attributes:
        vehicles (list[AnyDroneConfig]): the vehicles.
    """

    vehicles: list[AnyDroneConfig]


hangar = Hangar(vehicles=[QUADX_CF2X, FIXEDWING_DEFAULT])
again = Hangar.model_validate(hangar.model_dump())
print([type(vehicle).__name__ for vehicle in again.vehicles])
```

These fields use such an alias:

- `AviaryConfig.drones` and `AviaryConfig.wind`
- `MultirotorConfig.mixer` and `MultirotorConfig.controller`
- `DroneConfig.mode_controllers`
- `Randomizer.rules`

Thus a full `AviaryConfig` goes to JSON and back without loss. See [Serialization](serialization).

## A new variant family

To start a variant family, set `__variant_family__ = True` on the root.

The members can be in more than one module.
In that case, also set `__registry_module__` to a module that imports all of them.
PyFlyt imports that module when it does not find a variant.
Thus PyFlyt can load data before your code imports the module of the member.

```python
from PyFlyt.base import ClassConfig


class SensorConfig(ClassConfig):
    """Root of the variant family for sensors."""

    __variant_family__ = True

    def instantiate(self) -> str:
        """Returns a description of the sensor.

        Returns:
            str: the variant of this sensor.
        """
        return self.variant


class LidarConfig(SensorConfig):
    """A lidar.

    Attributes:
        beams (int): number of beams.
    """

    beams: int = 16


print(SensorConfig.resolve({"variant": "lidar", "beams": 32}))
```

Some subclasses are only a shared base, and no data names them as a variant.
Set `__variant_abstract__ = True` on such a subclass to keep it out of the registry.

Two members of one variant family cannot derive the same variant.
The second class definition raises `ConfigRegistrationError`.
