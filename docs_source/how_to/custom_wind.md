# Add a wind field

This guide adds a thermal to PyFlyt: a column of air that moves up.
PyFlyt has a full thermal model, `ThermalWindConfig`. This guide writes a smaller model with the name `ColumnWindConfig`.
The updraft is strongest on the axis of the column.

A wind field in the config tree is 2 classes.
A `WindFieldConfig` subclass holds the parameters. A `WindField` subclass computes the wind.
[Wind](../concepts/wind) explains the design.
The snippets of this page run in order as one script.

## 1. Write the Config class

1. Subclass `WindFieldConfig`.
2. Add one field for each parameter.
3. Implement `instantiate` in one line.

```python
from __future__ import annotations

import numpy as np

from PyFlyt.base.types import FloatArray, NonNegativeFloat, PositiveFloat, Vec2
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.wind import WindField, WindFieldConfig


class ColumnWindConfig(WindFieldConfig):
    """A Gaussian column of rising air.

    Attributes:
        centre (Vec2): x and y of the axis of the thermal.
        radius (PositiveFloat): distance from the axis at which the updraft
            has dropped to about 61 % of its peak.
        peak_updraft (float): vertical wind on the axis, in m/s.
        turbulence (NonNegativeFloat): standard deviation of the noise added
            to every axis, in m/s.
    """

    centre: Vec2 = (0.0, 0.0)
    radius: PositiveFloat = 2.0
    peak_updraft: float = 2.0
    turbulence: NonNegativeFloat = 0.0

    def instantiate(self, np_random: np.random.Generator) -> ColumnWind:
        """Instantiates the live wind field.

        Args:
            np_random (np.random.Generator): the random generator of the simulation.

        Returns:
            ColumnWind: the live wind field.
        """
        return ColumnWind(self, np_random)
```

Python registers the class in the `WindFieldConfig` variant family when it defines the class.
The variant is `column_wind`.

## 2. Write the Instance class

1. Subclass `WindField`.
2. Implement `__call__(time, position)`. `position` is an `(n, 3)` array.
3. Return the `(n, 3)` wind velocities at those positions, in the ground frame.

The base class stores `self.config` and `self.np_random`.
Use `self.np_random` for each random number. Then a seeded simulation gives the same wind again.

```python
class ColumnWind(WindField):
    """The live thermal."""

    def __init__(self, config: ColumnWindConfig, np_random: np.random.Generator) -> None:
        """Stacks the centre into an array.

        Args:
            config (ColumnWindConfig): the Config of this wind field.
            np_random (np.random.Generator): the random generator of the simulation.
        """
        super().__init__(config, np_random)
        self.config: ColumnWindConfig = config
        self.centre: FloatArray = np.array(config.centre, dtype=np.float64)

    def __call__(self, time: float, position: FloatArray) -> FloatArray:
        """Computes the wind velocity at each queried position.

        Args:
            time (float): simulation time in seconds; this wind field is steady.
            position (FloatArray): (n, 3) query positions.

        Returns:
            FloatArray: (n, 3) wind velocities.
        """
        offset = np.linalg.norm(position[:, :2] - self.centre, axis=-1)
        wind = np.zeros_like(position, dtype=np.float64)
        wind[:, 2] = self.config.peak_updraft * np.exp(
            -0.5 * (offset / self.config.radius) ** 2
        )
        if self.config.turbulence > 0.0:
            wind += self.config.turbulence * self.np_random.standard_normal(wind.shape)
        return wind
```

Each component calls the wind field one time for each physics step.
If your wind field changes with time, compute the change from the `time` argument.
Do not change it on each call. Then each component gets the same wind at one time.
`GustWind` in `PyFlyt.core.wind.models` is an example.

## 3. Use the wind field

Set the Config as the `wind` field of an `AviaryConfig`.

```python
config = AviaryConfig(
    drones=[QUADX_CF2X],
    wind=ColumnWindConfig(peak_updraft=3.0, turbulence=0.1),
)
aviary = config.instantiate(np_random=np.random.default_rng(0))

# mode 6 with a zero setpoint holds zero ground velocity
aviary.set_mode(6)
for _ in range(240):
    aviary.step()

assert aviary.wind_field is not None
print(aviary.wind_field(0.0, np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0]]))[:, 2])
aviary.disconnect()
```

The last line prints the updraft at 2 positions.
The updraft is strong on the axis and near zero at 10 m from the axis.

To use the wind field in an environment, set it as the `wind` field of the environment Config, for example `QuadXHoverEnvConfig(wind=ColumnWindConfig(peak_updraft=3.0))`.

## 4. Check the result

Make sure that the wind field goes to JSON and back again with the same hash.

```python
print(config.model_dump()["wind"])
loaded = AviaryConfig.model_validate_json(config.model_dump_json())
print(type(loaded.wind).__name__, loaded.hash == config.hash)  # ColumnWindConfig True
```

## Notes

- A wind field has an effect on a vehicle through its components.
- Drag bodies (`BoringBodies`) and lifting surfaces (`LiftingSurfaces`) feel the wind.
- Rotors feel the wind only if you set `rotor_drag_coef`.
- The quadrotor preset has one small drag body, thus the effect is small. The effect on a fixed-wing vehicle is large.
- For a short test, you can call `aviary.register_wind_field_function(function)` on an Aviary.
- That function is not in the config tree, and `aviary.reset()` removes it. Refer to [Wind](../concepts/wind).
