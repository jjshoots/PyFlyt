# Wind

A wind field is a function from a time and a set of positions to the wind velocity at each position.

Rotors use the wind for rotor drag.
Drag bodies and wings use it also.
Each of these components subtracts the wind velocity from its own velocity.
The result is the airflow that the component feels.
The snippets of this page run in order as one script.

## Wind as a Config

The wind fields of PyFlyt are members of the `WindFieldConfig` variant family, in `PyFlyt.core.wind`.
Set one as the `wind` field of an `AviaryConfig` or of an environment Config.
PyFlyt then serializes the wind with the Config, and the hash includes it.

| Config | Wind |
| --- | --- |
| {py:class}`~PyFlyt.core.wind.models.ConstantWindConfig` | The same wind at each position and at each time |
| {py:class}`~PyFlyt.core.wind.models.PowerLawWindConfig` | A wind that increases with height: `reference_velocity * (z / reference_height) ** exponent` |
| {py:class}`~PyFlyt.core.wind.models.GustWindConfig` | A mean wind and a gust. The gust is an Ornstein-Uhlenbeck process on each axis. It is the same at each position. |
| {py:class}`~PyFlyt.core.wind.thermal.ThermalWindConfig` | Columns of rising air (thermals) below a ceiling, with no change in time |

Each velocity is in the ground frame, in m/s.
Each link goes to the fields of that Config.
## Example: wind in an environment

```python
from PyFlyt.core.wind import PowerLawWindConfig
from PyFlyt.gymnasium_envs import FixedwingWaypointsEnvConfig

env_config = FixedwingWaypointsEnvConfig(
    wind=PowerLawWindConfig(reference_velocity=(3.0, 0.0, 0.0)),
)
env = env_config.instantiate()
env.reset(seed=0)
env.close()
```

To get a new wind on each reset, set `wind_randomizer` in place of `wind`.

## Example: a gust in a simulation

```python
import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.wind import GustWindConfig

config = AviaryConfig(
    drones=[QUADX_CF2X],
    wind=GustWindConfig(
        mean_velocity=(2.0, 0.0, 0.0),
        intensity=(0.5, 0.5, 0.2),
        time_constant=2.0,
    ),
)
aviary = config.instantiate(np_random=np.random.default_rng(0))
aviary.set_mode(7)
for _ in range(240):
    aviary.step()

# the live wind field: (time, (n, 3) positions) -> (n, 3) velocities
assert aviary.wind_field is not None
print(aviary.wind_field(aviary.elapsed_time, np.array([[0.0, 0.0, 1.0]])))
aviary.disconnect()
```

The gust uses the random generator that you give to `instantiate`.
Thus a simulation with a seed gives the same gusts each time.

## The live wind field

`aviary.wind_field` is the live wind field. It is `None` if the Config has no wind.
On each `reset()`, the Aviary builds the wind field from the Config.
It does this before it spawns the vehicles.

Each live wind field has one call signature, `WindFunction`:

```text
(time: float, position: (n, 3) array) -> (n, 3) array of velocities
```

## A plain function as a wind field

You can also register a plain function on a live Aviary.
This is quick, and it is good for a short experiment.

```python
from PyFlyt.base.types import FloatArray


def updraft(time: float, position: FloatArray) -> FloatArray:
    """A wind of 1 m/s up at each position.

    Args:
        time (float): simulation time in seconds.
        position (FloatArray): (n, 3) query positions.

    Returns:
        FloatArray: (n, 3) wind velocities.
    """
    wind = np.zeros_like(position)
    wind[:, 2] = 1.0
    return wind


aviary = AviaryConfig(drones=[QUADX_CF2X]).instantiate()
aviary.register_wind_field_function(updraft)
aviary.step()
aviary.disconnect()
```

The Aviary examines the function one time, during registration.
The function must return a float array of shape `(n, 3)`.

A plain function has 2 disadvantages:

- The function is not in the config tree. Thus PyFlyt does not serialize it, and `AviaryConfig.hash` does not include it.
- `aviary.reset()` replaces the function with the wind of the Config. By default, the Config has no wind.

If you must repeat a result, write a wind field Config. See [Add a wind field](../how_to/custom_wind).
