# Serialization

A Config is a pydantic model, thus you can dump it to plain Python data and to JSON.

A field that accepts a variant family dumps the `variant` of its value.
Thus a full config tree loads again into the correct classes.

## A round trip

```python
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X
from PyFlyt.core.wind import ConstantWindConfig

config = AviaryConfig(
    drones=[QUADX_CF2X, FIXEDWING_DEFAULT.with_pose(start_pos=(5.0, 0.0, 5.0))],
    wind=ConstantWindConfig(velocity=(1.0, 0.0, 0.0)),
)

text = config.model_dump_json(indent=2)
loaded = AviaryConfig.model_validate_json(text)

print(loaded == config)  # True
print(loaded.hash == config.hash)  # True
print([type(drone).__name__ for drone in loaded.drones])
```

`model_dump()` gives the same config tree as dicts, lists and tuples.

## Which method loads the data

| You have | Call |
| --- | --- |
| Data of a concrete class, for example `AviaryConfig` or `QuadXHoverEnvConfig` | `Class.model_validate(data)` or `Class.model_validate_json(text)` |
| Data of an unknown member of a variant family, for example a vehicle | `Root.resolve(data)`, for example `DroneConfig.resolve(data)` |

```python
from PyFlyt.core.vehicles import DroneConfig

vehicle = DroneConfig.resolve(loaded.drones[1].model_dump())
print(type(vehicle).__name__)  # FixedwingConfig
```

[Variant families](variant_families) explains why `model_validate` on a root does not work.

## Environment Configs

An environment Config serializes in the same way.
The dump includes the vehicle and the Randomizer.

```python
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

env_config = QuadXHoverEnvConfig(sparse_reward=True)
loaded_env_config = QuadXHoverEnvConfig.model_validate_json(env_config.model_dump_json())
print(loaded_env_config == env_config)  # True
```

## Infinite values

The JSON standard has no value for infinity.
PyFlyt writes an infinite field as `Infinity`, and reads it again without loss.
`QuadXGatesEnvConfig` has such a default in its `flight_dome_size` field.

The Python `json` module also reads `Infinity`.
A strict JSON parser in a different language can refuse it.
If you need strict JSON, set the field to a finite value before you dump.

## Your own classes

A Config class that you define serializes in the same way as the classes of PyFlyt.
To load it by its variant, Python must first import its module.
The import registers the class in its variant family.

## Pickle and multiprocessing

You can pickle each Config with the `pickle` module, with each protocol from 2.
This includes a Config that holds a `Randomizer[...]`.
The `pickle` module stores the Config class and the fields that you set.
When `pickle` loads the data, the Config class validates the fields again.
Thus an unknown field or a value that is not valid causes an error.
The loaded Config is frozen, and it has the same hash and the same classes.

`copy.copy`, `copy.deepcopy` and `cloudpickle` also keep the Config.
Thus you can send a Config to a different process.
For example, `gymnasium.vector.AsyncVectorEnv` with the `spawn` start method can make an environment from your Config:

```python
import functools
import pickle

import gymnasium

from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

hover = QuadXHoverEnvConfig(sparse_reward=True)
print(pickle.loads(pickle.dumps(hover)).hash == hover.hash)  # True
make = functools.partial(gymnasium.make, "PyFlyt/QuadX-Hover-v5", config=hover)
```

Give `make` to `AsyncVectorEnv` one time for each environment.
If the id is not in the registry of the new process, write the id as `"PyFlyt.gymnasium_envs:PyFlyt/QuadX-Hover-v5"`.
Then `gymnasium.make` imports `PyFlyt.gymnasium_envs` first.

## What PyFlyt does not serialize

- Runtime state: the physics client, numpy arrays and the random generator. Give the seed or the generator to `instantiate`.
- Changes to a live object: a function from `register_wind_field_function`, or bodies that you add through `aviary.client`.
- The render mode of an environment.

## The hash

PyFlyt calculates `config.hash` from `model_dump()`.
It sorts the keys, serializes the data to JSON and applies SHA-256.
The hash is the same in each process and on each platform.
The hash changes when a field in the config tree changes.

The hash identifies the Config, not the trajectory.
Two machines with the same Config and the same seed can give trajectories that are not equal bit for bit.
The golden tests of the repository (`tests/golden/`) measure this difference.
They run 33 seeded rollouts of 1 to 120 control steps, that is 1 s or less, and compare them with saved trajectories.
The tolerance of the comparison is `rtol=atol=1e-11`.
The largest measured difference was `9.99e-14` with GCC 14 on Linux and `2.3e-13` on macOS arm64.
The tests do not measure longer flights.

```python
print(config.hash)
print(config.replace({"physics_hz": 480}).hash == config.hash)  # False
```

## Related pages

- [Save and load a Config](../how_to/save_load_config) gives the procedure for files.
