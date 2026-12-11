# Save and load a Config

This guide shows how to write a Config to JSON and how to load it again.
[Serialization](../concepts/serialization) explains why the round trip is exact.

## Convert a Config to JSON and back

1. Build the Config.

   ```python
   from PyFlyt.core import AviaryConfig
   from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X
   from PyFlyt.core.wind import ConstantWindConfig

   config = AviaryConfig(
       drones=[QUADX_CF2X, FIXEDWING_DEFAULT.with_pose(start_pos=(5.0, 0.0, 5.0))],
       wind=ConstantWindConfig(velocity=(1.0, 0.0, 0.0)),
   )
   ```

2. Dump the Config to JSON text with `model_dump_json`.

   ```python
   text = config.model_dump_json(indent=2)
   ```

3. Load the text with `model_validate_json` on the same class.

   ```python
   loaded = AviaryConfig.model_validate_json(text)

   print(loaded == config)  # True
   print(loaded.hash == config.hash)  # True
   print([type(vehicle).__name__ for vehicle in loaded.drones])
   ```

The last line prints `['MultirotorConfig', 'FixedwingConfig']`.
Each vehicle loads into its own class.

`model_dump()` gives the same config tree as dicts, lists and tuples.
`model_validate(data)` loads that data.

## Save a Config in a file

1. Write the JSON text to a file.

   ```python
   import pathlib
   import tempfile

   path = pathlib.Path(tempfile.mkdtemp()) / "experiment.json"
   path.write_text(config.model_dump_json(indent=2))
   ```

2. Read the file and instantiate the Config.

   ```python
   aviary = AviaryConfig.model_validate_json(path.read_text()).instantiate()
   aviary.step()
   aviary.disconnect()
   ```

## Load a member of a variant family

Use this procedure if you know the variant family of the data but not the class.
For example, the data is one vehicle of an unknown type.

1. Call `resolve` on the root class of the variant family.

   ```python
   from PyFlyt.core.vehicles import DroneConfig

   data = loaded.drones[1].model_dump()
   vehicle = DroneConfig.resolve(data)
   print(type(vehicle).__name__)  # FixedwingConfig
   ```

Do not call `model_validate` on the root class.
The root class rejects the fields of the subclass.
[Variant families](../concepts/variant_families) explains the reason.

If the Config class is your own, import its module before you load the data.
The import registers the class in its variant family.

## Save an environment Config

An environment Config uses the same methods.
The JSON text includes the vehicle and the Randomizer.

```python
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

env_config = QuadXHoverEnvConfig(sparse_reward=True)
text = env_config.model_dump_json()
print(QuadXHoverEnvConfig.model_validate_json(text) == env_config)  # True
```

```{note}
The JSON standard has no value for infinity. PyFlyt writes an infinite field as `Infinity`.
PyFlyt and the Python `json` module read `Infinity`. A strict JSON parser in a different language can refuse it.
`QuadXGatesEnvConfig` is the only environment Config of PyFlyt with an infinite default: `flight_dome_size`.
```

```python
from PyFlyt.gymnasium_envs import QuadXGatesEnvConfig

gates = QuadXGatesEnvConfig()
text = gates.model_dump_json()
print("Infinity" in text)  # True
print(QuadXGatesEnvConfig.model_validate_json(text) == gates)  # True
```

## Know what the JSON does not contain

- The runtime state: the PyBullet client, the arrays and the random generator. Give the seed when you instantiate.
- Changes to a live object: a function that you registered with `register_wind_field_function`, or a body that you added through `aviary.client`.
- The render mode of an environment.
