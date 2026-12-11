# Domain randomization

Domain randomization samples a new Config from a base Config and a set of rules.

A Config is the only construction input of its Instance.
Thus a random Config gives a random Instance.
No parameter exists in a second location.

A `Randomizer` holds a **base** Config and **rules**.
A rule is a pair of a field path and a distribution.
`sample(np_random)` returns a new Config that PyFlyt validated.
The new Config has the same class as the base.

```python
import numpy as np

from PyFlyt.base import Randomizer, ScaledConfig, UniformConfig
from PyFlyt.core.vehicles import QUADX_CF2X

randomizer = Randomizer(
    base=QUADX_CF2X,
    rules={
        "rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1),
        "rotational_drag_coef": UniformConfig(low=0.0, high=2e-4),
    },
)

sampled = randomizer.sample(np.random.default_rng(0))
print(type(sampled).__name__)  # MultirotorConfig
print([rotor.thrust_coef for rotor in sampled.rotors.rotors])  # 4 different values
print(QUADX_CF2X.rotors.rotors[0].thrust_coef)  # the base does not change
```

The same seed gives the same Config.
The snippets of this page run in order as one script.

## Field paths

A field path is a list of field names with a dot between them.
The names follow the structure of `model_dump()`.

| Segment | Target |
| --- | --- |
| A name | The field with that name |
| `*` | Each element of a list or of a tuple. Each element gets its own sample. |
| An integer | One element. A negative index counts from the end. |

Read `"rotors.rotors.*.thrust_coef"` from left to right:

1. The `rotors` field of the vehicle, which is a `RotorsConfig`.
2. The `rotors` list of that Config.
3. Each element of the list.
4. The `thrust_coef` field of each element.

`"rotors.rotors.0.max_rpm"` selects the first rotor only.

A field path must end at a number, because each distribution returns a `float`.
`ScaledConfig` and `ShiftedConfig` raise `TypeError` if the base value is not a number.
A `Vec3` is such a value.

A field path that matches no field is usually an error in the path.
Thus the `Randomizer` raises an error at construction.

```python
import pydantic

try:
    Randomizer(base=QUADX_CF2X, rules={"rotors.*.max_rpm": ScaledConfig(low=0.9, high=1.1)})
except pydantic.ValidationError as error:
    print(error.errors()[0]["msg"])
```

## Distributions

The distributions are the `DistributionConfig` variant family, in `PyFlyt.base`.

| Config | Sample |
| --- | --- |
| `UniformConfig(low, high)` | `U(low, high)`. It ignores the base value. |
| `NormalConfig(mean, std)` | `N(mean, std)`. It ignores the base value. |
| `ScaledConfig(low, high)` | `base * U(low, high)` |
| `ShiftedConfig(low, high)` | `base + U(low, high)` |
| `ChoiceConfig(choices)` | One of `choices`, each with the same probability. It ignores the base value. |

PyFlyt validates the new Config.
Thus a sample that is outside the range of a field raises an error.
Select limits that stay in the range of the field.

## The base can be each Config

The base can be a vehicle Config, a component Config or a full `AviaryConfig`.

```python
from PyFlyt.core import AviaryConfig

fleet_randomizer = Randomizer(
    base=AviaryConfig(
        drones=[QUADX_CF2X, QUADX_CF2X.with_pose(start_pos=(1.0, 0.0, 1.0))]
    ),
    rules={"drones.*.rotors.rotors.*.max_rpm": ScaledConfig(low=0.95, high=1.05)},
)
aviary = fleet_randomizer.sample(np.random.default_rng(0)).instantiate()
aviary.step()
aviary.disconnect()
```

## In an environment

An entry of the `vehicle_pool` field of an environment Config can be a Randomizer.
The environment then samples a new vehicle from it on each `reset`.
The environment uses its own random generator for the sample.

```python
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

env = QuadXHoverEnvConfig(vehicle_pool=(randomizer,)).instantiate()

env.reset(seed=0)
first = env.aviary.config.drones[0]
env.reset()
second = env.aviary.config.drones[0]
print(first.rotors.rotors[0].thrust_coef != second.rotors.rotors[0].thrust_coef)  # True
env.close()
```

In a PettingZoo environment, each agent gets its own sample.

The environment Config compares `agent_hz` with the `control_hz` of the base of the Randomizer.
Thus do not put a rule on `control_hz`.

## A Randomizer is data

A `Randomizer` is a frozen model.
You can serialize it, and its `hash` includes the base and the rules.
Thus the randomization is a part of the identity of an experiment.

```python
from PyFlyt.core.vehicles import MultirotorConfig

text = randomizer.model_dump_json()
loaded = Randomizer[MultirotorConfig].model_validate_json(text)
print(loaded == randomizer, loaded.hash == randomizer.hash)  # True True
```

## Related pages

- [Randomize a Config](../how_to/randomize) gives recipes for common tasks.
