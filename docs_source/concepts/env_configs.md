# Environment Configs and info models

An environment follows the same pattern as the simulation: an environment Config describes a task, and `instantiate` builds the environment.

The data that goes through the environment API also has types.
This data is the info and the options of `reset`.
The [glossary](../reference/glossary.md) explains the words episode, agent step, termination and truncation.
The snippets of this page run in order as one script.

## One Config for each environment

Each environment has a Config class with its name.
For example, a `QuadXHoverEnvConfig` builds a `QuadXHoverEnv`.
The environment takes the Config and a render mode, and no other argument.

```python
import gymnasium

from PyFlyt.env_base import WaypointHandlerConfig
from PyFlyt.gymnasium_envs import QuadXWaypointsEnvConfig

config = QuadXWaypointsEnvConfig(
    sparse_reward=True,
    flight_mode=6,
    waypoints=WaypointHandlerConfig(num_targets=2, goal_reach_distance=0.5),
)

# 3 procedures that build the same environment
env_a = gymnasium.make("PyFlyt/QuadX-Waypoints-v5", config=config)
env_b = config.instantiate(render_mode=None)

from PyFlyt.gymnasium_envs import QuadXWaypointsEnv

env_c = QuadXWaypointsEnv(config, render_mode=None)

for env in (env_a, env_b, env_c):
    env.close()
```

If you give no `config`, the environment uses the default Config of its class.

The render mode is not a field.
A Config describes the task.
The render mode belongs to one run of the program, not to the task.
This is the same division as Config and context in the simulation.

## The class tree of the environment Configs

```{pyflyt-diagram} environment_layers
:alt: Two columns of three layers each. The Gymnasium column has the environment of the task, the family base and PyFlytBaseEnv. The PettingZoo column has the environment of the task, the family base and MAPyFlytBaseEnv. Each layer has a Config class. The two columns share BaseEnvConfig, and each reset builds a new Aviary below it.

The layers of the environments. The Gymnasium bases and the PettingZoo bases have the same three layers, and each layer has its own Config class. The two APIs share `BaseEnvConfig` and the Aviary. `BaseEnvConfig` is in `PyFlyt.env_base`.
```

| Class | Derives from | API | Fields that the class adds |
| --- | --- | --- | --- |
| `BaseEnvConfig` | - | Both | The fields that each environment has |
| `EnvConfig` | `BaseEnvConfig` | Gymnasium, one vehicle | `start_pos`, `start_orn`, `render_resolution` |
| `QuadXEnvConfig` | `EnvConfig` | Gymnasium | `flight_mode`, `flight_dome_size` |
| `FixedwingEnvConfig` | `EnvConfig` | Gymnasium | `flight_mode`, `flight_dome_size` |
| `RocketEnvConfig` | `EnvConfig` | Gymnasium | `ceiling`, `max_displacement` |
| `QuadplaneEnvConfig` | `EnvConfig` | Gymnasium | `flight_dome_size` |
| `AirshipEnvConfig` | `EnvConfig` | Gymnasium | `flight_mode` |
| `MAEnvConfig` | `BaseEnvConfig` | PettingZoo, many vehicles | `flight_dome_size` |
| `MAQuadXFleetEnvConfig` | `MAEnvConfig` | PettingZoo | `flight_mode`, `max_setpoint_velocity` |
| `MAQuadXEnvConfig` | `MAQuadXFleetEnvConfig` | PettingZoo, fixed spawn poses | `start_pos`, `start_orn` |
| `MAFixedwingEnvConfig` | `MAEnvConfig` | PettingZoo | `assisted_flight` |

Each task Config derives from one of these classes.
For example, `QuadXHoverEnvConfig` derives from `QuadXEnvConfig`.

Each environment Config has the fields of `BaseEnvConfig`.

```{pyflyt-config} PyFlyt.env_base.env_config.BaseEnvConfig
```

A Gymnasium environment Config also has the fields of {py:class}`~PyFlyt.env_base.env_config.EnvConfig`.

A task Config changes a default where the task needs a different value.
For example, the hover task sets `agent_hz` to 40.
A task Config also adds its own fields.
Each [environment page](../environments) lists the full set of fields.

## The vehicle is a field

The vehicles are the `vehicle_pool` field: a tuple with one or more entries.
Each entry is a vehicle Config, or a Randomizer of a vehicle Config.
Thus a task runs with each vehicle of the correct class.

On each reset:

- The environment uses one entry. If the pool has more than one entry, the environment selects one entry at random.
- If the entry is a Randomizer, the environment samples a new vehicle from it.
- The spawn pose comes from the `start_pos` and `start_orn` fields of the environment Config.

The Config rejects a pool when:

- A vehicle has a pose that is not the default pose.
- A vehicle does not have the `flight_mode` of the Config.
- The entries give different spaces. A QuadX pool can mix rotor counts: the auxiliary state has zeros for the missing rotors.

```python
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

heavy = QUADX_CF2X.replace({"rotational_drag_coef": 5e-4})
env = QuadXHoverEnvConfig(vehicle_pool=(heavy,)).instantiate()
env.reset(seed=0)
env.close()
```

The QuadX environments accept each multirotor that takes a command of 4 values.

## Wind

Each environment Config has 2 wind fields.
Set one of them, or neither of them.
If you set the two fields, the Config raises `ValidationError`.

| Field | Wind of each episode |
| --- | --- |
| `wind` | The same wind field for each episode. `None` gives still air. |
| `wind_randomizer` | A new wind field for each episode. The environment samples the Randomizer with its random generator on each `reset`. |

All the vehicles of one episode fly in the same wind field.

```python
from PyFlyt.base import Randomizer, UniformConfig
from PyFlyt.core.wind import ConstantWindConfig, GustWindConfig

steady = QuadXHoverEnvConfig(wind=ConstantWindConfig(velocity=(1.0, 0.0, 0.0)))

gusts = Randomizer(
    base=GustWindConfig(intensity=(0.5, 0.5, 0.1), mean_velocity=(1.0, 0.0, 0.0)),
    rules={"mean_velocity.0": UniformConfig(low=-1.0, high=1.0)},
)
env = QuadXHoverEnvConfig(wind_randomizer=gusts).instantiate()
env.reset(seed=0)
print(type(env.aviary.config.wind).__name__)  # GustWindConfig
env.close()
```

A task Config can set a default for one of the 2 fields.
For example, `FixedwingThermalSoaringEnvConfig` sets a `wind_randomizer`.
A Gymnasium id can also give a default Config: `PyFlyt/Rocket-Landing-Wind-v0` is the rocket landing environment with a `wind_randomizer`.
The [wind page](wind) explains the wind fields.

## The live simulation: `env.aviary`

On each `reset`, an environment builds a new `AviaryConfig` and a new Aviary.
`env.aviary` is the Aviary of the current episode.
Before the first `reset`, `env.aviary` raises `RuntimeError`.

```python
env = QuadXHoverEnvConfig().instantiate()
env.reset(seed=0)

print(env.aviary.state(0)[3])  # the position of the vehicle
print(env.aviary.config.hash[:16])  # the hash of the simulation of this episode
env.close()
```

## Info models

In PyFlyt, the info of an environment is a model, not a dict.
The environment sets the fields of the model when events occur.
It dumps the model to a plain dict only in the return value of `reset` and `step`.
Thus each environment has a fixed set of info keys, and each key is always present.

| Model | Environments | Keys |
| --- | --- | --- |
| `EnvInfo` | The base model | `out_of_bounds`, `env_complete` |
| `AircraftEnvInfo` | QuadX hover, pole balance, gates, and the QuadX hover with many agents | Adds `collision` |
| `WaypointEnvInfo` | The waypoint environments | Adds `num_targets_reached` to `AircraftEnvInfo` |
| `BallInCupEnvInfo` | Ball in cup | Adds `self_collision` to `AircraftEnvInfo` |
| `RocketEnvInfo` | Rocket landing | Adds `fatal_collision` to `EnvInfo` |
| `DogfightEnvInfo` | Dogfight | Adds `health`, `received_hits`, `dead`, `team_win` to `AircraftEnvInfo` |

```python
from PyFlyt.env_base import AircraftEnvInfo

env = QuadXHoverEnvConfig().instantiate()
_, info = env.reset(seed=0)
print(info)  # {'out_of_bounds': False, 'env_complete': False, 'collision': False}
print(sorted(AircraftEnvInfo.model_fields))
env.close()
```

## Reset options

The environment also converts the `options` of `reset` into a model.
A Gymnasium environment raises an error on an unknown key.
A PettingZoo environment ignores an unknown key, because the PettingZoo API test requires it.

These environments take options:
[Rocket-Landing](../environments/rocket_landing), [Rocket-Landing-Wind](../environments/rocket_landing_wind), [Multirotor-Waypoints](../environments/multirotor_waypoints) and [`MAQuadXSlungLoadEnv`](../environments/ma_quadx_slung_load).
Each of these pages lists its options.

```python
import pydantic

env = QuadXHoverEnvConfig().instantiate()
try:
    env.reset(options={"randomize_drop": True})
except pydantic.ValidationError as error:
    print(error.errors()[0]["type"])  # extra_forbidden
env.close()
```

## Hooks

Two base classes own the structure of `reset` and `step`.
`PyFlytBaseEnv` is the base class for Gymnasium.
`MAPyFlytBaseEnv` is the base class for PettingZoo.
`PyFlyt.env_base` holds the parts that the two APIs share: the root Configs, the info models, the reset options, the action bounds and the task handlers.
`PyFlyt.env_base` imports neither Gymnasium nor PettingZoo.

A subclass changes the behavior through hook methods:

- A base class for one vehicle class adds its action space and its termination rules.
- An environment for one task adds its observation and its reward.

[Write a custom environment](../how_to/custom_environment) lists the hooks and uses them.
