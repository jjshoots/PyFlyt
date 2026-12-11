# The Aviary

`AviaryConfig` is the root of the config tree, and the `Aviary` is the live simulation that it builds.

Both classes are in `PyFlyt.core`.
The snippets of this page run in order as one script.

## `AviaryConfig`

One `AviaryConfig` describes one full simulation: the vehicles, the physics rate and the wind.

```{pyflyt-config} PyFlyt.core.AviaryConfig
```

```python
import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X
from PyFlyt.core.wind import ConstantWindConfig

config = AviaryConfig(
    drones=[
        QUADX_CF2X,
        FIXEDWING_DEFAULT.with_pose(start_pos=(5.0, 0.0, 5.0)),
    ],
    wind=ConstantWindConfig(velocity=(1.0, 0.0, 0.0)),
)

# the generator is the source of each random number in the simulation
aviary = config.instantiate(np_random=np.random.default_rng(0))
```

`world_scale` scales the floor only. It changes no vehicle, no obstacle and no other length.
With `world_scale=1.0`, the floor is 200 m by 200 m, with its centre at the origin and its top at `z = 0`.
A larger value gives a larger floor, for a task that flies far from the origin.

`instantiate` takes the one random generator of the simulation.
The Aviary gives it to the wind field, to each vehicle and to each component.
Thus a generator with a seed makes a run repeatable.
If you give no generator, the Aviary makes one without a seed.

## The `Aviary`

The Aviary owns the PyBullet client and the live vehicles.

| Member | Meaning |
| --- | --- |
| `config` | The `AviaryConfig` that built the Aviary |
| `drones` | The live vehicles, in the order of `config.drones` |
| `client` | The PyBullet client that the Aviary owns |
| `set_mode(modes)` | Sets one flight mode for all vehicles, or a list with one flight mode for each vehicle |
| `set_setpoint(i, setpoint)`, `set_all_setpoints(setpoints)` | Sets the setpoint of one vehicle, or of all vehicles |
| `set_armed(settings)` | Arms or disarms vehicles. The Aviary does not update a disarmed vehicle. |
| `step()` | Moves the simulation forward |
| `state(i)`, `aux_state(i)`, `all_states`, `all_aux_states` | The state and the auxiliary state of the vehicles |
| `contact_array` | The bodies that touched in the last `step()` |
| `elapsed_time`, `physics_steps`, `aviary_steps` | The simulation clock |
| `reset()` | Builds the world again and spawns the vehicles from the Config |
| `disconnect()` | Closes the PyBullet client |

```python
aviary.set_mode([7, 0])
aviary.set_setpoint(0, np.array([1.0, 0.0, 0.0, 1.5]))
for _ in range(60):
    aviary.step()

print(aviary.elapsed_time)  # 0.5
print(aviary.state(0).shape, aviary.aux_state(1).shape)  # (4, 3) (6,)
```

The Aviary is not a PyBullet client. It owns one as `aviary.client`.
[Use raw PyBullet calls](../how_to/raw_pybullet) shows how to use the client and how to read collisions.

## Rates

A simulation has 2 rates. An environment adds a third rate.

```{pyflyt-diagram} simulation_loop
:alt: A timeline of one agent step at 30 Hz. It contains 4 control steps at 120 Hz, and each control step contains 2 physics steps at 240 Hz. Below, the five stages of one physics step: update_control, update_physics, stepSimulation, update_state and update_last.

The three rates with their default values, and the stages of one physics step. One call of `aviary.step()` is one control step of the slowest vehicle. An environment calls `aviary.step()` `control_hz / agent_hz` times for each agent step.
```

- `physics_hz` is on the `AviaryConfig`. It is the rate of the physics steps of PyBullet.
- `control_hz` is on each `DroneConfig`. It is the rate of the control steps of that vehicle. It must divide `physics_hz`.
- `agent_hz` is on an environment Config. It is the rate of the agent steps. It must divide `control_hz`.

One `aviary.step()` moves the simulation forward by one control period of the slowest vehicle.
Vehicles can have different control rates.
In that case, each rate must be a multiple of each slower rate.

```python
print(aviary.physics_hz, aviary.updates_per_step)  # 240 2
aviary.disconnect()
```

## One physics step

In each physics step, the Aviary does these 5 stages in this order:

1. It calls `update_control` on each armed vehicle. The flight controller runs if a control step is due.
2. It calls `update_physics` on each armed vehicle. Each component applies its forces.
3. It tells PyBullet to integrate one physics step.
4. It calls `update_state` on each armed vehicle. The vehicle reads its state from the simulation.
5. It calls `update_last` on each armed vehicle. The camera takes an image if one is due.

Then the Aviary records the contacts in `contact_array`.

## Obstacles

The `obstacles` field of `AviaryConfig` holds static obstacles.
Each obstacle is an {py:class}`~PyFlyt.core.simulation.ObstacleSpec`: a box, a cylinder or a sphere.
An obstacle is a fixed body. It does not move, and a vehicle can hit it.

The Aviary spawns the obstacles after the vehicles.
Thus the vehicles keep the body ids 1 to N.
`aviary.obstacle_ids` holds the body ids of the obstacles, in the order of `config.obstacles`.

```python
from PyFlyt.core import ObstacleSpec

pillar = ObstacleSpec(
    shape="cylinder", position=(2.0, 0.0, 1.5), half_extents=(0.15, 0.15, 1.5)
)
aviary = AviaryConfig(drones=[QUADX_CF2X], obstacles=(pillar,)).instantiate(
    np_random=np.random.default_rng(0)
)
print(aviary.obstacle_ids)  # [2]
aviary.disconnect()
```

An obstacle is part of the config tree, thus `config.hash` includes it.
A Gymnasium environment sets the obstacles of each episode with its `scene_obstacles` hook.

## What the config tree does not contain

You can add bodies to a live Aviary through `aviary.client`.
These bodies are not in the config tree.
Thus `config.hash` does not include them, and `aviary.reset()` removes them.

## Related pages

- [Vehicles](vehicles) explains the objects in `aviary.drones`.
- [Wind](wind) explains the `wind` field.
- [Environment Configs](env_configs) explains `agent_hz`.
