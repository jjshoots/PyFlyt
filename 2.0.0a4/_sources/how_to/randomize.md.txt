# Randomize a Config

This guide shows how to sample new Configs from a base Config for domain randomization.
A `Randomizer` holds a base Config and rules. Each rule is a field path and a distribution.
[Domain randomization](../concepts/domain_randomization) explains the design.
The snippets of this page run in order as one script.

## Find the path of a field

1. Call `model_dump()` on the base Config.
2. Print the keys of the result.
3. Write the path to the number: the field names in order, with a dot between them.

```python
import numpy as np

from PyFlyt.base import (
    ChoiceConfig,
    NormalConfig,
    Randomizer,
    ScaledConfig,
    ShiftedConfig,
    UniformConfig,
)
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X
from PyFlyt.core.wind import ConstantWindConfig

dump = QUADX_CF2X.model_dump()
print(sorted(dump))  # the top-level fields
print(sorted(dump["rotors"]["rotors"][0]))  # the fields of one rotor
```

## Randomize each rotor independently

Use `*` in the path. Each element of the list gets its own sample.

```python
rotor_spread = Randomizer(
    base=QUADX_CF2X,
    rules={
        "rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1),
        "rotors.rotors.*.max_rpm": ScaledConfig(low=0.95, high=1.05),
        "rotors.rotors.*.tau": UniformConfig(low=0.005, high=0.03),
    },
)
sampled = rotor_spread.sample(np.random.default_rng(0))
print([round(rotor.max_rpm) for rotor in sampled.rotors.rotors])
```

## Choose the field of the rotor strength

A rotor turns at `throttle * max_rpm`. Its thrust is `thrust_coef * rpm ** 2`, and its yaw torque is `torque_coef * rpm ** 2`.

| Field | Effect of a scale `k` |
| --- | --- |
| `thrust_coef` | The thrust at each throttle changes by `k`. The yaw torque does not change. |
| `max_rpm` | The thrust and the yaw torque at each throttle change by `k ** 2`. |
| `torque_coef` | The yaw torque changes by `k`. The thrust does not change. |

{py:class}`~PyFlyt.core.components.motors.RotorSpec` gives the meaning of each field.

To change only the strength of a rotor, use `thrust_coef`.

## Make one rotor weak

Use an integer in the path. The integer selects one element.

```python
weak_rotor = Randomizer(
    base=QUADX_CF2X,
    rules={"rotors.rotors.0.thrust_coef": ScaledConfig(low=0.5, high=0.8)},
)
sampled = weak_rotor.sample(np.random.default_rng(0))
print([rotor.thrust_coef for rotor in sampled.rotors.rotors])
```

The rotor stays weak for the full episode. This is not a failure during flight.

## Randomize the gains of the flight controller

The gains are tuples in the Config.
Use an index for one gain, or use `*` for all gains of a tuple.

```python
detuned = Randomizer(
    base=QUADX_CF2X,
    rules={
        "controller.ang_vel.kp.0": ScaledConfig(low=0.8, high=1.2),
        "controller.ang_vel.kp.1": ScaledConfig(low=0.8, high=1.2),
        "controller.z_vel.kp.0": NormalConfig(mean=2.0, std=0.1),
    },
)
print(detuned.sample(np.random.default_rng(0)).controller)
```

## Randomize the spawn pose and the wind

Use a full `AviaryConfig` as the base.

```python
windy = Randomizer(
    base=AviaryConfig(
        drones=[FIXEDWING_DEFAULT.with_pose(start_pos=(0.0, 0.0, 10.0))],
        wind=ConstantWindConfig(velocity=(0.0, 0.0, 0.0)),
    ),
    rules={
        "wind.velocity.0": UniformConfig(low=-3.0, high=3.0),
        "wind.velocity.1": UniformConfig(low=-3.0, high=3.0),
        "drones.0.start_pos.2": ShiftedConfig(low=-2.0, high=2.0),
        "physics_hz": ChoiceConfig(choices=[240, 480]),
    },
)

np_random = np.random.default_rng(0)
config = windy.sample(np_random)
print(config.wind, config.drones[0].start_pos, config.physics_hz)

aviary = config.instantiate(np_random=np_random)
aviary.step()
aviary.disconnect()
```

## Randomize the vehicle of an environment

1. Make a Randomizer with a vehicle Config as its base.
2. Put the Randomizer in the `vehicle_pool` field of the environment Config, as a tuple of one entry.

The environment samples a new vehicle on each `reset`.
It uses its own seeded random generator, thus the same seed gives the same vehicle.

```python
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

env = QuadXHoverEnvConfig(vehicle_pool=(rotor_spread,)).instantiate()

env.reset(seed=1)
first = env.aviary.config.drones[0].rotors.rotors[0].max_rpm
env.reset(seed=1)
again = env.aviary.config.drones[0].rotors.rotors[0].max_rpm
print(first == again)  # True: the same seed gives the same vehicle
env.close()
```

The base of the Randomizer must have the vehicle type of the environment:

| Environments | Type of the base |
| --- | --- |
| QuadX and Multirotor | `MultirotorConfig`: each multirotor preset, for example `QUADX_CF2X` or `HEX_X` |
| Fixed-wing | `FixedwingConfig` |
| Rocket | `RocketConfig` |

## Record the sample

A sampled Config is a normal Config.
Print its hash, or save its dump. Then you know which vehicle flew in an episode.

```python
sampled = rotor_spread.sample(np.random.default_rng(0))
print(sampled.hash[:16], rotor_spread.hash[:16])
```

## Limits

- A rule sets a number. It cannot add a rotor, remove a rotor or replace a Config.
- The URDF holds the mass, the inertia and the geometry. A rule cannot change them.
- The Randomizer validates each sampled Config. A sample out of the range of a field raises an error.
- Keep the bounds of each distribution in the range of the field.
- `ScaledConfig` and `ShiftedConfig` need a base value that is a number.
- On a tuple, for example `thrust_unit`, they raise `TypeError`. Use an index to select one element.
- Do not randomize the `control_hz` of a vehicle in an environment. The environment examines its rates on the base only.
