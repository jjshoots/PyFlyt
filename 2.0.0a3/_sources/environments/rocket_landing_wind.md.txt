# PyFlyt/Rocket-Landing-Wind-v0

```{pyflyt-unverified}
```

The agent lands a rocket on a pad at the origin. A new wind field blows in each episode.

```{pyflyt-clip} rocket_landing_wind
:alt: A yellow rocket with black fins that descends in wind toward a pad.

A scripted policy in `PyFlyt/Rocket-Landing-Wind-v0`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/Rocket-Landing-Wind-v0` |
| Environment class | `PyFlyt.gym_envs.RocketLandingEnv` |
| Config class | `PyFlyt.gym_envs.RocketLandingEnvConfig` |
| Default vehicle | `ROCKET_DEFAULT` |
| Status | Unverified |

## Quick start

```python
import gymnasium

import PyFlyt.gym_envs

env = gymnasium.make("PyFlyt/Rocket-Landing-Wind-v0")
observation, info = env.reset(seed=0)

termination, truncation = False, False
while not (termination or truncation):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
env.close()
```

This id makes the environment of [PyFlyt/Rocket-Landing-v5](rocket_landing).
The id has a default Config that sets `wind_randomizer`.
`PyFlyt.gym_envs` registers the id. No other environment class or Config class is necessary.
Give `render_mode="rgb_array"` to get frames from `env.render()`.

## Config

```{pyflyt-config} PyFlyt.gym_envs.RocketLandingEnvConfig
```

The table gives the defaults of the class.
The default Config of this id is different only in `wind_randomizer`.
If you give no `config` or `config=None` to `gymnasium.make`, the environment uses the default Config of the id.
`env.unwrapped.config` is the Config of an environment.

If you give a Config to `gymnasium.make`, your Config replaces the default Config of the id.
To keep the wind, call `replace` on the default Config of the id:

```python
from PyFlyt.gym_envs import RocketLandingEnvConfig

probe = gymnasium.make("PyFlyt/Rocket-Landing-Wind-v0")
default = probe.unwrapped.config
probe.close()
assert isinstance(default, RocketLandingEnvConfig)
sparse = default.replace({"sparse_reward": True})
env = gymnasium.make("PyFlyt/Rocket-Landing-Wind-v0", config=sparse)
env.close()
```

## Wind

The default `wind_randomizer` gives a power-law shear wind field.
The reference height is 10 m, and the exponent is 1/7.
At 10 m, the x velocity and the y velocity are each uniform between -3 m/s and 3 m/s.
The vertical velocity is 0.
Thus the speed at 10 m is 4.24 m/s maximum.
At 450 m, the speed is 1.72 times the speed at 10 m: 7.3 m/s maximum.

The environment samples the wind field at each `reset`, from the generator of the environment.
The same seed gives the same wind field.
`env.unwrapped.aviary.config.wind` is the wind field of the current episode.

```python
env = default.instantiate()
env.reset(seed=0)
print(env.aviary.config.wind)
env.close()
```

To fly in gusts, give a Randomizer with a `GustWindConfig` base:

```python
from PyFlyt.base import Randomizer, UniformConfig
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.wind import GustWindConfig

gusts = Randomizer[AnyWindFieldConfig](
    base=GustWindConfig(intensity=(1.0, 1.0, 0.5)),
    rules={"mean_velocity.0": UniformConfig(low=-3.0, high=3.0)},
)
config = default.replace({"wind_randomizer": gusts})
```

To fly in still air, set `wind_randomizer=None`.
That Config is the same as the default Config of `PyFlyt/Rocket-Landing-v5`.

```python
config = default.replace({"wind_randomizer": None})
print(config == RocketLandingEnvConfig())  # True
```

To fly in one wind field for each episode, set `wind` and `wind_randomizer=None`.
The Config rejects a `wind` together with a `wind_randomizer`.

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.RocketLandingEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.RocketLandingEnv
:kind: observation
:config: {"angle_representation": "euler"}
```

The observation is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | 7 | The action of the previous agent step |
| Auxiliary state | 9 | Actuation of the 4 finlets, booster ignition, fuel ratio, booster throttle, 2 gimbal angles |
| Pad contact | 1 | `1.0` if the rocket touches the pad, `0.0` if not |

Only the last value has bounds: `0` to `1`.
The observation does not contain the wind.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.RocketLandingEnv
:kind: action
```

The action is the setpoint of flight mode `0` of the rocket.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| Index | Meaning | Low | High |
| --- | --- | --- | --- |
| 0 | Finlet deflection for a force along x | `-1` | `1` |
| 1 | Finlet deflection for a force along y | `-1` | `1` |
| 2 | Finlet deflection for a rotation about the long axis | `-1` | `1` |
| 3 | Booster ignition | `0` | `1` |
| 4 | Booster throttle | `0` | `1` |
| 5 | Booster gimbal, axis 1 | `-1` | `1` |
| 6 | Booster gimbal, axis 2 | `-1` | `1` |

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 3 control steps.
The reward of an agent step starts at `0`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `-0.3`
- `+ 0.3 / (d + 0.1)`. The `d` is the horizontal distance to the pad, in m.
- `+ 10 *` the decrease of the horizontal distance to the pad, in m
- `+ 0.2 *` the decrease of the height, in m
- `+ 4 * s * (dv + 1) / exp(z)`. The paragraph below defines `s`, `dv` and `z`.
- `-` the absolute rotation rate about the long axis, in rad/s
- `-` the norm of the roll angle and the pitch angle, in rad

The `dv` is the change of the vertical velocity in the ground frame, in m/s.
The `z` is the height, in m.
The `s` is `1` if the rocket moves down, and `-1` if not.

In the 2 reward modes, the environment adds these terms if the rocket touches the pad:

- `+ 5 - 0.3 *` the absolute vertical velocity, in m/s
- `+ 3` if the landing is complete

The table below gives the conditions of a complete landing.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches a different body, and the pair is not the rocket and the pad. | Termination and failure. The reward of the agent step is `-100`. | `fatal_collision` |
| The height of the rocket is less than 0. | Termination and failure. The reward of the agent step is `-100`. | `fatal_collision` |
| The rocket touches the pad at more than 0.35 rad/s or more than 1 m/s. | Termination and failure. The reward of the agent step is `-100`. | `fatal_collision` |
| The rocket is more than `max_displacement` from the vertical axis of the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The rocket is above `ceiling`. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The rocket touches the pad at less than 0.02 rad/s and 0.02 m/s. Its tilt is less than 0.1 rad. | Truncation. The environment adds `3` to the reward. | `env_complete` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | none |

The velocities at the pad are the norms of the angular velocity and the linear velocity.
The environment reads them from the control step before the contact.

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.RocketLandingEnv
```

## Notes

- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- The rocket starts each episode with the fuel ratio `starting_fuel_ratio`. This field replaces the value of the vehicle.
- The Config rejects a `start_pos` that is above `ceiling`.
- The pad is a fixed body at the origin.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- The environment class, the observation space and the action space are the same as in `PyFlyt/Rocket-Landing-v5`. A policy for that environment runs in this environment with no change.
- `reset(options=...)` accepts the keys of `RocketResetOptions`. An unknown key raises an error.

| Key | Type | Effect if `True` |
| --- | --- | --- |
| `randomize_drop` | `bool` | The rocket starts at a random position near `ceiling`, with a random tilt. |
| `accelerate_drop` | `bool` | The rocket starts with a velocity of 100 m/s down. |

If you give no options, the environment sets the 2 keys to `True`.
If you give a dict, each key that is not in the dict is `False`.
Then the rocket starts at `start_pos` with no velocity.

## Verification

This environment is unverified.
A scripted controller holds the rocket upright and starts the burn at a calculated height.
From `start_pos` with no velocity, it completes the landing in 10 of 10 episodes in still air.
In the default wind, it completes 0 of 10 episodes: the rocket touches the floor 7 m to 46 m from the pad.
With a horizontal position loop, it completes 0 of 5 episodes in the default wind. The rocket touches the floor 5 m to 23 m from the pad.
To verify the environment, train PPO for 20000000 agent steps with the default Config and 3 seeds.
The check passes if 2 of the 3 seeds complete the landing in 50 % or more of 100 evaluation episodes.
Train the same on `PyFlyt/Rocket-Landing-v5` as the reference in still air.
