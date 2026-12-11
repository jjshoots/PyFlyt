# PyFlyt/Rocket-Landing-v5

The agent lands a rocket with thrust vector control on a pad at the origin.

```{pyflyt-clip} rocket_landing
:alt: A yellow rocket with black fins that descends high above the floor.

A scripted policy in `PyFlyt/Rocket-Landing-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gymnasium_envs.RocketLandingEnv` |
| Config class | [`PyFlyt.gymnasium_envs.RocketLandingEnvConfig`](#rocketlandingenvconfig) |
| Default vehicle | `ROCKET_DEFAULT` |

## Quick start

```python
import gymnasium

from PyFlyt.gymnasium_envs import RocketLandingEnvConfig

config = RocketLandingEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/Rocket-Landing-v5", config=config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Config

Each field of `RocketLandingEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.RocketLandingEnvConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.RocketLandingEnv
:kind: observation
```

With `angle_representation="euler"`, the orientation has 3 Euler angles in place of the 4 values of the quaternion: 1 value less.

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

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.RocketLandingEnv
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

```{pyflyt-info} PyFlyt.gymnasium_envs.RocketLandingEnv
```

## Notes

- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- The rocket starts each episode with the fuel ratio `starting_fuel_ratio`. This field replaces the value of the vehicle.
- The Config rejects a `start_pos` that is above `ceiling`.
- The pad is a fixed body at the origin.

### Reset options

`reset(options=...)` accepts the keys of `RocketResetOptions`.
An unknown key raises an error.

| Key | Type | Effect if `True` |
| --- | --- | --- |
| `randomize_drop` | `bool` | The rocket starts at a random position near `ceiling`, with a random tilt. |
| `accelerate_drop` | `bool` | The rocket starts with a velocity of 100 m/s down. |

If you give no options, the environment sets the 2 keys to `True`.
If you give a dict, each key that is not in the dict is `False`.
Then the rocket starts at `start_pos` with no velocity.

```python
env = gymnasium.make("PyFlyt/Rocket-Landing-v5")

observation, info = env.reset(seed=0)  # random position, 100 m/s down
observation, info = env.reset(seed=0, options={})  # at `start_pos`, no velocity
observation, info = env.reset(seed=0, options={"accelerate_drop": True})
env.close()
```

With `randomize_drop`, the environment samples the start as follows:

- x and y: between `-0.1 * max_displacement` and `0.1 * max_displacement`
- z: between `0.8 * ceiling` and `0.9 * ceiling`
- each Euler angle: between -0.3 rad and 0.3 rad
