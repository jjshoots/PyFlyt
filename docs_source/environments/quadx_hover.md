# PyFlyt/QuadX-Hover-v5

The agent holds a quadrotor at the point `(0, 0, 1)`.
An episode ends with a truncation after `max_duration_seconds`: by default 10 s, that is 400 agent steps at 40 Hz.
A crash or an exit from the flight dome ends it earlier.

```{pyflyt-clip} quadx_hover
:alt: A quadrotor that stays near a point 1 m above the floor.

A scripted policy in `PyFlyt/QuadX-Hover-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gym_envs.QuadXHoverEnv` |
| Config class | `PyFlyt.gym_envs.QuadXHoverEnvConfig` |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |

## Quick start

```python
import gymnasium

from PyFlyt.gym_envs import QuadXHoverEnvConfig

config = QuadXHoverEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Hover-v5", config=config)
observation, info = env.reset(seed=0)
observation, reward, termination, truncation, info = env.step(env.action_space.sample())
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Config

```{pyflyt-config} PyFlyt.gym_envs.QuadXHoverEnvConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.QuadXHoverEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.QuadXHoverEnv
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
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the previous agent step |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |

The shape depends on the count of rotors. With `vehicle_pool=(HEX_X,)`, a hexarotor, the default observation has the shape `(23,)`.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.QuadXHoverEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The default flight mode is `0`, the same as in PyFlyt 1.0: the agent commands the body rates and the thrust.
A different flight mode gives a different task. For example, in flight mode `7` the action is the target position.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `0` (default) | `vp, vq, vr, T`: body rates in rad/s, then the thrust command, a fraction of the full thrust | `-pi, -pi, -pi, 0` | `pi, pi, pi, 0.8` |
| `-1` | The pwm of each rotor, a fraction of `max_rpm` | `0, 0, 0, 0` | `0.8, 0.8, 0.8, 0.8` |
| `1` | `p, q, r, vz`: angles in rad, then the vertical velocity in m/s | `-pi, -pi, -pi, -V` | `pi, pi, pi, V` |
| `2` | `vp, vq, vr, z`: angular velocities in rad/s, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, D` |
| `3` | `p, q, r, z`: angles in rad, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, D` |
| `4` | `u, v, vr, z`: local velocities in m/s, the yaw rate in rad/s, the height in m | `-V, -V, -pi, 0` | `V, V, pi, D` |
| `5` | `u, v, vr, vz`: local velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `6` | `vx, vy, vr, vz`: ground velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `7` | `x, y, r, z`: the position in m, the yaw angle `r` in rad, the height in m | `-D, -D, -pi, 0` | `D, D, pi, D` |

Each flight mode has its own bounds, and each bound is finite.
`D` is `flight_dome_size`, in m.
`V` is `max_setpoint_velocity`, in m/s.
If a flight mode has a position or a height, the Config must have a finite `flight_dome_size`.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 3 control steps.
The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+1.0`
- `-` the distance to `(0, 0, 1)`, in m
- `-` the norm of the roll angle and the pitch angle, in rad
- `-0.01 *` the square of the yaw rate

If `sparse_reward=True`, the environment adds no term.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | none |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.QuadXHoverEnv
```

This environment does not set `env_complete`.

## Notes

- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
