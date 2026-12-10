# PyFlyt/QuadX-Hover-v5

The agent holds a quadrotor at the point `(0, 0, 1)` for as long as possible.

```{pyflyt-clip} quadx_hover
:alt: A quadrotor that stays near a point 1 m above the floor.

A scripted policy in `PyFlyt/QuadX-Hover-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gym_envs.QuadXHoverEnv` |
| Config class | `PyFlyt.gym_envs.QuadXHoverEnvConfig` |
| Default vehicle | `QUADX_CF2X` |

## Quick start

```python
import gymnasium

from PyFlyt.gym_envs import QuadXHoverEnvConfig

config = QuadXHoverEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Hover-v5", config=config)
observation, info = env.reset(seed=0)

termination, truncation = False, False
while not (termination or truncation):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
env.close()
```

The `config` argument is optional.
If you do not give it, the environment uses the default Config.
Give `render_mode="rgb_array"` to get frames from `env.render()`.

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
| Previous action | 4 | The action of the previous agent step |
| Auxiliary state | 4 | The throttle of each rotor |

## Action space

```{pyflyt-space} PyFlyt.gym_envs.QuadXHoverEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `0` (default) | `vp, vq, vr, T`: angular velocities in rad/s, then thrust | `-pi, -pi, -pi, 0` | `pi, pi, pi, 0.8` |
| `-1` | The pwm of each of the 4 rotors | `0, 0, 0, 0` | `0.8, 0.8, 0.8, 0.8` |
| `1` | `p, q, r, vz`: angles in rad, then the vertical velocity in m/s | `-pi, -pi, -pi, -inf` | `pi, pi, pi, inf` |
| `2` | `vp, vq, vr, z`: angular velocities in rad/s, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, inf` |
| `3` | `p, q, r, z`: angles in rad, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, inf` |
| `4` | `u, v, vr, z`: local velocities in m/s, the yaw rate in rad/s, the height in m | `-inf, -inf, -pi, 0` | `inf, inf, pi, inf` |
| `5` | `u, v, vr, vz`: local velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-inf, -inf, -pi, -inf` | `inf, inf, pi, inf` |
| `6` | `vx, vy, vr, vz`: ground velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-inf, -inf, -pi, -inf` | `inf, inf, pi, inf` |
| `7` | `x, y, r, z`: the position in m, the yaw angle in rad, the height in m | `-inf, -inf, -pi, 0` | `inf, inf, pi, inf` |

Each flight mode has its own bounds.
A value that has no physical limit has an infinite bound.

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
| A body touches the floor. | Termination. The reward of the control step becomes `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination. The reward of the control step becomes `-100`. | `out_of_bounds` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation. | none |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.QuadXHoverEnv
```

This environment does not set `env_complete`.

## Notes

- The environment replaces the reward with `-100` first. Then it adds the dense terms of that control step.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- `env.unwrapped.aviary` is the Aviary of the current episode.
