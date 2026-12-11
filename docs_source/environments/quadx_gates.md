# PyFlyt/QuadX-Gates-v4

The agent flies a quadrotor through a line of gates, with an image from the onboard camera.

```{pyflyt-clip} quadx_gates
:alt: A quadrotor in front of a line of square gates. The next gate is green and the other gates are yellow.

A scripted policy in `PyFlyt/QuadX-Gates-v4`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gym_envs.QuadXGatesEnv` |
| Config class | `PyFlyt.gym_envs.QuadXGatesEnvConfig` |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |

## Quick start

```python
import gymnasium

from PyFlyt.gym_envs import QuadXGatesEnvConfig

config = QuadXGatesEnvConfig(num_targets=3)
env = gymnasium.make("PyFlyt/QuadX-Gates-v4", config=config)
observation, info = env.reset(seed=0)
observation, reward, termination, truncation, info = env.step(env.action_space.sample())

print(observation["rgba_cam"].shape)  # (4, 128, 128)
env.close()
```

The environment renders the image of the observation in software, thus it is headless for each `render_mode`.
Give `render_mode="rgb_array"` to also get frames from `env.render()`.
The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Config

```{pyflyt-config} PyFlyt.gym_envs.QuadXGatesEnvConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.QuadXGatesEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.QuadXGatesEnv
:kind: observation
:config: {"angle_representation": "euler"}
```

`attitude` is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the previous agent step |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |

`rgba_cam` is the image of the onboard camera.
Its shape is `(4, height, width)`: the 4 channels are red, green, blue and alpha.
The `resolution` field of `camera` gives the height and the width.

`target_deltas` is an array with one row of 3 values for each gate that remains.
A row is the vector from the vehicle to the centre of the gate, body frame, in m.
The first row is the next gate.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.QuadXGatesEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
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
The default `flight_dome_size` of this environment is `inf`.
Thus, set `flight_dome_size` to use flight mode `2`, `3`, `4` or `7`.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 3 control steps.
The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

- `+100` if the distance to the centre of the next gate is less than `goal_reach_distance`

This environment has no dense reward and no `sparse_reward` field.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. The default is `inf`, thus this event does not occur. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The distance to the next gate is more than `2 * max_gate_distance`. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The vehicle reaches the last gate. | Termination. The environment adds `+100` to the reward. | `env_complete` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | none |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.QuadXGatesEnv
```

## Notes

- The vehicle always has its onboard camera. The environment captures one image for each agent step.
- Software render is the slowest part of an agent step. Keep the `resolution` of `camera` small.
- The environment samples new gates on each `reset`. The first gate is between `min_gate_distance` and `max_gate_distance` from `(0, 0, 1)`.
- Each next gate is at a random distance and a random angle from the gate before it. `max_gate_angles` gives the largest angle.
- The next gate is green. The other gates are yellow. A gate that the vehicle reached is red.
- The vehicle reaches a gate when it is near the centre. The environment does not examine the direction of the flight.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- If the vehicle reaches a gate in an agent step that ends in a failure, the reward is `-100`.
