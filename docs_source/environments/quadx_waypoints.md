# PyFlyt/QuadX-Waypoints-v5

The agent flies a quadrotor to a list of waypoints, in order.

```{pyflyt-clip} quadx_waypoints
:alt: A small red quadrotor that flies above a checkered floor.

A scripted policy in `PyFlyt/QuadX-Waypoints-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gym_envs.QuadXWaypointsEnv` |
| Config class | `PyFlyt.gym_envs.QuadXWaypointsEnvConfig` |
| Default vehicle | `QUADX_CF2X` |

## Quick start

```python
import gymnasium

from PyFlyt.gym_envs import QuadXWaypointsEnvConfig

config = QuadXWaypointsEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Waypoints-v5", config=config)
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

```{pyflyt-config} PyFlyt.gym_envs.QuadXWaypointsEnvConfig
```

The `waypoints` field is a `WaypointHandlerConfig`:

```{pyflyt-config} PyFlyt.gym_envs.WaypointHandlerConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.QuadXWaypointsEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.QuadXWaypointsEnv
:kind: observation
:config: {"angle_representation": "euler"}
```

```{pyflyt-space} PyFlyt.gym_envs.QuadXWaypointsEnv
:kind: observation
:config: {"waypoints": {"use_yaw_targets": true}}
```

`attitude` is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | 4 | The action of the previous agent step |
| Auxiliary state | 4 | The throttle of each rotor |

`target_deltas` is an array with one row for each waypoint that the vehicle did not reach.
The first row is the next waypoint.

| Part of a row | Size | Content |
| --- | --- | --- |
| Position delta | 3 | The vector from the vehicle to the waypoint, body frame, in m |
| Yaw error | 0 or 1 | Only if `use_yaw_targets=True`. The yaw of the waypoint minus the yaw of the vehicle, in rad. |

When the vehicle reaches a waypoint, the array loses its first row.
The bounds of `target_deltas` are `-2 * flight_dome_size` and `2 * flight_dome_size`.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.QuadXWaypointsEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `0` (default) | `vp, vq, vr, T`: angular velocities in rad/s, then thrust | `-pi, -pi, -pi, 0` | `pi, pi, pi, 0.8` |
| `-1` | The pwm of each of the 4 rotors | `0, 0, 0, 0` | `0.8, 0.8, 0.8, 0.8` |
| `1` | `p, q, r, vz`: angles in rad, then the vertical velocity in m/s | `-pi, -pi, -pi, -V` | `pi, pi, pi, V` |
| `2` | `vp, vq, vr, z`: angular velocities in rad/s, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, D` |
| `3` | `p, q, r, z`: angles in rad, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, D` |
| `4` | `u, v, vr, z`: local velocities in m/s, the yaw rate in rad/s, the height in m | `-V, -V, -pi, 0` | `V, V, pi, D` |
| `5` | `u, v, vr, vz`: local velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `6` | `vx, vy, vr, vz`: ground velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `7` | `x, y, r, z`: the position in m, the yaw angle in rad, the height in m | `-D, -D, -pi, 0` | `D, D, pi, D` |

Each flight mode has its own bounds, and each bound is finite.
`D` is `flight_dome_size`, in m.
`V` is `max_setpoint_velocity`, in m/s.
If a flight mode has a position or a height, the Config must have a finite `flight_dome_size`.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 4 control steps.
The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+ max(3 * progress, 0)`. `progress` is the decrease of the distance to the next waypoint in that control step.
- `+ 0.1 /` the distance to the next waypoint, in m
- `-0.01 *` the square of the yaw rate

If `sparse_reward=True`, the environment adds no term.

In the two reward modes, a reached waypoint replaces the reward of the control step with `100`.
The vehicle reaches a waypoint when the distance is less than `goal_reach_distance`.
If `use_yaw_targets=True`, the yaw error must also be less than `goal_reach_angle`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation. | none |
| The vehicle reaches the last waypoint. | Truncation. The reward of the control step becomes `100`. | `env_complete` |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.QuadXWaypointsEnv
```

`num_targets_reached` is the count of waypoints that the vehicle reached in the episode.

## Notes

- The environment samples new waypoints on each `reset`. Each waypoint is between 1 m and `0.9 * flight_dome_size` from the origin.
- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- If the vehicle reaches a waypoint in an agent step that ends in a failure, the reward is `-100`. `num_targets_reached` counts the waypoint.
- `progress` is `0` in the first control step after a `reset`.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- `env.unwrapped.aviary` is the Aviary of the current episode.
- The observation does not have a fixed size. For a fixed size, wrap the environment in `FlattenWaypointEnv`.

```python
from PyFlyt.gym_envs import FlattenWaypointEnv

env = FlattenWaypointEnv(gymnasium.make("PyFlyt/QuadX-Waypoints-v5"), context_length=2)
observation, info = env.reset(seed=0)
print(observation.shape)  # (27,): `attitude` and the next 2 waypoints
env.close()
```

`FlattenWaypointEnv` joins `attitude` and the next `context_length` rows of `target_deltas`.
If fewer waypoints remain, the wrapper fills the other rows with zeros.

This snippet sets the number of waypoints and adds yaw targets:

```python
from PyFlyt.gym_envs import WaypointHandlerConfig

config = QuadXWaypointsEnvConfig(
    waypoints=WaypointHandlerConfig(num_targets=2, use_yaw_targets=True)
)
env = gymnasium.make("PyFlyt/QuadX-Waypoints-v5", config=config)
observation, info = env.reset(seed=0)
print(observation["target_deltas"].shape)  # (2, 4)
env.close()
```
