# PyFlyt/QuadX-Waypoints-v5

The agent flies a quadrotor to a list of waypoints, in order.

```{pyflyt-clip} quadx_waypoints
:alt: A small red quadrotor that flies above a checkered floor.

A scripted policy in `PyFlyt/QuadX-Waypoints-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gymnasium_envs.QuadXWaypointsEnv` |
| Config class | [`PyFlyt.gymnasium_envs.QuadXWaypointsEnvConfig`](#quadxwaypointsenvconfig) |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |

## Quick start

```python
import gymnasium

from PyFlyt.gymnasium_envs import QuadXWaypointsEnvConfig

config = QuadXWaypointsEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Waypoints-v5", config=config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXWaypointsEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXWaypointsEnv
:kind: observation
:config: {"waypoints": {"use_yaw_targets": true}}
```

`attitude` holds more than the attitude. It is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Attitude | 13, or 12 if `angle_representation="euler"` | The [vehicle state](../reference/flight_modes.md#state): angular velocity, orientation, linear velocity, position. The orientation is a quaternion, or 3 Euler angles if `angle_representation="euler"`. |
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the previous agent step |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |

`target_deltas` is an array with one row for each waypoint that the vehicle did not reach.
The first row is the next waypoint.

| Part of a row | Size | Content |
| --- | --- | --- |
| Position delta | 3 | The vector from the vehicle to the waypoint, body frame, in m |
| Yaw error | 0 or 1 | Only if `use_yaw_targets=True`. The yaw of the waypoint minus the yaw of the vehicle, in rad. |

When the vehicle reaches a waypoint, the array loses its first row.
The bounds of `target_deltas` are `-2 * flight_dome_size` and `2 * flight_dome_size`.

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXWaypointsEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes page](../reference/flight_modes) gives the meaning of each flight mode.

```{pyflyt-flight-modes} PyFlyt.gymnasium_envs.QuadXWaypointsEnv
:modes: 0 -1
```

## Reward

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
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | No key of `info` changes. |
| The vehicle reaches the last waypoint. | Truncation, not termination. The reward of the control step becomes `100`. | `env_complete` |

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.QuadXWaypointsEnv
```

`num_targets_reached` is the count of waypoints that the vehicle reached in the episode.

## Config

Each field of `QuadXWaypointsEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.QuadXWaypointsEnvConfig
```

The `waypoints` field is a `WaypointHandlerConfig`. This environment uses the defaults of that class.

```{pyflyt-config} PyFlyt.env_base.WaypointHandlerConfig
```

## Notes

- The environment samples new waypoints on each `reset`. Each waypoint is between 1 m and `0.9 * flight_dome_size` from the origin.
- If the vehicle reaches a waypoint in an agent step that ends in a failure, the reward is `-100`. `num_targets_reached` counts the waypoint.
- `progress` is `0` in the first control step after a `reset`.
- The observation does not have a fixed size. For a fixed size, wrap the environment in `FlattenWaypointEnv`.

```python
from PyFlyt.gymnasium_envs import FlattenWaypointEnv

env = FlattenWaypointEnv(gymnasium.make("PyFlyt/QuadX-Waypoints-v5"), context_length=2)
observation, info = env.reset(seed=0)
print(observation.shape)  # (27,): `attitude` and the next 2 waypoints
env.close()
```

`FlattenWaypointEnv` joins `attitude` and the next `context_length` rows of `target_deltas`.
If fewer waypoints remain, the wrapper fills the other rows with zeros.

This snippet sets the number of waypoints and adds yaw targets:

```python
from PyFlyt.env_base import WaypointHandlerConfig

config = QuadXWaypointsEnvConfig(
    waypoints=WaypointHandlerConfig(num_targets=2, use_yaw_targets=True)
)
env = gymnasium.make("PyFlyt/QuadX-Waypoints-v5", config=config)
observation, info = env.reset(seed=0)
print(observation["target_deltas"].shape)  # (2, 4)
env.close()
```
