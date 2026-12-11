# PyFlyt/QuadX-Pole-Waypoints-v5

The agent flies a quadrotor to a list of waypoints and keeps a free pole upright on top of it.

```{pyflyt-clip} quadx_pole_waypoints
:alt: A quadrotor that balances a thin vertical pole while it flies.

A scripted policy in `PyFlyt/QuadX-Pole-Waypoints-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gymnasium_envs.QuadXPoleWaypointsEnv` |
| Config class | [`PyFlyt.gymnasium_envs.QuadXPoleWaypointsEnvConfig`](#quadxpolewaypointsenvconfig) |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |

## Quick start

```python
import gymnasium

from PyFlyt.gymnasium_envs import QuadXPoleWaypointsEnvConfig

config = QuadXPoleWaypointsEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Pole-Waypoints-v5", config=config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Config

Each field of `QuadXPoleWaypointsEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.QuadXPoleWaypointsEnvConfig
```

The `waypoints` field is a `WaypointHandlerConfig`.
This environment changes the default of `min_height` to `1.3`.

```{pyflyt-config} PyFlyt.env_base.WaypointHandlerConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXPoleWaypointsEnv
:kind: observation
```

With `angle_representation="euler"`, the orientation has 3 Euler angles in place of the 4 values of the quaternion: 1 value less.

`attitude` is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the previous agent step |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |
| Pole top position | 3 | Relative to the vehicle, body frame, in m |
| Pole bottom position | 3 | Relative to the vehicle, body frame, in m |
| Pole top velocity | 3 | Relative to the vehicle, body frame, in m/s |
| Pole bottom velocity | 3 | Relative to the vehicle, body frame, in m/s |

`target_deltas` is an array with one row of 3 values for each waypoint that the vehicle did not reach.
A row is the vector from the vehicle to the waypoint, body frame, in m.
The first row is the next waypoint.
When the vehicle reaches a waypoint, the array loses its first row.
The bounds of `target_deltas` are `-2 * flight_dome_size` and `2 * flight_dome_size`.

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXPoleWaypointsEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `-1` (default) | The pwm of each rotor, a fraction of `max_rpm` | `0, 0, 0, 0` | `0.8, 0.8, 0.8, 0.8` |

The [flight modes page](../reference/flight_modes.md#action-bounds-of-the-quadx-environments) gives the action and the bounds of each other flight mode.

Each flight mode has its own bounds, and each bound is finite.
If a flight mode has a position or a height, the Config must have a finite `flight_dome_size`.

The default is flight mode `-1` because a flight controller adds too much delay for this task.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 3 control steps.
The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+ max(15 * progress, 0)`. `progress` is the decrease of the distance to the next waypoint in that control step.
- `+ 0.5 /` the distance to the next waypoint, in m
- `+ 0.5 -` the lean of the pole
- `-0.01 *` the square of the yaw rate

If `sparse_reward=True`, the environment adds no term.

In the two reward modes, a reached waypoint replaces the reward of the control step with `300`.
The vehicle reaches a waypoint when the distance is less than `goal_reach_distance`.

The lean of the pole is the horizontal distance between the top and the bottom of the pole, in m.
If the top is below the bottom, the lean is `1.0`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. The pole is also a body. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | none |
| The vehicle reaches the last waypoint. | Truncation. The reward of the control step becomes `300`. | `env_complete` |

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.QuadXPoleWaypointsEnv
```

`num_targets_reached` is the count of waypoints that the vehicle reached in the episode.

## Notes

- The Config rejects `use_yaw_targets=True` in `waypoints`. This environment has no yaw targets.
- On each `reset`, the environment puts the base of the pole at `(0, 0, 1.55)`, above the vehicle. No joint holds the pole on the vehicle.
- The environment samples new waypoints on each `reset`. Each waypoint is between 1 m and `0.9 * flight_dome_size` from the origin.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- If the vehicle reaches a waypoint in an agent step that ends in a failure, the reward is `-100`. `num_targets_reached` counts the waypoint.
- The observation does not have a fixed size. For a fixed size, wrap the environment in `FlattenWaypointEnv`.

```python
from PyFlyt.gymnasium_envs import FlattenWaypointEnv

env = FlattenWaypointEnv(gymnasium.make("PyFlyt/QuadX-Pole-Waypoints-v5"), context_length=2)
observation, info = env.reset(seed=0)
print(observation.shape)  # (39,): `attitude` and the next 2 waypoints
env.close()
```
