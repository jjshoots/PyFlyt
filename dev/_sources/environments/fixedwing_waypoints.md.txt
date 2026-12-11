# PyFlyt/Fixedwing-Waypoints-v5

The agent flies a plane through a list of waypoints, in order.

```{pyflyt-clip} fixedwing_waypoints
:alt: A plane with a blue wing that flies above the floor to a waypoint.

A scripted policy in `PyFlyt/Fixedwing-Waypoints-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gymnasium_envs.FixedwingWaypointsEnv` |
| Config class | [`PyFlyt.gymnasium_envs.FixedwingWaypointsEnvConfig`](#fixedwingwaypointsenvconfig) |
| Default vehicle | `FIXEDWING_DEFAULT` |

## Quick start

```python
import gymnasium

from PyFlyt.gymnasium_envs import FixedwingWaypointsEnvConfig

config = FixedwingWaypointsEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/Fixedwing-Waypoints-v5", config=config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.FixedwingWaypointsEnv
:kind: observation
```

The `attitude` entry holds more than the attitude. It is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Attitude | 13, or 12 if `angle_representation="euler"` | The [vehicle state](../reference/flight_modes.md#state): angular velocity, orientation, linear velocity, position. The orientation is a quaternion, or 3 Euler angles if `angle_representation="euler"`. |
| Previous action | 4 | The action of the previous agent step |
| Auxiliary state | 6 | The actuation of the 5 surfaces, then the throttle of the motor |

The 5 surfaces are: left aileron, right aileron, horizontal tail, vertical tail, main wing.

The `target_deltas` entry is an `(n, 3)` array.
It has one row for each waypoint that the plane did not reach, the next waypoint first.
A row is the vector from the plane to the waypoint, in the body frame.
The array becomes shorter when the plane reaches a waypoint.
Its bounds are `-2 * flight_dome_size` and `2 * flight_dome_size`: `-200` and `200` m with the default Config.

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.FixedwingWaypointsEnv
:kind: action
```

The action is `roll, pitch, yaw, thrust`, the setpoint of [fixed-wing flight mode `0`](../reference/flight_modes.md#fixed-wing).
`roll`, `pitch` and `yaw` are surface commands, not angles or rates: `1` and `-1` give the full deflection of the surfaces of that axis.
The environment maps `thrust` from `[-1, 1]` to the pwm of the motor, `[0, 1]`: `-1` is no thrust.
The environment does not clip the action. Keep each value in the action space: a surface or motor command outside `[-1, 1]` raises an `AssertionError`.

## Reward

The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+ max(3 * progress, 0)`. The `progress` is the decrease of the distance to the next waypoint, in m.
- `+ 1 /` the distance to the next waypoint, in m

If `sparse_reward=True`, the environment adds no term.

In the 2 reward modes, the reward of the control step becomes `100` when the plane reaches a waypoint.
The plane reaches a waypoint when the distance to the waypoint is less than `goal_reach_distance`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches a different body. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The plane is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The plane reaches the last waypoint. | Truncation, not termination. The reward of the control step becomes `100`. | `env_complete` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | No key of `info` changes. |

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.FixedwingWaypointsEnv
```

The key `num_targets_reached` is an integer.
It counts the waypoints that the plane reached in the episode.

## Config

Each field of `FixedwingWaypointsEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.FixedwingWaypointsEnvConfig
```

The `waypoints` field is a `WaypointHandlerConfig`.
The table below gives the defaults of that class. The default of this environment is different: `goal_reach_distance=2.0` and `min_height=0.5`.

```{pyflyt-config} PyFlyt.env_base.WaypointHandlerConfig
```

## Notes

- The reward of `100` for a waypoint replaces all other terms of that control step, but not a failure penalty.
- If the plane reaches a waypoint in an agent step that ends in a failure, the reward is `-100`. `num_targets_reached` counts the waypoint.
- The plane starts at `start_pos`, 10 m above the floor. Its start velocity is 20 m/s forward.
- The Config rejects `waypoints.use_yaw_targets=True`. This environment does not observe yaw targets.
- `FlattenWaypointEnv` in `PyFlyt.gymnasium_envs` changes the observation into one vector of fixed size.
