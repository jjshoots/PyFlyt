# PyFlyt/Fixedwing-Waypoints-v5

The agent flies a plane through a list of waypoints, in order.

```{pyflyt-clip} fixedwing_waypoints
:alt: A plane with a blue wing that flies above the floor to a waypoint.

A scripted policy in `PyFlyt/Fixedwing-Waypoints-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gym_envs.FixedwingWaypointsEnv` |
| Config class | `PyFlyt.gym_envs.FixedwingWaypointsEnvConfig` |
| Default vehicle | `FIXEDWING_DEFAULT` |

## Quick start

```python
import gymnasium

from PyFlyt.gym_envs import FixedwingWaypointsEnvConfig

config = FixedwingWaypointsEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/Fixedwing-Waypoints-v5", config=config)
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

```{pyflyt-config} PyFlyt.gym_envs.FixedwingWaypointsEnvConfig
```

The `waypoints` field is a `WaypointHandlerConfig`:

```{pyflyt-config} PyFlyt.gym_envs.WaypointHandlerConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.FixedwingWaypointsEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.FixedwingWaypointsEnv
:kind: observation
:config: {"angle_representation": "euler"}
```

The `attitude` entry is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | 4 | The action of the previous agent step |
| Auxiliary state | 6 | The actuation of the 5 surfaces, then the throttle of the motor |

The 5 surfaces are: left aileron, right aileron, horizontal tail, vertical tail, main wing.

The `target_deltas` entry is an `(n, 3)` array.
It has one row for each waypoint that the plane did not reach, the next waypoint first.
A row is the vector from the plane to the waypoint, in the body frame.
The array becomes shorter when the plane reaches a waypoint.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.FixedwingWaypointsEnv
:kind: action
```

The action is `roll, pitch, yaw, thrust`.
The environment maps the thrust from `[-1, 1]` to `[0, 1]`.
Then it gives the 4 values to the vehicle as the setpoint of flight mode `0`.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 4 control steps.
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
| The plane reaches the last waypoint. | Truncation. The reward of the control step becomes `100`. | `env_complete` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation. | none |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.FixedwingWaypointsEnv
```

The key `num_targets_reached` is an integer.
It counts the waypoints that the plane reached in the episode.

## Notes

- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- The reward of `100` for a waypoint replaces all other terms of that control step, but not a failure penalty.
- If the plane reaches a waypoint in an agent step that ends in a failure, the reward is `-100`. `num_targets_reached` counts the waypoint.
- The plane starts at `start_pos`, 10 m above the floor. Its start velocity is 20 m/s forward.
- The Config rejects `waypoints.use_yaw_targets=True`. This environment does not observe yaw targets.
- The default `waypoints` field sets `goal_reach_distance=2.0` and `min_height=0.5`.
- `FlattenWaypointEnv` in `PyFlyt.gym_envs` changes the observation into one vector of fixed size.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- `env.unwrapped.aviary` is the Aviary of the current episode.
