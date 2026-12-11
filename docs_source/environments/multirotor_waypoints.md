# PyFlyt/Multirotor-Waypoints-v0

```{pyflyt-unverified}
```

The agent flies a multirotor to a list of waypoints, in order. Each episode uses a different vehicle.

The pool is the list of vehicles in the `vehicle_pool` field.
On each `reset`, the environment selects one vehicle of the pool and samples it.

```{pyflyt-clip} multirotor_waypoints
:alt: An octorotor that flies above a checkered floor.

A scripted policy in `PyFlyt/Multirotor-Waypoints-v0`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/Multirotor-Waypoints-v0` |
| Environment class | `PyFlyt.gym_envs.MultirotorWaypointsEnv` |
| Config class | `PyFlyt.gym_envs.MultirotorWaypointsEnvConfig` |
| Default vehicle | `QUADX_CF2X`, `HEX_X`, `OCT_X`, `COAX_X8`, `Y6` |
| Status | Unverified |

## Quick start

```python
from PyFlyt.gym_envs import MultirotorWaypointsEnv, MultirotorWaypointsEnvConfig

config = MultirotorWaypointsEnvConfig()
env = MultirotorWaypointsEnv(config)
observation, info = env.reset(seed=0)

termination, truncation = False, False
while not (termination or truncation):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
env.close()
```

The `config` argument is optional.
If you do not give it, the environment uses the default Config.

## Config

```{pyflyt-config} PyFlyt.gym_envs.MultirotorWaypointsEnvConfig
```

Each entry of the default `vehicle_pool` is a `Randomizer` of a `MultirotorConfig`.
An entry can also be a `MultirotorConfig` with no Randomizer.
On each `reset`, the environment selects one entry, with equal probability for each entry.
If the entry is a `Randomizer`, the environment samples a new Config from it.
To make a vehicle more frequent, put its entry in `vehicle_pool` two or more times.

Each entry of the default pool has these rules:

| Field path | Distribution | Range |
| --- | --- | --- |
| `rotors.rotors.*.thrust_coef` | `ScaledConfig` | 0.9 to 1.1 times the preset value |
| `rotors.rotors.*.tau` | `ScaledConfig` | 0.8 to 1.2 times the preset value |
| `rotational_drag_coef` | `ScaledConfig` | 0.5 to 1.5 times the preset value |

Each vehicle of the pool must have the same `control_hz`.
Each vehicle of the pool must keep its default spawn pose.

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.MultirotorWaypointsEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.MultirotorWaypointsEnv
:kind: observation
:config: {"angle_representation": "euler"}
```

```{pyflyt-space} PyFlyt.gym_envs.MultirotorWaypointsEnv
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
| Auxiliary state | 8 | The throttle of each rotor. Zeros fill the slots after the last rotor. |

The size of the auxiliary state is the largest count of rotors in the pool.
With the default pool, that is 8.

`target_deltas` is an array with one row for each waypoint that the vehicle did not reach.
The first row is the next waypoint.

| Part of a row | Size | Content |
| --- | --- | --- |
| Position delta | 3 | The vector from the vehicle to the waypoint, body frame, in m |
| Yaw error | 0 or 1 | Only if `use_yaw_targets=True`. The yaw of the waypoint minus the yaw of the vehicle, in rad. |

When the vehicle reaches a waypoint, the array loses its first row.
The bounds of `target_deltas` are `-2 * flight_dome_size` and `2 * flight_dome_size`.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.MultirotorWaypointsEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.
The action has 4 values for each vehicle of the pool.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `0` (default) | `vp, vq, vr, T`: angular velocities in rad/s, then thrust | `-pi, -pi, -pi, 0` | `pi, pi, pi, 0.8` |
| `1` | `p, q, r, vz`: angles in rad, then the vertical velocity in m/s | `-pi, -pi, -pi, -V` | `pi, pi, pi, V` |
| `2` | `vp, vq, vr, z`: angular velocities in rad/s, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, D` |
| `3` | `p, q, r, z`: angles in rad, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, D` |
| `4` | `u, v, vr, z`: local velocities in m/s, the yaw rate in rad/s, the height in m | `-V, -V, -pi, 0` | `V, V, pi, D` |
| `5` | `u, v, vr, vz`: local velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `6` | `vx, vy, vr, vz`: ground velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `7` | `x, y, r, z`: the position in m, the yaw angle in rad, the height in m | `-D, -D, -pi, 0` | `D, D, pi, D` |

`D` is `flight_dome_size`, in m.
`V` is `max_setpoint_velocity`, in m/s.
The Config does not accept the flight mode `-1` or a custom flight mode.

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
| The vehicle reaches the last waypoint. | Termination. The reward of the control step becomes `100`. | `env_complete` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | none |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.MultirotorWaypointsEnv
```

`num_targets_reached` is the count of waypoints that the vehicle reached in the episode.
`frame_index` is the index in `vehicle_pool` of the vehicle of the episode.

## Notes

- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- If the vehicle reaches a waypoint in an agent step that ends in a failure, the reward is `-100`. `num_targets_reached` counts the waypoint.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- The environment samples new waypoints on each `reset`. Each waypoint is between 1 m and `0.9 * flight_dome_size` from the origin.
- The default episode is 20 s long, not 10 s.
- The environment uses one random generator. On `reset`, it selects the vehicle first, then samples its Config, then the waypoints.
- The reset option `frame_index` selects one vehicle of the pool. It must be an index of `vehicle_pool`.

This snippet flies each vehicle of the pool for 5 agent steps:

```python
for frame_index in range(len(config.vehicle_pool)):
    env = MultirotorWaypointsEnv(config)
    observation, info = env.reset(seed=0, options={"frame_index": frame_index})
    for _ in range(5):
        observation, reward, termination, truncation, info = env.step(env.action_space.sample())
    print(frame_index, info["frame_index"], observation["attitude"].shape)
    env.close()
```

The observation does not have a fixed size. For a fixed size, wrap the environment in `FlattenWaypointEnv`.

```python
from PyFlyt.gym_envs import FlattenWaypointEnv

env = FlattenWaypointEnv(MultirotorWaypointsEnv(config), context_length=2)
observation, info = env.reset(seed=0)
print(observation.shape)  # (31,): `attitude` and the next 2 waypoints
env.close()
```

## Verification

This environment is unverified.
A scripted policy in flight mode `7` flies to the next waypoint. It completed 27 of 30 episodes: 6 seeds for each vehicle of the pool. The 3 other episodes ended in 2 collisions and 1 exit from the flight dome.
A random policy in flight mode `0` reached 0 waypoints in 20 episodes.
No trained policy exists.
To verify it, train PPO for 10,000,000 agent steps with the default Config, `FlattenWaypointEnv` and 3 seeds.
The check passes if the mean `num_targets_reached` is 3 or more for each vehicle and each seed, over 50 evaluation episodes.
The policy must also complete 50% of the episodes for each vehicle.
