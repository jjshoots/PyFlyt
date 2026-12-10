# PyFlyt/QuadX-Obstacle-Avoidance-v0

```{pyflyt-unverified}
```

The agent flies a quadrotor to a goal through a field of pillars, with a depth image from the onboard camera.

```{pyflyt-clip} quadx_obstacle_avoidance
:alt: A quadrotor between grey pillars.

A scripted policy in `PyFlyt/QuadX-Obstacle-Avoidance-v0`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/QuadX-Obstacle-Avoidance-v0` |
| Environment class | `PyFlyt.gym_envs.QuadXObstacleAvoidanceEnv` |
| Config class | `PyFlyt.gym_envs.QuadXObstacleAvoidanceEnvConfig` |
| Default vehicle | `QUADX_CF2X` |
| Status | Unverified |

## Quick start

```python
from PyFlyt.gym_envs import QuadXObstacleAvoidanceEnv, QuadXObstacleAvoidanceEnvConfig

config = QuadXObstacleAvoidanceEnvConfig(num_obstacles=8)
env = QuadXObstacleAvoidanceEnv(config)
observation, info = env.reset(seed=0)

termination, truncation = False, False
while not (termination or truncation):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)

print(observation["depth_cam"].shape)  # (1, 48, 64)
env.close()
```

The `config` argument is optional.
If you do not give it, the environment uses the default Config.
The environment renders the image of the observation in software, thus it is headless for each `render_mode`.
Give `render_mode="rgb_array"` to also get frames from `env.render()`.

## Config

```{pyflyt-config} PyFlyt.gym_envs.QuadXObstacleAvoidanceEnvConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.QuadXObstacleAvoidanceEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.QuadXObstacleAvoidanceEnv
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
| Previous action | 4 | The action of the previous agent step |
| Auxiliary state | 4 | The throttle of each rotor |

`depth_cam` is the depth image of the onboard camera.
Its shape is `(1, height, width)`.
The `resolution` field of `camera` gives the height and the width.
Each value is the distance along the camera axis, divided by `max_depth`.
The value is `1.0` at `max_depth` or farther, and for the sky.
The camera has a gimbal: it stays level when the vehicle rolls or pitches, and it turns with the yaw of the vehicle.

`goal_delta` is the vector from the vehicle to the goal, body frame, in m.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.QuadXObstacleAvoidanceEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `0` | `vp, vq, vr, T`: angular velocities in rad/s, then thrust | `-pi, -pi, -pi, 0` | `pi, pi, pi, 0.8` |
| `-1` | The pwm of each of the 4 rotors | `0, 0, 0, 0` | `0.8, 0.8, 0.8, 0.8` |
| `1` | `p, q, r, vz`: angles in rad, then the vertical velocity in m/s | `-pi, -pi, -pi, -V` | `pi, pi, pi, V` |
| `2` | `vp, vq, vr, z`: angular velocities in rad/s, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, D` |
| `3` | `p, q, r, z`: angles in rad, then the height in m | `-pi, -pi, -pi, 0` | `pi, pi, pi, D` |
| `4` | `u, v, vr, z`: local velocities in m/s, the yaw rate in rad/s, the height in m | `-V, -V, -pi, 0` | `V, V, pi, D` |
| `5` (default) | `u, v, vr, vz`: local velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `6` | `vx, vy, vr, vz`: ground velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `7` | `x, y, r, z`: the position in m, the yaw angle in rad, the height in m | `-D, -D, -pi, 0` | `D, D, pi, D` |

Each flight mode has its own bounds, and each bound is finite.
`D` is `flight_dome_size`, in m. The default is `15`.
`V` is `max_setpoint_velocity`, in m/s. The default is `2`.
In flight mode `5`, the vehicle sinks slowly when `vz` is `0`. Use `vz` to hold the height.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 4 control steps.
The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

- `3 * (d_previous - d)`, where `d` is the distance to the goal in m and `d_previous` is that distance after the previous control step. The sum of this term over an episode is `3` times the decrease of the distance. The environment does not add this term if `sparse_reward` is `True`.
- `-0.01 * vr^2`, where `vr` is the yaw rate in rad/s. The environment does not add this term if `sparse_reward` is `True`.
- `+100` if the distance to the goal is less than `goal_reach_distance`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle touches a pillar. | Termination and failure. The reward of the agent step is `-100`. | `collision`, `obstacle_collision` |
| The lateral distance of the vehicle from `start_pos` is more than `corridor_half_width`. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The height of the vehicle is more than `ceiling_height`. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The distance to the goal is less than `goal_reach_distance`. | Termination. The environment adds `+100` to the reward. | `env_complete` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation. | none |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.QuadXObstacleAvoidanceEnv
```

## Notes

- The environment makes the course from `start_pos`. With the default Config, the goal is 10 m ahead of `start_pos` along x, at the start height. Its lateral offset is from `-1.5` m to `1.5` m.
- The corridor is 3 m to each side of `start_pos`. The ceiling is at 3 m. The depth image does not show the corridor walls or the ceiling.
- The pillars are vertical cylinders from the floor to the ceiling, with a radius of `obstacle_radius`. The vehicle cannot fly above them.
- The pillars are in a grid of cells between `obstacle_clearance` after the start and `obstacle_clearance` before the goal. With the default Config, the grid has 4 by 4 cells of 1.5 m, and 12 cells have one pillar each.
- Each pillar moves a random distance from the centre of its cell. The distance between the surfaces of two pillars is always `min_obstacle_gap` or more, thus a path to the goal always exists.
- With the default Config, the straight line from the start to the goal touches a pillar in approximately half of the episodes.
- The environment samples a new goal and new pillars on each `reset`. `env.unwrapped.goal` is the goal. `env.unwrapped.aviary.config.obstacles` holds the pillars of the episode.
- The vehicle always has its onboard camera. The environment captures one image for each agent step.
- Software render is the slowest part of an agent step. Keep the `resolution` of `camera` small.
- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- If the vehicle reaches the goal in an agent step that ends in a failure, the reward is `-100`.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.

## Verification

This environment is unverified.
A scripted policy reads the positions of the pillars from the simulation. It does not use the depth image.
It completed 100 of 100 episodes (seeds 0 to 99) in flight mode `5`, and 100 of 100 in flight mode `6`.
The same policy without the avoidance part flies straight to the goal and completed 49 of 100 episodes. The other 51 episodes ended on a pillar.
No trained policy exists.
To verify it, train PPO with a CNN on `depth_cam` for 3,000,000 agent steps with the default Config and 3 seeds.
The check passes if the success rate (`env_complete`) is 70% or more over 100 evaluation episodes for each seed.
The same training with `depth_cam` set to zero must give a success rate that is at least 20 points lower.
