# PyFlyt/QuadX-Ball-In-Cup-v5

The agent swings a ball on a string into a cup on top of a quadrotor, then flies to the point `(0, 0, 1)`.

```{pyflyt-clip} quadx_ball_in_cup
:alt: A quadrotor with a red cup on top. A ball hangs below it on a string.

A scripted policy in `PyFlyt/QuadX-Ball-In-Cup-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gym_envs.QuadXBallInCupEnv` |
| Config class | `PyFlyt.gym_envs.QuadXBallInCupEnvConfig` |
| Default vehicle | `QUADX_CF2X` |

## Quick start

```python
import gymnasium

from PyFlyt.gym_envs import QuadXBallInCupEnvConfig

config = QuadXBallInCupEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Ball-In-Cup-v5", config=config)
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

```{pyflyt-config} PyFlyt.gym_envs.QuadXBallInCupEnvConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.QuadXBallInCupEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.QuadXBallInCupEnv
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
| Ball position | 3 | Relative to the vehicle, body frame, in m |
| Ball velocity | 3 | The ground velocity of the ball, body frame, in m/s |

## Action space

```{pyflyt-space} PyFlyt.gym_envs.QuadXBallInCupEnv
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

The reward uses 4 errors of the vehicle.
Each error is a norm: angular velocity, orientation, linear velocity, and position relative to `(0, 0, 1)`.

If `sparse_reward=False`:

- `+0.4`
- `-0.01 *` the square of the yaw rate
- `-0.01 *` the sum of the squares of the 4 errors
- If the ball is above the vehicle: `-4 * ln(0.45 * d + 0.01)`. `d` is the distance from the ball to the vehicle, in m.
- If the ball is not above the vehicle: `+` the height of the ball relative to the vehicle, in m. This value is negative.

If `sparse_reward=True`, the environment adds none of these terms.

If the ball touches the vehicle, the environment examines these cases in this order:

1. The ball is below the vehicle. This is a failure: the reward of the agent step is `-100`.
2. The position error is less than `goal_reach_distance`, in m, and the linear velocity error is less than `goal_reach_velocity`, in m/s. The environment adds `+1000`.
3. If `sparse_reward=False`, the environment adds `50 *` the decrease of `e`, and `10 / (e + 0.1)`. `e` is the square of the position error.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation. | none |
| The ball touches the vehicle from below. | Termination and failure. The reward of the agent step is `-100`. | `self_collision` |
| The ball touches the vehicle from above, and the two errors are less than their limits. | Truncation. The environment adds `+1000` to the reward. | `env_complete` |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.QuadXBallInCupEnv
```

## Notes

- On each `reset`, the vehicle starts at `(0, 0, 4)`. The ball hangs 0.5 m below the vehicle at a random angle.
- A fixed joint holds the cup on the vehicle. A point joint holds the string on the vehicle.
- Success is a truncation, not a termination. With a termination, the task needs a much larger reward at the end.
- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- The vehicle has its onboard camera only when the environment renders. The camera points down at the ball. The observation does not contain the image.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- `env.unwrapped.aviary` is the Aviary of the current episode.
