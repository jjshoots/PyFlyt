# PyFlyt/QuadX-Ball-In-Cup-v5

The agent swings a ball on a string into a cup on top of a quadrotor, then flies to the point `(0, 0, 1)`.

```{pyflyt-clip} quadx_ball_in_cup
:alt: A quadrotor with a red cup on top. A ball hangs below it on a string.

A scripted policy in `PyFlyt/QuadX-Ball-In-Cup-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gymnasium_envs.QuadXBallInCupEnv` |
| Config class | [`PyFlyt.gymnasium_envs.QuadXBallInCupEnvConfig`](#quadxballincupenvconfig) |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |

## Quick start

```python
import gymnasium

from PyFlyt.gymnasium_envs import QuadXBallInCupEnvConfig

config = QuadXBallInCupEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Ball-In-Cup-v5", config=config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXBallInCupEnv
:kind: observation
```

The observation is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Attitude | 13, or 12 if `angle_representation="euler"` | The [vehicle state](../reference/flight_modes.md#state): angular velocity, orientation, linear velocity, position. The orientation is a quaternion, or 3 Euler angles if `angle_representation="euler"`. |
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the previous agent step |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |
| Ball position | 3 | Relative to the vehicle, body frame, in m |
| Ball velocity | 3 | The ground velocity of the ball, body frame, in m/s |

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXBallInCupEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes page](../reference/flight_modes) gives the meaning of each flight mode.

```{pyflyt-flight-modes} PyFlyt.gymnasium_envs.QuadXBallInCupEnv
:modes: 0 -1
```

## Reward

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
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | No key of `info` changes. |
| The ball touches the vehicle from below. | Termination and failure. The reward of the agent step is `-100`. | `self_collision` |
| The ball touches the vehicle from above, and the two errors are less than their limits. | Truncation, not termination. The environment adds `+1000` to the reward. | `env_complete` |

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.QuadXBallInCupEnv
```

## Config

Each field of `QuadXBallInCupEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.QuadXBallInCupEnvConfig
```

## Notes

- On each `reset`, the vehicle starts at `(0, 0, 4)`. The ball hangs 0.5 m below the vehicle at a random angle.
- A fixed joint holds the cup on the vehicle. A point joint holds the string on the vehicle.
- Success is a truncation, not a termination. With a termination, the task needs a much larger reward at the end.
- The vehicle has its onboard camera only when the environment renders. The camera points down at the ball. The observation does not contain the image.
