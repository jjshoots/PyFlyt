# PyFlyt/QuadX-Pole-Balance-v5

The agent holds a quadrotor at the point `(0, 0, 1)` and keeps a free pole upright on top of it.

```{pyflyt-clip} quadx_pole_balance
:alt: A quadrotor that balances a thin vertical pole above the floor.

A scripted policy in `PyFlyt/QuadX-Pole-Balance-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gymnasium_envs.QuadXPoleBalanceEnv` |
| Config class | [`PyFlyt.gymnasium_envs.QuadXPoleBalanceEnvConfig`](#quadxpolebalanceenvconfig) |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |

## Quick start

```python
import gymnasium

from PyFlyt.gymnasium_envs import QuadXPoleBalanceEnvConfig

config = QuadXPoleBalanceEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Pole-Balance-v5", config=config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXPoleBalanceEnv
:kind: observation
```

The observation is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Attitude | 13, or 12 if `angle_representation="euler"` | The [vehicle state](../reference/flight_modes.md#state): angular velocity, orientation, linear velocity, position. The orientation is a quaternion, or 3 Euler angles if `angle_representation="euler"`. |
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the previous agent step |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |
| Pole top position | 3 | Relative to the vehicle, body frame, in m |
| Pole bottom position | 3 | Relative to the vehicle, body frame, in m |
| Pole top velocity | 3 | Relative to the vehicle, body frame, in m/s |
| Pole bottom velocity | 3 | Relative to the vehicle, body frame, in m/s |

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXPoleBalanceEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes page](../reference/flight_modes) gives the meaning of each flight mode.

```{pyflyt-flight-modes} PyFlyt.gymnasium_envs.QuadXPoleBalanceEnv
:modes: -1 0
```

The default is flight mode `-1` because a flight controller adds too much delay for this task.

## Reward

The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+1.0`
- `-` the distance to `(0, 0, 1)`, in m
- `-` the norm of the roll angle and the pitch angle, in rad
- `-` the lean of the pole
- `-0.01 *` the square of the yaw rate

If `sparse_reward=True`, the environment adds no term.

The lean of the pole is the horizontal distance between the top and the bottom of the pole, in m.
If the top is below the bottom, the lean is `1.0`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. The pole is also a body. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | No key of `info` changes. |

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.QuadXPoleBalanceEnv
:unset: env_complete
```

## Config

Each field of `QuadXPoleBalanceEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.QuadXPoleBalanceEnvConfig
```

## Notes

- On each `reset`, the environment puts the base of the pole at `(0, 0, 1.55)`, above the vehicle. No joint holds the pole on the vehicle.
- The default `camera` is 3 m behind the vehicle, thus the frames of `env.render()` show the pole.
