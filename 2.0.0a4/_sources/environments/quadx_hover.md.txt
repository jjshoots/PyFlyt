# PyFlyt/QuadX-Hover-v5

The agent holds a quadrotor at the point `(0, 0, 1)`.
An episode ends with a truncation after `max_duration_seconds`: by default 10 s, that is 400 agent steps at 40 Hz.
A crash or an exit from the flight dome ends it earlier.

```{pyflyt-clip} quadx_hover
:alt: A quadrotor that stays near a point 1 m above the floor.

A scripted policy in `PyFlyt/QuadX-Hover-v5`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Environment class | `PyFlyt.gymnasium_envs.QuadXHoverEnv` |
| Config class | [`PyFlyt.gymnasium_envs.QuadXHoverEnvConfig`](#quadxhoverenvconfig) |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |

## Quick start

```python
import gymnasium

from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

config = QuadXHoverEnvConfig(sparse_reward=False)
env = gymnasium.make("PyFlyt/QuadX-Hover-v5", config=config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXHoverEnv
:kind: observation
```

The observation is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Attitude | 13, or 12 if `angle_representation="euler"` | The [vehicle state](../reference/flight_modes.md#state): angular velocity, orientation, linear velocity, position. The orientation is a quaternion, or 3 Euler angles if `angle_representation="euler"`. |
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the previous agent step |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |

The shape depends on the count of rotors. With `vehicle_pool=(HEX_X,)`, a hexarotor, the default observation has the shape `(23,)`.

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXHoverEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes page](../reference/flight_modes) gives the meaning of each flight mode.

```{pyflyt-flight-modes} PyFlyt.gymnasium_envs.QuadXHoverEnv
:modes: 0 -1 7
```

A different flight mode gives a different task. For example, in flight mode `7` the action is the target position.

## Reward

The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+1.0`
- `-` the distance to `(0, 0, 1)`, in m
- `-` the norm of the roll angle and the pitch angle, in rad
- `-0.01 *` the square of the yaw rate

If `sparse_reward=True`, the environment adds no term.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | No key of `info` changes. |

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.QuadXHoverEnv
:unset: env_complete
```

## Config

Each field of `QuadXHoverEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.QuadXHoverEnvConfig
```
