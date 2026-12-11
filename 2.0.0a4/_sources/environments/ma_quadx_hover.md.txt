# MAQuadXHoverEnv

Each agent holds a quadrotor at the point where the quadrotor started.

```{pyflyt-clip} ma_quadx_hover
:alt: Four quadrotors that stay near four points 1 m above the floor.

A scripted policy in `MAQuadXHoverEnv` with 4 agents.
```

| Item | Value |
| --- | --- |
| API | PettingZoo parallel, 1 agent for each entry of `start_pos` (default 4) |
| Environment class | `PyFlyt.pettingzoo_envs.MAQuadXHoverEnv` |
| Config class | [`PyFlyt.pettingzoo_envs.MAQuadXHoverEnvConfig`](#maquadxhoverenvconfig) |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |

## Quick start

```python
from PyFlyt.pettingzoo_envs import MAQuadXHoverEnv, MAQuadXHoverEnvConfig

config = MAQuadXHoverEnvConfig(sparse_reward=False)
env = MAQuadXHoverEnv(config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAQuadXHoverEnv
:kind: observation
```

The observation of an agent is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Attitude | 13, or 12 if `angle_representation="euler"` | The [vehicle state](../reference/flight_modes.md#state): angular velocity, orientation, linear velocity, position. The orientation is a quaternion, or 3 Euler angles if `angle_representation="euler"`. |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the agent in the previous agent step |
| Hover point | 3 | The start position of the agent, in the ground frame, in m |

## Action space

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAQuadXHoverEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes page](../reference/flight_modes) gives the meaning of each flight mode.

```{pyflyt-flight-modes} PyFlyt.pettingzoo_envs.MAQuadXHoverEnv
:modes: 0 -1 7
```

## Reward

The reward of each agent starts at `0` in each agent step.
After each control step, the environment adds the terms below for each agent.

If `sparse_reward=False`, the environment adds:

- `+1.0`
- `-` the distance to the hover point of the agent, in m
- `-0.1 *` the norm of the roll angle and the pitch angle, in rad

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| The quadrotor of the agent touches a body. | Termination and failure of that agent. Its reward for the agent step is `-100`. | `collision` |
| The quadrotor of the agent is more than `flight_dome_size` from the origin. | Termination and failure of that agent. Its reward for the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation of each agent. | No key of `info` changes. |

## Info keys

```{pyflyt-info} PyFlyt.pettingzoo_envs.MAQuadXHoverEnv
:unset: env_complete
```

## Config

Each field of `MAQuadXHoverEnvConfig` has a default.

```{pyflyt-config} PyFlyt.pettingzoo_envs.MAQuadXHoverEnvConfig
```

## Notes

- The agent names are `uav_0`, `uav_1`, and so on.
- The number of agents is the number of entries of `start_pos`. Give one entry of `start_orn` for each entry of `start_pos`.
- The auxiliary state comes before the previous action. The Gymnasium environments use the opposite order.
- An agent leaves `env.agents` after its termination or its truncation. The episode ends when the list is empty.
- If the Config has a Randomizer, each agent gets a different sample of the vehicle.
