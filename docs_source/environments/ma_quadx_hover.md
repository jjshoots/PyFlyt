# MAQuadXHoverEnv

Each agent holds a quadrotor at the point where the quadrotor started.

```{pyflyt-clip} ma_quadx_hover
:alt: Four quadrotors that stay near four points 1 m above the floor.

A scripted policy in `MAQuadXHoverEnv` with 4 agents.
```

| Item | Value |
| --- | --- |
| API | PettingZoo parallel, 1 agent for each entry of `start_pos` (default 4) |
| Environment class | `PyFlyt.pz_envs.MAQuadXHoverEnv` |
| Config class | `PyFlyt.pz_envs.MAQuadXHoverEnvConfig` |
| Default vehicle | `QUADX_CF2X` |

## Quick start

```python
from PyFlyt.pz_envs import MAQuadXHoverEnv, MAQuadXHoverEnvConfig

config = MAQuadXHoverEnvConfig(sparse_reward=False)
env = MAQuadXHoverEnv(config)
observations, infos = env.reset(seed=0)

while env.agents:
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

The `config` argument is optional.
If you do not give it, the environment uses the default Config.
The only render mode is the PyBullet window: `render_mode` is `"human"` or `None`.
Any other value raises an error. Thus `env.render()` does not give frames.
A `reset` ignores option keys that it does not know.

## Config

```{pyflyt-config} PyFlyt.pz_envs.MAQuadXHoverEnvConfig
```

## Observation space

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXHoverEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXHoverEnv
:kind: observation
:config: {"angle_representation": "euler"}
```

The observation of an agent is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Auxiliary state | 4 | The throttle of each rotor |
| Previous action | 4 | The action of the agent in the previous agent step |
| Hover point | 3 | The start position of the agent, in the ground frame, in m |

## Action space

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXHoverEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
With the default `flight_mode=0`, the action is `vp, vq, vr, T`: angular velocities in rad/s, then thrust.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.
Each flight mode has its own finite bounds, the same as in the Gymnasium QuadX environments.
The [QuadX-Hover](quadx_hover) page gives the bounds of each flight mode.
A bound of a position or a height is `flight_dome_size`, in m.
A bound of a linear velocity is `max_setpoint_velocity`, in m/s.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 3 control steps.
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
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation of each agent. | none |

## Info keys

```{pyflyt-info} PyFlyt.pz_envs.MAQuadXHoverEnv
```

This environment does not set `env_complete`.

## Notes

- The agent names are `uav_0`, `uav_1`, and so on.
- The number of agents is the number of entries of `start_pos`. Give one entry of `start_orn` for each entry of `start_pos`.
- If an agent step ends in a failure of an agent, the reward of that agent is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms of that agent step, from each control step.
- The auxiliary state comes before the previous action. The Gymnasium environments use the opposite order.
- An agent leaves `env.agents` after its termination or its truncation. The episode ends when the list is empty.
- If the Config has a Randomizer, each agent gets a different sample of the vehicle.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- `env.aviary` is the Aviary of the current episode.
