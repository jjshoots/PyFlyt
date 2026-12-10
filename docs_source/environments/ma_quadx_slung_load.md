# MAQuadXSlungLoadEnv

```{pyflyt-unverified}
```

A team of quadrotors carries one payload on tethers to a goal.

```{pyflyt-clip} ma_quadx_slung_load
:alt: Two quadrotors that carry a red ball on two ropes to a green sphere.

A scripted policy in `MAQuadXSlungLoadEnv` with 2 agents.
```

| Item | Value |
| --- | --- |
| API | PettingZoo parallel, 1 agent for each entry of `start_pos` (default 2) |
| PettingZoo name | `ma_quadx_slung_load_v0` |
| Environment class | `PyFlyt.pz_envs.MAQuadXSlungLoadEnv` |
| Config class | `PyFlyt.pz_envs.MAQuadXSlungLoadEnvConfig` |
| Default vehicle | `QUADX_CF2X` |
| Status | Unverified |

## Quick start

```python
from PyFlyt.pz_envs import MAQuadXSlungLoadEnv, MAQuadXSlungLoadEnvConfig

config = MAQuadXSlungLoadEnvConfig(payload_mass=0.01)
env = MAQuadXSlungLoadEnv(config)
observations, infos = env.reset(seed=0, options={"goal": (1.5, 0.0, 1.0)})

while env.agents:
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

The `config` argument is optional.
If you do not give it, the environment uses the default Config.
The only render mode is the PyBullet window: `render_mode` is `"human"` or `None`.
A `reset` ignores option keys that it does not know.

## Config

```{pyflyt-config} PyFlyt.pz_envs.MAQuadXSlungLoadEnvConfig
```

The `tether` field is a `TetherHandlerConfig`.
It sets the length, the mass and the two attachment points of each rope.

## Observation space

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXSlungLoadEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXSlungLoadEnv
:kind: observation
:config: {"angle_representation": "quaternion"}
```

The observation of an agent is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 3 or 4 | Euler angles. Quaternion if `angle_representation="quaternion"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Auxiliary state | 4 | The throttle of each rotor |
| Previous action | 4 | The action of the agent in the previous agent step |
| Payload position | 3 | The payload position minus the vehicle position, ground frame, in m |
| Payload velocity | 3 | Ground frame, in m/s |
| Goal | 3 | The goal minus the payload position, ground frame, in m |
| Other vehicles | 6 for each other vehicle | The position relative to this vehicle, then the velocity, ground frame |

The other vehicles of agent `i` come in the order `i + 1`, `i + 2`, and so on, modulo the number of agents.

## Action space

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXSlungLoadEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
With the default `flight_mode=6`, the action is `vx, vy, vr, vz`: ground frame velocities in m/s, and a yaw rate in rad/s.
A bound of a linear velocity is `max_setpoint_velocity`, in m/s.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

## Reward

The environment computes the reward one time in each agent step, after the last control step.
Each agent gets the same reward.
The reward of an agent step is the sum of the terms below.

- If `sparse_reward=False`: `10 *` the decrease of the distance from the payload to the goal in the agent step, in m.
- `+100` when the payload reaches the goal.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A vehicle touches a body in the agent step: the floor, another vehicle or the payload. | Termination and failure of each agent. The reward of the agent step is `-100`. | `collision` |
| The payload touches the floor in the agent step. | Termination and failure of each agent. The reward of the agent step is `-100`. | `payload_collision` |
| A vehicle is more than `flight_dome_size` from the origin in the agent step. | Termination and failure of each agent. The reward of the agent step is `-100`. | `out_of_bounds` |
| The payload is less than `goal_reach_distance` from the goal and slower than `goal_reach_speed`, with no failure. | Termination of each agent. The environment adds `+100`. | `env_complete` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation of each agent. | none |

## Info keys

```{pyflyt-info} PyFlyt.pz_envs.MAQuadXSlungLoadEnv
```

Each agent has the same values.
The value of `distance_to_goal` is the distance from the payload to the goal, in m.

## Notes

- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- A failure of one vehicle ends the episode of the team. A failure has priority over the goal.
- The environment keeps a contact from each control step of the agent step.
- A rope becomes slack when its ends come closer than `tether.length`. A rope does not stretch more than `tether.length`.
- The environment draws each rope with its full length. A slack rope thus looks too long.
- The payload starts below the centroid of `start_pos`, at the lowest point that each rope reaches.
- The environment samples the goal from the horizontal distance range and the height range of the Config.
- The reset option `goal` sets the goal of the episode, in the ground frame, in m.
- In flight mode 6 with a zero setpoint, a vehicle with the payload goes down at approximately 0.1 m/s.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.

## Verification

This environment is unverified.
A scripted policy completes the task in 100 of 100 episodes (seeds 1000 to 1099), in 2.15 s to 2.85 s.
A random policy completes the task in 1 of the same 100 episodes.
To verify it, train parameter-shared PPO for 5000000 agent steps with the default Config and 3 seeds.
Evaluate each seed over 100 episodes.
The check passes if 2 of the 3 seeds have a success rate of 0.8 or more and a failure rate of 0.1 or less.
