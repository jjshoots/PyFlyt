# MAQuadXFormationEnv

```{pyflyt-unverified}
```

The quadrotors keep the shape of their spawn positions. The centre of the shape flies to a sequence of waypoints.

```{pyflyt-clip} ma_quadx_formation
:alt: Four quadrotors in a square that fly together.

A scripted policy in `MAQuadXFormationEnv` with 4 agents.
```

| Item | Value |
| --- | --- |
| API | PettingZoo parallel, 1 agent for each entry of `start_pos` (default 4, minimum 2) |
| PettingZoo name | `ma_quadx_formation_v0` |
| Environment class | `PyFlyt.pz_envs.MAQuadXFormationEnv` |
| Config class | `PyFlyt.pz_envs.MAQuadXFormationEnvConfig` |
| Default vehicle | `QUADX_CF2X` |
| Status | Unverified |

## Quick start

```python
import numpy as np

from PyFlyt.pz_envs import MAQuadXFormationEnv, MAQuadXFormationEnvConfig

config = MAQuadXFormationEnvConfig(flight_mode=7)  # x, y, yaw, z setpoints
env = MAQuadXFormationEnv(config)
observations, infos = env.reset(seed=0)
offsets = np.array(config.slot_offsets)

while env.agents:
    # a scripted policy: put each agent at its slot around the next waypoint
    target = env.waypoints.targets[0]
    actions = {}
    for agent in env.agents:
        slot = target + offsets[env.agent_name_mapping[agent]]
        actions[agent] = np.array([slot[0], slot[1], 0.0, slot[2]])
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

The `config` argument is optional.
If you do not give it, the environment uses the default Config.
The only render mode is the PyBullet window: `render_mode` is `"human"` or `None`.
Any other value raises an error. Thus `env.render()` does not give frames.
A `reset` ignores option keys that it does not know.

## Config

```{pyflyt-config} PyFlyt.pz_envs.MAQuadXFormationEnvConfig
```

- The shape of the formation is the spawn layout. No other field sets it.
- The slot of an agent is its spawn position minus the mean spawn position.
- The formation centre is the mean, over the live agents, of the position minus the slot.

The Config rejects these values:

- `start_pos` with less than 2 entries.
- `waypoints.use_yaw_targets=True`. The formation centre has no heading.
- `waypoint_dome_size + waypoints.min_height` plus the formation radius that is equal to `flight_dome_size` or more.
- `waypoints.min_height` plus the lowest slot offset in z that is less than 0.5 m.

## Observation space

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXFormationEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXFormationEnv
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
| Slot delta | 3 | From the agent to its slot, in the body frame, in m |
| Waypoint delta | 3 | From the formation centre to the next waypoint, in the body frame, in m |
| Teammates | 6 for each teammate | For each other agent, in id order: the relative position in m, then the relative velocity in m/s. Both are in the body frame. |

With the default Config, the size is 45. With Euler angles, the size is 44.

## Action space

```{pyflyt-space} PyFlyt.pz_envs.MAQuadXFormationEnv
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

The environment calculates the reward one time for each agent step, after the control steps.
The `MAQuadXHoverEnv` environment calculates its reward after each control step. This environment does not.

If `sparse_reward=False`, the reward of an agent is the sum of these terms:

- `progress_weight *` the decrease of the distance from the formation centre to the next waypoint, in m. Each agent gets the same value.
- `-slot_error_weight *` the distance from the agent to its slot, in m. Each agent gets its own value.
- `+waypoint_bonus` in the agent step where the formation centre comes nearer than `waypoints.goal_reach_distance` to the next waypoint. Each live agent gets the bonus.

If `sparse_reward=True`, the reward is only the waypoint bonus.
No term is positive in each agent step. Thus an agent that holds its position gets a reward of approximately 0.
If an agent step ends in a failure of an agent, the reward of that agent is exactly `-100`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| The quadrotor of the agent touches a body. | Termination and failure of that agent. Its reward for the agent step is `-100`. | `collision` |
| The quadrotor of the agent is more than `flight_dome_size` from the origin. | Termination and failure of that agent. Its reward for the agent step is `-100`. | `out_of_bounds` |
| The formation centre reaches the last waypoint. | Termination of each live agent. | `env_complete` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation of each agent. | none |

## Info keys

```{pyflyt-info} PyFlyt.pz_envs.MAQuadXFormationEnv
```

At `reset`, `slot_error` and `centre_distance` are `0.0`.

## Notes

- The agent names are `uav_0`, `uav_1`, and so on.
- The formation centre uses only the live agents. After a failure, the other agents continue in the same shape.
- After a failure, the environment measures the formation again. Thus the failure does not change the progress term.
- The vehicle of a failed agent stays in the observation of its teammates. Its body stays in the simulation.
- The Config does not reject two spawn positions that are near or equal.
- `env.waypoints.targets` holds the waypoints that the formation centre did not reach.
- The waypoint markers show only in the `"human"` render mode.
- If the Config has a Randomizer, each agent gets a different sample of the vehicle.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.

## Verification

This environment is unverified.
A scripted policy in flight mode 7 moves the commanded centre at 1.5 m/s. It completes the task in 5 of 5 seeds, in 316 to 546 agent steps.
In these episodes, no agent fails, and the largest slot error is 0.03 m. The return of each agent is 56 to 73.
If each agent holds its spawn position, the return is approximately `-1`. With random actions, the return is `-132` to `-141` in 3 seeds. No trained policy exists.
To verify the task, train one PPO policy for all agents for 20 million agent steps with the default Config and 3 seeds.
Evaluate each seed over 100 episodes. The check passes if 2 of 3 seeds pass all of these limits:

- The mean `num_targets_reached` is 3 or more.
- `env_complete` is `True` in 50 % of the episodes or more.
- The mean `slot_error` is 0.3 m or less.
- 10 % of the agents or less end with `collision` or `out_of_bounds`.
- The mean return of an agent is 30 or more.
