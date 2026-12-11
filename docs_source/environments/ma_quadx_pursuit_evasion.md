# MAQuadXPursuitEvasionEnv

```{pyflyt-unverified}
```

Pursuer quadrotors try to come near one evader quadrotor. The evader tries to stay away.

```{pyflyt-clip} ma_quadx_pursuit_evasion
:alt: Two quadrotors that fly toward a third quadrotor.

A scripted policy in `MAQuadXPursuitEvasionEnv` with 2 pursuers.
```

| Item | Value |
| --- | --- |
| API | PettingZoo parallel, `num_pursuers + 1` agents (default 3) |
| PettingZoo name | `ma_quadx_pursuit_evasion_v0` |
| Environment class | `PyFlyt.pettingzoo_envs.MAQuadXPursuitEvasionEnv` |
| Config class | [`PyFlyt.pettingzoo_envs.MAQuadXPursuitEvasionEnvConfig`](#maquadxpursuitevasionenvconfig) |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |
| Status | Unverified |

## Quick start

```python
from PyFlyt.pettingzoo_envs import MAQuadXPursuitEvasionEnv, MAQuadXPursuitEvasionEnvConfig

config = MAQuadXPursuitEvasionEnvConfig(num_pursuers=2)
env = MAQuadXPursuitEvasionEnv(config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Config

Each field of `MAQuadXPursuitEvasionEnvConfig` has a default.

```{pyflyt-config} PyFlyt.pettingzoo_envs.MAQuadXPursuitEvasionEnvConfig
```

## Observation space

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAQuadXPursuitEvasionEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAQuadXPursuitEvasionEnv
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
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the agent in the previous agent step |
| Role | 1 | `1` for the evader, `0` for a pursuer |
| Other agents | 7 for each other agent | See the next table |

The environment adds 7 values for each other agent, in the order of the agent names:

| Part | Size | Content |
| --- | --- | --- |
| Relative position | 3 | The position of the other agent minus the position of this agent. Ground frame, in m. |
| Relative velocity | 3 | The velocity of the other agent minus the velocity of this agent. Ground frame, in m/s. |
| In the game | 1 | `1` if the other agent is in the game, else `0` |

If the other agent is not in the game, its relative position and its relative velocity are zeros.
A pursuer always gets the evader in the first slot.
With the default Config, the observation has 35 values.

## Action space

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAQuadXPursuitEvasionEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
With the default `flight_mode=6`, the action is `vx, vy, vr, vz`: linear velocities in the ground frame, in m/s, and the yaw rate, in rad/s.
A bound of a linear velocity is `max_setpoint_velocity`, 2 m/s by default. The bound of the yaw rate is pi rad/s.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.
Each agent has the same action space. The pursuers and the evader have the same speed.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 3 control steps.
The environment computes the reward one time in each agent step, after the control steps.

For a pursuer, the reward of an agent step is the sum of these terms:

- `+capture_reward` (default `100`) if a capture occurs.
- If `sparse_reward=False`: `-distance_reward_weight * d / flight_dome_size`. `d` is the distance from the pursuer to the evader, in m.

For the evader, the reward of an agent step is the sum of these terms:

- `-capture_reward` if a capture occurs.
- If `sparse_reward=False`: `+distance_reward_weight * d / flight_dome_size`. `d` is the distance from the evader to the nearest pursuer in the game, in m.

If an agent step ends in a failure of an agent, the reward of that agent is exactly `-100`.

## Termination and truncation

The environment checks each event after each control step of the agent step.

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A pursuer in the game is nearer than `capture_radius` to the evader, and the evader is in the game. | Termination of each live agent. | `captured` |
| The quadrotor of the agent touches a body. | Termination and failure of that agent. Its reward for the agent step is `-100`. | `collision` |
| The quadrotor of the agent is more than `flight_dome_size` from the origin. | Termination and failure of that agent. Its reward for the agent step is `-100`. | `out_of_bounds` |
| The evader has a failure, in this agent step or before. | Termination of each live pursuer. The pursuers get no bonus. | `opponents_down` |
| Each pursuer has a failure. | Termination of the evader. The evader gets no bonus. | `opponents_down` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation of each live agent. | none |

## Info keys

```{pyflyt-info} PyFlyt.pettingzoo_envs.MAQuadXPursuitEvasionEnv
```

This environment does not set `env_complete`.
The `evader_distance` of a pursuer is its distance to the evader, in m.
The `evader_distance` of the evader is the distance to the nearest pursuer in the game, in m.

## Notes

- The agent `uav_0` is the evader. The agents `uav_1`, `uav_2`, and so on, are the pursuers.
- The environment samples the spawn poses. The Config has no `start_pos` or `start_orn` field. Use `pursuer_spawn_radius`, `evader_spawn_radius`, `spawn_min_height` and `spawn_max_height`.
- The pursuers start at equal intervals on a horizontal circle. The evader starts in a horizontal disc at the center.
- An agent is in the game if it is in `env.agents` and it has no failure.
- After a failure, the vehicle of the agent stays in the simulation. It gets a zero action. In `flight_mode=6`, a zero action holds the horizontal position, but the vehicle sinks slowly.
- The environment applies the failure penalty last. It replaces the other terms of that agent step.

## Verification

This environment is unverified.
A scripted check gives these results over seeds 0 to 19 with the default Config.
Two pursuers fly straight at an evader that holds its height.
They catch it in 20 of 20 episodes, in 77 to 94 agent steps.
An evader that flies a circle of radius 3.5 m at 2 m/s escapes 1 pursuer for 20 s in 15 of 20 episodes.
Against 2 pursuers, the same evader escapes in 2 of 20 episodes, is caught in 6 episodes, and 12 episodes end in a failure.
No trained policy exists.
To verify it, train the pursuers with shared-parameter PPO for 5 million agent steps against the circle evader, with 3 seeds.
The check passes if the capture rate over 100 evaluation episodes is 60% or more for each seed.
The capture rate must also be 20 points more than the rate of the scripted pursuers.

The test `test_scripted_pursuers_capture_a_hovering_evader` in [`tests/test_pursuit_evasion.py`](https://github.com/jjshoots/PyFlyt/blob/v2/tests/test_pursuit_evasion.py) has the code of a scripted policy for this environment.
The test runs fewer episodes than the counts above.
The repository does not contain the code of the circle evader above.
