# MARelayScoutEnv

```{pyflyt-unverified}
```

An airship relay and quadrotor scouts go to targets as one team.

```{pyflyt-clip} ma_relay_scout
:alt: An airship and two small quadrotors that fly to targets.

A scripted policy in `MARelayScoutEnv` with 3 agents.
```

| Item | Value |
| --- | --- |
| API | PettingZoo parallel, `1 + num_scouts` agents (default 3) |
| PettingZoo name | `ma_relay_scout_v0` |
| Environment class | `PyFlyt.pz_envs.MARelayScoutEnv` |
| Config class | `PyFlyt.pz_envs.MARelayScoutEnvConfig` |
| Default vehicles | `AIRSHIP_DEFAULT` (relay), `QUADX_CF2X` (scouts) |
| Status | Unverified |

## Quick start

```python
from PyFlyt.pz_envs import MARelayScoutEnv, MARelayScoutEnvConfig

config = MARelayScoutEnvConfig(num_scouts=2, num_targets=4)
env = MARelayScoutEnv(config)
observations, infos = env.reset(seed=0)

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

```{pyflyt-config} PyFlyt.pz_envs.MARelayScoutEnvConfig
```

## Observation space

The relay and the scouts have different observation spaces.

```{pyflyt-space} PyFlyt.pz_envs.MARelayScoutEnv
:kind: observation
:agent: uav_0
```

```{pyflyt-space} PyFlyt.pz_envs.MARelayScoutEnv
:kind: observation
:agent: uav_1
```

Each observation is one vector. Each relative position is in the ground frame, in m.
The observation of the relay, `uav_0`, has these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Auxiliary state | 6 | The throttle of each thruster, then 2 angles of each gimbal |
| Previous action | 3 | The action of the relay in the previous agent step |
| Scouts | `5 * num_scouts` | For each scout: its position minus the relay position (3), alive (1), linked (1) |
| Targets | `4 * num_targets` | For each target: the target minus the relay position (3), scored (1) |

The observation of a scout, `uav_1` and higher, has these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Auxiliary state | 4 | The throttle of each rotor |
| Previous action | 4 | The action of the scout in the previous agent step |
| Relay offset | 3 | The relay position minus the scout position |
| Relay velocity | 3 | The linear velocity of the relay, in the ground frame, in m/s |
| Linked | 1 | `1` if the scout is within `link_range` of the relay, else `0` |
| Other scouts | `4 * (num_scouts - 1)` | For each other scout: its position minus the scout position (3), alive (1) |
| Targets | `4 * num_targets` | For each target: the target minus the scout position (3), scored (1) |

## Action space

```{pyflyt-space} PyFlyt.pz_envs.MARelayScoutEnv
:kind: action
:agent: uav_0
```

```{pyflyt-space} PyFlyt.pz_envs.MARelayScoutEnv
:kind: action
:agent: uav_1
```

| Agent | Flight mode | Action | Low | High |
| --- | --- | --- | --- | --- |
| Relay `uav_0` | 0 | `forward, yaw, climb` | `-1` each | `1` each |
| Scout, `flight_mode=4` (default) | 4 | `u, v, vr, z` | `-v, -v, -pi, 0` | `v, v, pi, flight_dome_size` |
| Scout, other `flight_mode` | `flight_mode` | The setpoint of that flight mode | The QuadX bound | The QuadX bound |

In the table, `v` is `max_setpoint_velocity`, in m/s.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.
The [QuadX-Hover](quadx_hover) page gives the bounds of each QuadX flight mode.

## Reward

Each live agent gets the same team reward.
The environment calculates it one time, after the control steps of the agent step.

- `+100` for each target that the team scores in the agent step.
- If `sparse_reward=False`: `+` the change of the team potential in the agent step.

The team potential is `0` minus 2 sums, over the live scouts, in m:

- For each open target, the distance from the target to the nearest scout. An open target is a target that the team did not score.
- For each scout, the distance by which the scout is farther than `link_range` from the relay.

If the team scored all targets, the potential is `0`.
Over one episode, the potential terms add up to the last potential minus the first potential.
Thus an agent cannot get more reward from the potential term if it flies in a loop.
If the agent step ends in a failure of an agent, the reward of that agent is exactly `-100`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| The vehicle of the agent touches a body. | Termination and failure of that agent. Its reward for the agent step is `-100`. | `collision` |
| The vehicle of the agent is more than `flight_dome_size` from the origin. | Termination and failure of that agent. Its reward for the agent step is `-100`. | `out_of_bounds` |
| The relay has a failure. | Termination of each live scout. No penalty. | `team_lost` |
| Each live scout has a failure. | Termination of the relay. No penalty. | `team_lost` |
| The team scores each target. | Termination of each live agent. | `env_complete` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation of each live agent. | none |

The environment checks contacts, the flight dome and the links after each control step.

## Info keys

```{pyflyt-info} PyFlyt.pz_envs.MARelayScoutEnv
:agent: uav_1
```

`num_targets_reached` is the number of targets that the team scored.
`num_linked_scouts` is the number of live scouts within `link_range` of the relay.

## Notes

- The agent names are `uav_0`, `uav_1`, and so on. `uav_0` is the relay. The other agents are the scouts.
- A scout has a link if its distance to the relay is `link_range` or less. The distance is in 3 dimensions.
- A scout with a link scores a target if its distance to the target is `target_tolerance` or less.
- The targets are on a ring around the origin, from `target_min_radius` to `target_max_radius`, at `target_height`.
- Most targets are out of link range of the relay at the start. Thus the relay must fly to the targets.
- If a scout has a failure or leaves `env.agents`, it shows as zeros, with alive `0` and linked `0`.
- If the Config has a Randomizer, each scout gets a different sample of the vehicle. The relay always uses `relay_config`.
- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- A `reset` makes a new simulation and runs 10 control steps before the first observation. The team does not score a target that a scout touches in these steps.

## Verification

This environment is unverified.
To verify it, train independent PPO for 10 million agent steps with the default Config and 3 seeds.
Use one policy for the relay and one shared policy for the scouts.
The check passes if the mean `num_targets_reached` is 3.0 or more of 4 over 100 evaluation episodes for each seed.
The failure rate must also be 10 % or less.
A scripted team scores each target in 18 of 20 seeded episodes, in 23.7 s to 57.0 s, with no failure.
In the other 2 episodes, it scores 3 targets before the truncation at 60 s.
A random policy scores 0 targets in 20 episodes.
