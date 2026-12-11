# MAFixedwingDogfightEnv

Two teams of planes fight until the planes of one team have no health.

```{pyflyt-clip} ma_fixedwing_dogfight
:alt: Fixed-wing planes that fly above a checkered floor.

A scripted policy in `MAFixedwingDogfightEnv` with 2 planes in each team.
```

| Item | Value |
| --- | --- |
| API | PettingZoo parallel, `2 * team_size` agents (default 4) |
| Environment class | `PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnv` |
| Config class | [`PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnvConfig`](#mafixedwingdogfightenvconfig) |
| Default vehicle | `ACROWING` |

## Quick start

```python
from PyFlyt.pettingzoo_envs import MAFixedwingDogfightEnv, MAFixedwingDogfightEnvConfig

config = MAFixedwingDogfightEnvConfig(team_size=2)
env = MAFixedwingDogfightEnv(config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnv
:kind: observation
:config: {"flatten_observation": false}
```

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnv
:kind: observation
:config: {"assisted_flight": false}
```

If `flatten_observation=True`, the observation of an agent is one vector.
Its size is `23 + 14 * (2 * team_size - 1)` if `assisted_flight=True`.
The vector contains the `self` part, then one `others` row for each other plane.
The environment removes the row of a plane that has no health and does not move on the floor.
Then it adds zeros at the end of the vector to keep the size.

If `flatten_observation=False`, the observation is a dict with the entries `self` and `others`.

The `self` entry has these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 3 | Euler angles, in rad |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Auxiliary state | 6 | The actuation of the 5 surfaces, then the throttle of the motor |
| Health | 1 | From `1.0` down to `0.0` |
| Previous action | 4 or 6 | The action of the agent in the previous agent step. 6 values if `assisted_flight=False`. |

The `others` entry is an `(n, 14)` array.
It has one row for each other plane that is active.
A row has these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Of the other plane, in its body frame |
| Orientation | 3 | The Euler angles of the other plane minus those of the agent |
| Linear velocity | 3 | Relative to the agent, in the body frame of the agent |
| Position | 3 | Relative to the agent, in the body frame of the agent |
| Health | 1 | Of the other plane |
| Team | 1 | `1.0` if the other plane is in the team of the agent, `0.0` if not |

## Action space

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnv
:kind: action
```

```{pyflyt-space} PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnv
:kind: action
:config: {"assisted_flight": false}
```

With the default Config, the action is `roll, pitch, yaw, thrust`, the setpoint of [fixed-wing flight mode `0`](../reference/flight_modes.md#fixed-wing).
`roll`, `pitch` and `yaw` are surface commands, not angles or rates: `1` and `-1` give the full deflection of the surfaces of that axis.
If `assisted_flight=False`, the action is 1 command for each of the 6 actuators, the setpoint of flight mode `-1`. The surfaces come first and the motor comes last.
In the 2 cases, the environment maps the last value from `[-1, 1]` to the pwm of the motor, `[0, 1]`.
The environment does not clip the action. Keep each value in the action space: a surface or motor command outside `[-1, 1]` raises an `AssertionError`.

## Reward

After each control step, the environment adds the terms below to the reward of each agent.
An opponent is a plane of the other team.
A plane is in range of the agent if its distance is less than `lethal_distance`.
A plane is ahead of the agent if its angle from the forward axis is less than 90 degrees.
The agent hits an opponent that is in range and at an angle less than `lethal_angle_radians`.

In the 2 reward modes:

- `+20` for each opponent that the agent hits
- `- 20 * (1 - aggressiveness)` for each opponent that hits the agent
- `+ cooperativeness *` the number of hits of the team of the agent

If `sparse_reward=False`, the environment also adds:

- `+ 4 *` the decrease of the distance to each opponent that is ahead and not in range, in m
- `+ 30 *` the decrease of the angle to each opponent in range, in rad. An increase has the weight `aggressiveness`.
- `+ 3 / (angle + 0.1)` for each opponent that is ahead and in range
- `- 3 * (1 - aggressiveness) / (angle + 0.1)` for each opponent that has the agent ahead and in range
- `+ tanh(0.1 * height - 1)`
- `- tanh(0.0025 * d - 1)`. The `d` is the distance from the origin, in m.
- `- 10 * (5 - d)` for each plane at a distance `d` of less than 5 m

Then the environment applies these overrides, in this order.
An override replaces the reward that the agent has in this agent step.

1. `+300` if the agent has the winner mark.
2. `-1000` if the plane touches a body or is more than `flight_dome_size` from the origin. This is a failure.

The environment applies the failure penalty of `-1000` last, at the end of the agent step.
It replaces each other term of that agent step, also the `+300` of a win.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| The health of the plane is `0.001` or less. | Termination of that agent. | `dead` |
| The plane touches a body. | Termination and failure of that agent. Its reward for the agent step is `-1000`. Its health becomes `0`. | `collision` |
| The plane is more than `flight_dome_size` from the origin. | Termination and failure of that agent. Its reward for the agent step is `-1000`. Its health becomes `0`. | `out_of_bounds` |
| The agent gets the winner mark. | Termination of that agent. Its reward becomes `300`, if the agent step has no failure of that agent. | `team_win` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation of each agent. | No key of `info` changes. |

Each agent of a team gets the winner mark when all the opponents have no health.
At least one plane of the team of the agent must have health.

## Info keys

```{pyflyt-info} PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnv
:unset: env_complete
```

## Config

Each field of `MAFixedwingDogfightEnvConfig` has a default.

```{pyflyt-config} PyFlyt.pettingzoo_envs.MAFixedwingDogfightEnvConfig
```

## Notes

- The agent names are `uav_0`, `uav_1`, and so on. The first `team_size` agents are one team.
- Each plane starts with a health of `1.0`. Each hit in a control step removes `damage_per_hit`.
- A plane does not hit a plane of its team.
- The field `angle_representation` must stay `"euler"`. The Config rejects `"quaternion"`.
- The `self` position is the centre of the body, 0.35 m behind the nose.
- An agent leaves `env.agents` after its termination or its truncation. The episode ends when the list is empty.
- If the Config has a Randomizer, each agent gets a different sample of the vehicle.

At each `reset`, the environment samples the start of each plane:

- The planes are on a circle at equal angles. The nose of each plane points away from the centre.
- The environment adds a random yaw of 0 to 22.5 degrees to each plane.
- The radius is between `spawn_min_radius` and `spawn_max_radius`.
- The height is between `spawn_min_height` and `spawn_max_height`.
- The start velocity is 20 m/s forward.
