# PyFlyt/Airship-Station-Keeping-v0

```{pyflyt-unverified}
```

The agent holds an airship near a fixed point in a gusty wind.

```{pyflyt-clip} airship_station_keeping
:alt: An airship that turns into the wind and stays near a point 5 m above the floor.

A scripted policy in `PyFlyt/Airship-Station-Keeping-v0`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/Airship-Station-Keeping-v0` |
| Environment class | `PyFlyt.gym_envs.AirshipStationKeepingEnv` |
| Config class | `PyFlyt.gym_envs.AirshipStationKeepingEnvConfig` |
| Default vehicle | `AIRSHIP_DEFAULT` |
| Status | Unverified |

## Quick start

```python
from PyFlyt.core.wind import GustWindConfig
from PyFlyt.gym_envs import AirshipStationKeepingEnv, AirshipStationKeepingEnvConfig

wind = GustWindConfig(mean_velocity=(2.0, 0.0, 0.0), intensity=(0.5, 0.5, 0.1))
config = AirshipStationKeepingEnvConfig(wind=wind)
env = AirshipStationKeepingEnv(config)
observation, info = env.reset(seed=0)

termination, truncation = False, False
while not (termination or truncation):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
print(info["time_on_station"])
env.close()
```

The `config` argument is optional.
If you do not give it, the environment uses the default Config.
Give `render_mode="rgb_array"` to get frames from `env.render()`.

## Config

```{pyflyt-config} PyFlyt.gym_envs.AirshipStationKeepingEnvConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.AirshipStationKeepingEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.AirshipStationKeepingEnv
:kind: observation
:config: {"angle_representation": "euler"}
```

The observation is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | 3 or 4 | The action of the previous agent step: 3 values in flight mode `0`, 4 values in flight mode `-1` |
| Auxiliary state | 6 | The throttle of each of the 2 thrusters, then the 2 axis states of each of the 2 gimbals |
| Station delta | 3 | `station_pos` minus the position, body frame, in m |
| Heading error | 2 | Only if `station_yaw` is not `None`: the sine and the cosine of `station_yaw` minus the yaw |

The linear velocity is in the body frame, not in the ground frame.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.AirshipStationKeepingEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `0` (default) | `forward, yaw, climb`: the common thrust, the difference of the 2 thrusts, the tilt of the 2 thrusters | `-1, -1, -1` | `1, 1, 1` |
| `-1` | The pwm of each of the 2 thrusters, then the tilt of each of the 2 gimbals | `-1, -1, -1, -1` | `1, 1, 1, 1` |
| A mode of a mode controller | The setpoint of that mode controller | Its `setpoint_bounds()` | Its `setpoint_bounds()` |

A negative `forward` value gives reverse thrust.
A `climb` value of `1` or `-1` tilts the thrusters by 60 degrees.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 4 control steps.
The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

- `+1.0` if the airship is on station. "On station" is a distance to `station_pos` of `station_tolerance` or less. If `station_yaw` is not `None`, the heading error must also be `heading_tolerance` or less.
- If `sparse_reward=False`: `-` the distance to `station_pos` divided by `max_station_distance`.
- If `sparse_reward=False` and `station_yaw` is not `None`: `-` the absolute heading error divided by `pi`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the airship. The floor is a body. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The airship is more than `max_station_distance` from `station_pos`. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation. | none |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.AirshipStationKeepingEnv
```

This environment does not set `env_complete`.
The value of `time_on_station` at the end of an episode is the main measure of the task.

## Notes

- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- The airship cannot move sideways. To stay on station in a wind, it must turn its nose into the wind.
- If you set `station_yaw`, a crosswind can make the task impossible.
- The spawn position is `start_pos` plus a random offset in the box `spawn_offset`. The spawn yaw is random in `spawn_yaw_range`.
- The wind field uses the random generator of the environment. Thus one seed gives the same gusts each time.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- `env.unwrapped.aviary` is the Aviary of the current episode.

## Verification

This environment is unverified.
A scripted controller holds the station in 10 of 10 seeds with the default Config.
In each of these episodes, it does not fail, and `time_on_station` is 48 s to 58 s of 60 s.
A zero action and a random action fail in 10 of 10 seeds within 23 s.
To verify the task, train PPO for 5,000,000 agent steps with the default Config and 3 seeds.
The check passes if, for each seed, 2 or fewer of 20 evaluation episodes fail and the mean `time_on_station` is 40 s or more.
