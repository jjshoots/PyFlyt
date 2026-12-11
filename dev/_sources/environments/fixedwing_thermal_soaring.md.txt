# PyFlyt/Fixedwing-Thermal-Soaring-v0

```{pyflyt-unverified}
```

The agent flies a glider that has no motor. It must find thermals and climb in them to stay in the air.
A thermal is a column of rising air. The updraft is the vertical speed of that air.
The observation gives the updraft at the glider and at 2 updraft probes.
A probe is a point at `updraft_probe_offset` to the left or to the right of the glider. It is not a physical sensor.

```{pyflyt-clip} fixedwing_thermal_soaring
:alt: A glider with blue wing tips in a banked turn.

A scripted turn in `PyFlyt/Fixedwing-Thermal-Soaring-v0`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/Fixedwing-Thermal-Soaring-v0` |
| Environment class | `PyFlyt.gymnasium_envs.FixedwingThermalSoaringEnv` |
| Config class | [`PyFlyt.gymnasium_envs.FixedwingThermalSoaringEnvConfig`](#fixedwingthermalsoaringenvconfig) |
| Default vehicle | `GLIDER` |
| Status | Unverified |

## Quick start

```python
from PyFlyt.gymnasium_envs import FixedwingThermalSoaringEnv, FixedwingThermalSoaringEnvConfig

config = FixedwingThermalSoaringEnvConfig(updraft_probe_offset=5.0)
env = FixedwingThermalSoaringEnv(config)
env.close()
```

A full episode is 3600 agent steps.
The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Config

Each field of `FixedwingThermalSoaringEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.FixedwingThermalSoaringEnvConfig
```

The thermals are the wind field of the episode. Their Config is a `ThermalWindConfig`:

```{pyflyt-config} PyFlyt.core.wind.ThermalWindConfig
```

Each thermal is a `ThermalSpec`:

```{pyflyt-config} PyFlyt.core.wind.ThermalSpec
```

The default `wind_randomizer` is a Randomizer of 3 thermals.
At each `reset`, it samples a new centre, radius and core updraft for each thermal.
The centres are in a square of 400 m by 400 m about the origin, not in a disk.
The radius is from 60 m to 100 m. The core updraft is from 4 m/s to 6 m/s.
To use the same thermals in each episode, set `wind` to a `ThermalWindConfig` and set `wind_randomizer` to `None`.

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.FixedwingThermalSoaringEnv
:kind: observation
```

With `angle_representation="euler"`, the orientation has 3 Euler angles in place of the 4 values of the quaternion: 1 value less.

The observation is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | 3 | The action of the previous agent step |
| Auxiliary state | 5 | The actuation of the 5 surfaces |
| Updraft | 3 | At the glider, at the left probe, at the right probe, in m/s. Up is positive. |

The 5 surfaces are: left aileron, right aileron, horizontal tail, vertical tail, main wing.
The left probe and the right probe are `updraft_probe_offset` to the left and to the right of the glider.
The probes are horizontal. They turn with the heading of the glider, but not with its bank.

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.FixedwingThermalSoaringEnv
:kind: action
```

The action is `roll, pitch, yaw`.
The environment sets the thrust to `0`. Then it gives the 4 values to the vehicle as the setpoint of flight mode `0`.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 4 control steps.
The reward of an agent step starts at `0`.
After each control step, the environment adds the change of the energy height `E`, in m:

- `E = z + |v|^2 / (2 * 9.81)`. The `z` is the altitude, in m. The `v` is the linear velocity, in m/s.

The sum of these terms over an episode is `E` at the end minus `E` at the start.
This environment has no sparse reward mode.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches a different body. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The glider is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The altitude of the glider is less than `floor_height`. | Termination and failure. The reward of the agent step is `-100`. | `ground_strike` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | `env_complete`, if `altitude_gain` is `0` or more |

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.FixedwingThermalSoaringEnv
```

The key `ground_strike` becomes `True` when the altitude is less than `floor_height`.
The key `altitude_gain` is a float. It is the altitude now minus the altitude at the start of the episode, in m.
The key `env_complete` becomes `True` only at truncation, and only if `altitude_gain` is `0` or more.

## Notes

- The environment applies the failure penalty last. It replaces the energy terms of that agent step.
- A thermal with the centre `c`, the radius `R` and the core updraft `W` gives the updraft `W * (1 - x) * exp(-x)`, with `x = r^2 / R^2`. The `r` is the horizontal distance from `c`.
- The updraft is `W` at the centre and `0` at the distance `R`. Outside `R`, the air goes down. The largest downdraft is `0.135 * W`, at the distance `1.41 * R`.
- The updraft of a thermal, added over the full floor, is `0`. Thus the thermals add no net lift.
- The updrafts of the thermals add. Each updraft becomes `0` at `ceiling`, along a straight line over `fade_depth` below it. Thus `ceiling` limits the altitude.
- The glider starts at `start_pos`, 100 m above the floor. Its start velocity is 15 m/s forward.
- If you change the yaw of `start_orn`, also change `starting_velocity` of the vehicle. The start velocity is in the ground frame.
- In still air, the glider touches the floor after about 53 s.
- The probes are not physical sensors. The offset of 5 m gives a clear difference between the left updraft and the right updraft.
- The reward has no step cost. With a step cost, an early crash will give more reward than a long glide.
- The Config rejects a vehicle with rotors, a `flight_mode` other than `0`, and a wind field that is not a `ThermalWindConfig`.
- The Config does not check a sampled radius. If a rule of the Randomizer gives a radius of `0` or less, the `reset` fails.
- The floor check uses `floor_height`, because a fast glider can go through the floor with no contact.

## Verification

This environment is unverified.
To verify it, train SAC or PPO for 5,000,000 agent steps or less with the default Config and 3 seeds.
Evaluate each seed on the reset seeds `0` to `99`.
A seed passes if `env_complete` is `True` in 50 % of the episodes or more.
It must also have a mean `altitude_gain` of `0` m or more.
The check must pass for 2 of the 3 seeds.
A scripted policy flies a circle with a bank of 0.5 rad from the start. It completes 7 of 100 episodes, with a mean `altitude_gain` of -85 m.
A scripted policy flies straight at the minimum sink. It completes 0 of 100 episodes: it goes out of the flight dome after about 38 s.
In a thermal at a known place, the circle policy climbs 39 m in 60 s. No trained policy exists.

The test `test_scripted_circling_climbs_in_a_thermal` in [`tests/test_thermal_soaring.py`](https://github.com/jjshoots/PyFlyt/blob/v2/tests/test_thermal_soaring.py) has the code of a scripted policy for this environment.
The test runs fewer episodes than the counts above.
