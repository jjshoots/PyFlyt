# PyFlyt/Multirotor-Rotor-Fault-v0

```{pyflyt-unverified}
```

The agent holds a hexarotor at its spawn point. One rotor stops at a random time.

```{pyflyt-clip} multirotor_rotor_fault
:alt: A hexarotor above the floor. One rotor stops during the clip.

The stock flight controller in `PyFlyt/Multirotor-Rotor-Fault-v0`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/Multirotor-Rotor-Fault-v0` |
| Environment class | `PyFlyt.gym_envs.MultirotorRotorFaultEnv` |
| Config class | `PyFlyt.gym_envs.MultirotorRotorFaultEnvConfig` |
| Default vehicle | `HEX_X` |
| Status | Unverified |

## Quick start

```python
from PyFlyt.gym_envs import (
    MultirotorRotorFaultEnv,
    MultirotorRotorFaultEnvConfig,
    RotorFaultSampler,
)

config = MultirotorRotorFaultEnvConfig(
    faults=RotorFaultSampler(num_faults=1, onset_range=(1.0, 3.0))
)
env = MultirotorRotorFaultEnv(config)
observation, info = env.reset(seed=0)

termination, truncation = False, False
while not (termination or truncation):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
print(info["fault_active"], info["num_faults_active"])
env.close()
```

The `config` argument is optional.
If you do not give it, the environment uses the default Config.

## Config

```{pyflyt-config} PyFlyt.gym_envs.MultirotorRotorFaultEnvConfig
```

The `faults` field is a `RotorFaultSampler`.
At each `reset`, `RotorFaultSampler` selects `num_faults` different rotors.
It gives each selected rotor one rotor fault.
The onset and the effectiveness of each rotor fault are uniform in their ranges.

```{pyflyt-config} PyFlyt.gym_envs.RotorFaultSampler
```

A rotor fault is a `RotorFaultSpec` on one rotor of the vehicle.
These are the three kinds of rotor fault:

| Kind | Fields of `RotorFaultSpec` |
| --- | --- |
| Full loss | `effectiveness=0` |
| Partial loss | `0 < effectiveness < 1` |
| Stuck motor | `stuck_pwm` has a value. Only a fixed schedule can make a stuck motor. |

To fly a fixed schedule, set `num_faults=0` and put the rotor fault on the vehicle in `vehicle_pool`:

```python
from PyFlyt.core.components import RotorFaultSpec
from PyFlyt.core.vehicles.presets import HEX_X
from PyFlyt.gym_envs import MultirotorRotorFaultEnvConfig, RotorFaultSampler

specs = list(HEX_X.rotors.rotors)
specs[2] = specs[2].replace({"fault": RotorFaultSpec(onset=2.0, stuck_pwm=0.3)})
vehicle = HEX_X.replace({"rotors": HEX_X.rotors.replace({"rotors": tuple(specs)})})
config = MultirotorRotorFaultEnvConfig(
    vehicle_pool=(vehicle,), faults=RotorFaultSampler(num_faults=0)
)
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.MultirotorRotorFaultEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.MultirotorRotorFaultEnv
:kind: observation
:config: {"observe_faults": false}
```

The observation is one vector with these parts, in this order.
`n` is the count of rotors: 6 for `HEX_X`, 8 for `OCT_X`.

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | `n`, or 4 | The action of the previous agent step. Its size is `n` in flight mode `-1` and 4 in the other flight modes. |
| Auxiliary state | `n` | The throttle of each rotor |
| Fault flags | `n` | One value for each rotor: 1 if the onset of its rotor fault is in the past, else 0. Only if `observe_faults=True`. |

With the default Config, the observation has 31 values.
A fault flag becomes 1 when the simulation time passes the onset.
It can lead the physical fault by less than 1 physics step.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.MultirotorRotorFaultEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `-1` (default) | The pwm of each of the `n` rotors | `0` for each rotor | `0.8` for each rotor |
| `0` | `vp, vq, vr, T`: angular velocities in rad/s, then thrust | `-pi, -pi, -pi, 0` | `pi, pi, pi, 0.8` |

Other flight modes use the bounds on the [QuadX hover](quadx_hover) page.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 3 control steps.
The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+1.0`
- `-` the distance to `start_pos`, in m
- `-` the norm of the roll angle and the pitch angle, in rad
- `-0.01 *` the square of the yaw rate

If `sparse_reward=True`, the environment adds no term.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | none |
| The onset of a rotor fault is in the past. | The episode continues. The fault flag of that rotor becomes 1. | `fault_active`. `num_faults_active` counts the rotor faults. |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.MultirotorRotorFaultEnv
```

This environment does not set `env_complete`.

## Notes

- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- The mixer and the flight controller do not see the rotor fault. They use the nominal geometry of the vehicle.
- The seed of `reset` sets the rotor fault schedule.
- `env.unwrapped.fault_onsets` gives the onset of each rotor fault of the current episode. A healthy rotor has the value `inf`.
- With `flight_mode=7`, the stock flight controller does not recover from a full loss. In 20 seeded episodes, it crashed 0.60 s to 0.65 s after the onset.

## Verification

This environment is unverified.
A scripted controller flew 20 seeded episodes (seeds 1000 to 1019) with the default Config.
The controller knows the geometry of the vehicle and reads the fault flags.
It had no failure in 20 of 20 episodes.
Its mean distance to `start_pos` in the last 2 s was less than 0.5 m in 12 of 20 episodes.
The same controller without the fault flags had a failure in 20 of 20 episodes, 1.25 s to 1.39 s after the onset.
No trained policy exists.
To verify the environment, train PPO for 10 million agent steps with the default Config and 5 seeds.
The check passes if, for 3 of the 5 seeds, at least 80 % of 100 evaluation episodes are a success.
A success is a truncation with a mean distance to `start_pos` of less than 0.5 m in the last 2 s.
