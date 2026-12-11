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
| Environment class | `PyFlyt.gymnasium_envs.MultirotorRotorFaultEnv` |
| Config class | [`PyFlyt.gymnasium_envs.MultirotorRotorFaultEnvConfig`](#multirotorrotorfaultenvconfig) |
| Default vehicle | `HEX_X` |
| Status | Unverified |

## Quick start

```python
from PyFlyt.env_base import RotorFaultSampler
from PyFlyt.gymnasium_envs import MultirotorRotorFaultEnv, MultirotorRotorFaultEnvConfig

config = MultirotorRotorFaultEnvConfig(
    faults=RotorFaultSampler(num_faults=1, onset_range=(1.0, 3.0))
)
env = MultirotorRotorFaultEnv(config)
observation, info = env.reset(seed=0)
print(info["fault_active"], info["num_faults_active"])
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.MultirotorRotorFaultEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gymnasium_envs.MultirotorRotorFaultEnv
:kind: observation
:config: {"observe_faults": false}
```

The observation is one vector with these parts, in this order.
`n` is the count of rotors: 6 for `HEX_X`, 8 for `OCT_X`.

| Part | Size | Content |
| --- | --- | --- |
| Attitude | 13, or 12 if `angle_representation="euler"` | The [vehicle state](../reference/flight_modes.md#state): angular velocity, orientation, linear velocity, position. The orientation is a quaternion, or 3 Euler angles if `angle_representation="euler"`. |
| Previous action | `n`, or 4 | The action of the previous agent step. Its size is `n` in flight mode `-1` and 4 in the other flight modes. |
| Auxiliary state | `n` | The throttle of each rotor |
| Fault flags | `n` | One value for each rotor: 1 if the onset of its rotor fault is in the past, else 0. Only if `observe_faults=True`. |

With the default Config, the observation has 31 values.
A fault flag becomes 1 when the simulation time passes the onset.
It can lead the physical fault by less than 1 physics step.

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.MultirotorRotorFaultEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes page](../reference/flight_modes) gives the meaning of each flight mode.

```{pyflyt-flight-modes} PyFlyt.gymnasium_envs.MultirotorRotorFaultEnv
:modes: -1 0
```

## Reward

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
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | No key of `info` changes. |
| The onset of a rotor fault is in the past. | The episode continues. The fault flag of that rotor becomes 1. | `fault_active`. `num_faults_active` counts the rotor faults. |

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.MultirotorRotorFaultEnv
:unset: env_complete
```

## Config

Each field of `MultirotorRotorFaultEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.MultirotorRotorFaultEnvConfig
```

The `faults` field is a `RotorFaultSampler`.
At each `reset`, `RotorFaultSampler` selects `num_faults` different rotors.
It gives each selected rotor one rotor fault.
The onset and the effectiveness of each rotor fault are uniform in their ranges.

```{pyflyt-config} PyFlyt.env_base.RotorFaultSampler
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
from PyFlyt.env_base import RotorFaultSampler
from PyFlyt.gymnasium_envs import MultirotorRotorFaultEnvConfig

specs = list(HEX_X.rotors.rotors)
specs[2] = specs[2].replace({"fault": RotorFaultSpec(onset=2.0, stuck_pwm=0.3)})
vehicle = HEX_X.replace({"rotors": HEX_X.rotors.replace({"rotors": tuple(specs)})})
config = MultirotorRotorFaultEnvConfig(
    vehicle_pool=(vehicle,), faults=RotorFaultSampler(num_faults=0)
)
```

## Notes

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

The repository does not contain the code of the scripted controller above.
