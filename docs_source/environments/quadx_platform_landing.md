# PyFlyt/QuadX-Platform-Landing-v0

```{pyflyt-unverified}
```

The agent lands a quadrotor on a platform that moves.

```{pyflyt-clip} quadx_platform_landing
:alt: A quadrotor above a grey platform that moves.

A scripted policy in `PyFlyt/QuadX-Platform-Landing-v0`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/QuadX-Platform-Landing-v0` |
| Environment class | `PyFlyt.gymnasium_envs.QuadXPlatformLandingEnv` |
| Config class | [`PyFlyt.gymnasium_envs.QuadXPlatformLandingEnvConfig`](#quadxplatformlandingenvconfig) |
| Default vehicle | `QUADX_CF2X`, a quadrotor. Each multirotor preset works: set `vehicle_pool`, for example `vehicle_pool=(HEX_X,)`. |
| Status | Unverified |

## Quick start

```python
from PyFlyt.gymnasium_envs import QuadXPlatformLandingEnv, QuadXPlatformLandingEnvConfig

config = QuadXPlatformLandingEnvConfig()
env = QuadXPlatformLandingEnv(config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Config

Each field of `QuadXPlatformLandingEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.QuadXPlatformLandingEnvConfig
```

The `platform` field holds the platform and its motion:

```{pyflyt-config} PyFlyt.env_base.MovingPlatformHandlerConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXPlatformLandingEnv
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
| Previous action | 4, or 1 for each rotor in flight mode `-1` | The action of the previous agent step |
| Auxiliary state | 1 for each rotor, 4 for a quadrotor | The throttle of each rotor |
| Platform offset | 3 | The center of the platform top minus the position of the vehicle. Ground frame, in m. |
| Relative velocity | 3 | The velocity of the platform at the center of its top, minus the velocity of the vehicle. Ground frame, in m/s. |
| Platform normal | 3 | The unit normal of the platform top. Ground frame. |
| Platform contact | 1 | `1.0` if the vehicle touches the platform, `0.0` if not |

Only the last 4 values have bounds: `-1` to `1` for the normal, `0` to `1` for the contact.

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.QuadXPlatformLandingEnv
:kind: action
```

The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.

| `flight_mode` | Action | Low | High |
| --- | --- | --- | --- |
| `6` (default) | `vx, vy, vr, vz`: ground velocities in m/s, the yaw rate in rad/s, the vertical velocity in m/s | `-V, -V, -pi, -V` | `V, V, pi, V` |
| `0` | `vp, vq, vr, T`: body rates in rad/s, then the thrust command, a fraction of the full thrust | `-pi, -pi, -pi, 0` | `pi, pi, pi, 0.8` |

`V` is `max_setpoint_velocity`, in m/s. The default is `pi`.
The other QuadX flight modes also work.
The page of `PyFlyt/QuadX-Hover-v5` gives their bounds.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 4 control steps.
The reward of an agent step starts at `-0.1`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+ 10 *` the decrease of the distance to the center of the platform top, in m
- `- 0.02 *` the norm of the relative velocity, in m/s
- `- 0.01 *` the square of the yaw rate, in rad/s

In the 2 reward modes, the environment adds `landing_bonus` when the landing is complete.
The default `landing_bonus` is `100`.

The vehicle rests on the platform when all of these conditions are true:

- The vehicle touches the platform.
- The norm of the relative velocity is less than `max_settle_speed`.
- The angle between the up axis of the vehicle and the platform normal is less than `max_settle_tilt`.
- The position of the vehicle is above the top of the platform, and inside its `length` and its `width`.

The landing is complete when the vehicle rests on the platform for `settle_duration_seconds` without a stop.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The vehicle starts to touch the platform at a relative speed more than `max_touchdown_speed`. | Termination and failure. The reward of the agent step is `-100`. | `hard_landing` |
| The landing is complete. | Termination. The environment adds `landing_bonus` to the reward. | `env_complete` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | none |

The environment reads the relative speed of a touchdown from the control step before the contact.

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.QuadXPlatformLandingEnv
```

`platform_contact` is `True` while the vehicle touches the platform.

## Notes

- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- The platform motion is a sum of sine waves about `rest_position`. Each item of `oscillations` adds one sine wave on one axis.
- If `randomize_phase=True`, the environment samples a new phase for each sine wave at each `reset`.
- The platform has no mass. The environment moves it to its scripted pose and sets its velocity at each control step.
- The vehicle spawns at a random point in a box. The center of the box is `start_pos` and its half widths are `spawn_spread`.
- The Config rejects a spawn box that can touch the platform. It also rejects a spawn box or a platform motion that can go out of `flight_dome_size`.
- In flight mode `6`, a zero action does not hold the height. The vehicle goes down slowly.
- `env.unwrapped.platform` is the live platform of the current episode. `env.unwrapped.aviary` is the Aviary.

## Verification

This environment is unverified.
A scripted policy completes the landing in 100 of 100 episodes with the default Config, in 101 to 321 agent steps.
The scripted policy reads the platform state from the environment. It is not a trained policy.
A policy that samples random actions completes 0 of 100 episodes.
To verify it, train PPO for 5,000,000 agent steps with the default Config and 3 seeds.
The check passes if the landing is complete in 80 % or more of 100 evaluation episodes for each seed, with 10 % or less hard landings.

The test `test_scripted_lander_lands` in [`tests/test_moving_platform_landing.py`](https://github.com/jjshoots/PyFlyt/blob/v2/tests/test_moving_platform_landing.py) has the code of a scripted policy for this environment.
The test runs fewer episodes than the counts above.
