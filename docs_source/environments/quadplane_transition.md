# PyFlyt/Quadplane-Transition-v0

```{pyflyt-unverified}
```

The agent flies a quadplane from a landing pad, through 2 waypoints in wing-borne flight, and back to the pad.

```{pyflyt-clip} quadplane
:alt: A quadplane that hovers on its lift rotors.

The quadplane vehicle of this environment, in a hover. A scripted flight in the preset scene.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/Quadplane-Transition-v0` |
| Environment class | `PyFlyt.gym_envs.QuadplaneTransitionEnv` |
| Config class | `PyFlyt.gym_envs.QuadplaneTransitionEnvConfig` |
| Default vehicle | `QUADPLANE_DEFAULT` |
| Status | Unverified |

## Quick start

```python
from PyFlyt.gym_envs import QuadplaneTransitionEnv, QuadplaneTransitionEnvConfig

config = QuadplaneTransitionEnvConfig(sparse_reward=False)
env = QuadplaneTransitionEnv(config)
observation, info = env.reset(seed=0)

for _ in range(100):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
    if termination or truncation:
        break
env.close()
```

The loop stops after 100 agent steps. A full episode has 4500 agent steps.
The `config` argument is optional.
If you do not give it, the environment uses the default Config.
Give `render_mode="rgb_array"` to get frames from `env.render()`.

## Config

```{pyflyt-config} PyFlyt.gym_envs.QuadplaneTransitionEnvConfig
```

The `waypoints` field is a `WaypointHandlerConfig`:

```{pyflyt-config} PyFlyt.gym_envs.WaypointHandlerConfig
```

## Observation space

```{pyflyt-space} PyFlyt.gym_envs.QuadplaneTransitionEnv
:kind: observation
```

```{pyflyt-space} PyFlyt.gym_envs.QuadplaneTransitionEnv
:kind: observation
:config: {"angle_representation": "euler"}
```

The `attitude` entry is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| Angular velocity | 3 | Body frame, in rad/s |
| Orientation | 4 or 3 | Quaternion. Euler angles if `angle_representation="euler"`. |
| Linear velocity | 3 | Body frame, in m/s |
| Position | 3 | Ground frame, in m |
| Previous action | 10 | The action of the previous agent step |
| Auxiliary state | 10 | The throttle of the 4 lift rotors and of the cruise rotor, then the actuation of the 5 surfaces |

The `target_deltas` entry is an `(n, 3)` array.
It has one row for each waypoint that the vehicle did not reach, the next waypoint first.
A row is the vector from the vehicle to the waypoint, in the body frame.
The array becomes shorter when the vehicle reaches a waypoint.
If the vehicle reached each waypoint, the array has 0 rows. Then the vehicle must land on the pad.

## Action space

```{pyflyt-space} PyFlyt.gym_envs.QuadplaneTransitionEnv
:kind: action
```

| Index | Actuator | Bounds |
| --- | --- | --- |
| 0 to 3 | The pwm of the 4 lift rotors | `[0, 1]` |
| 4 | The pwm of the cruise rotor. Its thrust is along the body y axis. | `[0, 1]` |
| 5 | The main wing | `[-1, 1]` |
| 6 | The horizontal tail. A positive value moves the nose down. | `[-1, 1]` |
| 7 | The vertical tail | `[-1, 1]` |
| 8 | The left aileron | `[-1, 1]` |
| 9 | The right aileron | `[-1, 1]` |

The environment gives the 10 values to the vehicle as the setpoint of flight mode `-1`.
The [flight modes](../reference/flight_modes) page gives the meaning of each flight mode.
The main wing has a deflection limit of 0 degrees. Its value has no effect.

## Reward

One agent step contains `control_hz / agent_hz` control steps.
With the default Config, that is 4 control steps.
The reward of an agent step starts at `-0.01`.
After each control step, the environment adds the terms below.

If `sparse_reward=False`:

- `+` the decrease of the distance to the goal, in m. The goal is the next waypoint. After the last waypoint, the goal is the origin, on the pad.
- `+ 10 *` the increase of `clip(forward speed / cruise_speed, 0, 1)`. The environment adds this term only while a waypoint is left. The forward speed is along the thrust axis of the cruise rotor, in m/s.

If `sparse_reward=True`, the environment adds no term.

The vehicle is in wing-borne flight when these 2 conditions are true:

- The forward speed is `cruise_speed` or more.
- The command of each lift rotor is `cruise_lift_limit` or less.

In the 2 reward modes, the reward of the control step becomes `100` when the vehicle reaches a waypoint in wing-borne flight.
The vehicle reaches a waypoint when the distance to the waypoint is less than `goal_reach_distance`.
After the last waypoint, a soft contact with the pad sets the reward of the control step to `100`.

## Termination and truncation

| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| The vehicle touches the floor or the pad. Its speed at the control step before is more than `max_touchdown_speed`, or its tilt is more than `max_touchdown_tilt`. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The vehicle is more than `flight_dome_size` from the origin. | Termination and failure. The reward of the agent step is `-100`. | `out_of_bounds` |
| The vehicle reached each waypoint. Then it touches the pad, and the contact is not a failure. | Termination. The reward of the control step becomes `100`. | `env_complete` |
| The count of agent steps is more than `max_duration_seconds * agent_hz`. | Truncation. | none |

## Info keys

```{pyflyt-info} PyFlyt.gym_envs.QuadplaneTransitionEnv
```

The key `num_targets_reached` is an integer. It counts the waypoints that the vehicle reached in the episode.
The key `wing_borne` is `True` if the vehicle was in wing-borne flight at the last control step.
The key `transitioned` is `True` if the vehicle was in wing-borne flight one time or more in the episode.

## Notes

- A failure is a termination because of a crash or a limit. The reward of that agent step is exactly the failure penalty, `-100`.
- The environment applies the failure penalty last. It replaces the dense terms and each bonus of that agent step.
- The reward of `100` for a waypoint or for the landing replaces all other terms of that control step, but not a failure penalty.
- The vehicle starts at rest on the landing pad, at `start_pos`.
- A soft contact before the last waypoint is not a failure and not a success.
- The tilt is the angle between the body z axis and the ground frame z axis, in rad.
- The pad has a radius of 2 m. Its top is 5 mm above the floor.
- The default `world_scale` is 2. The floor then covers the dome of 150 m.
- The Config rejects `waypoints.use_yaw_targets=True`. This environment does not observe yaw targets.
- A contact with a waypoint marker has no effect. The markers exist only when the environment renders.
- `FlattenWaypointEnv` in `PyFlyt.gym_envs` changes the observation into one vector of fixed size.
- A `reset` makes a new simulation and runs 10 control steps before the first observation.
- `env.unwrapped.aviary` is the Aviary of the current episode.

## Verification

This environment is unverified.
A scripted controller completed the task in 2 of 10 seeded episodes. It flew in wing-borne flight in 10 of 10 episodes. No trained policy exists.
To verify it, train PPO with `FlattenWaypointEnv` for 50 million agent steps with the default Config and 3 seeds.
The check passes for a seed if 50 % or more of 100 evaluation episodes end with `env_complete`.
Not more than 30 % of the episodes can end in a failure.
