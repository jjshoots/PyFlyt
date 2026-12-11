# Write a custom environment

This guide adds a Gymnasium environment for a quadrotor.
The task: climb to a target height and stay there.

A new environment is 2 classes above a base class of a vehicle type: an environment Config and an environment.
The base classes supply `reset`, `step`, the render functions and the simulation.
You supply the observation and the reward.
[Environment Configs](../concepts/env_configs) explains the design.
Import the base classes from `PyFlyt.gymnasium_envs`. Import the shared parts, for example `AircraftEnvInfo` and `RenderMode`, from `PyFlyt.env_base`.

## Hooks of the base classes

`PyFlytBaseEnv` is the base of each Gymnasium environment.
`QuadXBaseEnv`, `FixedwingBaseEnv` and `RocketBaseEnv` add the action space and the termination rules of one vehicle type.
Override the hooks. Do not write `reset` or `step` again.

| Hook | Time of the call | Default |
| --- | --- | --- |
| `parse_reset_options(options)` | Start of `reset` | Accepts no options |
| `spawn_pose()` | `reset` | `start_pos` and `start_orn` of the Config |
| `draw_pool_index()` | `reset` | `0` for a pool of one entry. Else a random index of `vehicle_pool`. The base keeps it in `self.pool_index`. |
| `sample_drone_config()` | `reset` | The `pool_index` entry of `vehicle_pool`. If it is a Randomizer, a new sample of it. |
| `uses_camera()` | `reset` | `True` only if you set a render mode |
| `post_spawn()` | `reset`, after the environment makes the Aviary | No operation |
| `reset_task()` | `reset`, before the 10 control steps that settle the simulation | No operation |
| `compute_state()` | End of `reset`, and after each control step | You implement it. Write the observation to `self.state`, and each measured field to `self.info`. |
| `action_to_setpoint(action)` | Start of `step` | Returns the action |
| `compute_term_trunc_reward()` | After each control step, after `compute_state`. Not in `reset`. | You implement it. Update `self.reward`, `self.termination`, `self.truncation` and the event flags of `self.info`. |
| `post_step()` | End of `step` | No operation |

One agent step contains `control_hz / agent_hz` control steps.
At the start of each agent step, `self.reward` is `step_reward`.
`step_reward` is `-0.1` for the QuadX and fixed-wing bases. It is `0` for the rocket base.
On a success that ends the episode, set the reward. In all other conditions, add to the reward.
On a failure, call `self.mark_failure()`. The base then sets the reward to `failure_penalty` at the end of the agent step.

The base classes also supply these helpers:

| Helper | Result |
| --- | --- |
| `self.aviary` | The Aviary of the current episode |
| `self.compute_attitude()` | `ang_vel, ang_pos, lin_vel, lin_pos, quaternion` of the vehicle |
| `self.compute_auxiliary()` | The auxiliary state of the vehicle |
| `self.attitude_observation(...)` | The observation vector that each task shares. It agrees with `self.combined_space`. |
| `self.compute_base_term_trunc_reward()` | The step limit, the collisions and the flight dome. Only the vehicle-type bases have it. |
| `self.mark_failure()` | Ends the episode as a failure. The reward of the agent step becomes `failure_penalty`. |
| `self.np_random` | The seeded random generator of the environment |

## 1. Write the info model

If the task reports more facts than the base, subclass the info model of the base.
Each field becomes a key of the info.

```python
from __future__ import annotations

import gymnasium
import numpy as np
from gymnasium import spaces

from PyFlyt.base.types import FloatArray, PositiveFloat, StrictBool
from PyFlyt.env_base import AircraftEnvInfo, RenderMode
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig


class AltitudeEnvInfo(AircraftEnvInfo):
    """Info of the altitude task.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the flight dome.
        env_complete (StrictBool): the vehicle held the target height.
        collision (StrictBool): the vehicle hit the floor.
        height_error (float): distance to the target height, in metres.
    """

    height_error: float = 0.0
```

## 2. Write the environment Config

1. Subclass the Config of the vehicle type, here `QuadXEnvConfig`.
2. Add the fields of the task.
3. Give a new default to each inherited field that needs a different value.
4. Implement `instantiate` in one line.

```python
class QuadXAltitudeEnvConfig(QuadXEnvConfig):
    """Config of the altitude task.

    Attributes:
        target_height_range (tuple[PositiveFloat, PositiveFloat]): lowest and
            highest target height, in metres.
        reach_distance (PositiveFloat): height error below which the target
            counts as held.
        sparse_reward (StrictBool): whether to drop the shaping reward.
        flight_dome_size (PositiveFloat): radius of the allowable flying area.
    """

    target_height_range: tuple[PositiveFloat, PositiveFloat] = (1.5, 3.0)
    reach_distance: PositiveFloat = 0.1
    sparse_reward: StrictBool = False
    flight_dome_size: PositiveFloat = 5.0

    def instantiate(self, render_mode: None | RenderMode = None) -> QuadXAltitudeEnv:
        """Instantiates the environment.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXAltitudeEnv: the environment.
        """
        return QuadXAltitudeEnv(self, render_mode)
```

## 3. Write the environment class

1. Subclass `QuadXBaseEnv`. Give it the observation type, the Config class and the info model.
2. In `__init__`, accept only the Config and the render mode.
3. Give the info model to the base class and set `self.observation_space`.
4. Implement `reset_task`, `compute_state` and `compute_term_trunc_reward`.

```python
class QuadXAltitudeEnv(QuadXBaseEnv[FloatArray, QuadXAltitudeEnvConfig, AltitudeEnvInfo]):
    """Climb to a target height and hold it."""

    def __init__(
        self,
        config: None | QuadXAltitudeEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the environment from its Config.

        Args:
            config (None | QuadXAltitudeEnvConfig): the Config of this
                environment; ``None`` is the default Config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=config if config is not None else QuadXAltitudeEnvConfig(),
            render_mode=render_mode,
            info_type=AltitudeEnvInfo,
        )

        # the shared observation, plus the signed height error
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_space.shape[0] + 1,),
            dtype=np.float64,
        )

        # state of one episode, created in `reset_task`
        self.target_height: float = 0.0

    def reset_task(self) -> None:
        """Samples the target height of the new episode."""
        low, high = self.config.target_height_range
        self.target_height = float(self.np_random.uniform(low, high))

    def compute_state(self) -> None:
        """Computes the observation and the height error of the info."""
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        # a measured info field goes here: `reset` also calls this hook
        self.info.height_error = abs(self.target_height - float(lin_pos[2]))

        self.state = np.concatenate(
            [
                self.attitude_observation(
                    ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
                ),
                np.array([self.target_height - lin_pos[2]]),
            ]
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation and reward of the current step."""
        # step limit, floor collision and flight dome, from the QuadX base
        self.compute_base_term_trunc_reward()

        # `compute_state` set the error for this control step
        error = self.info.height_error

        if not self.config.sparse_reward:
            # this hook runs once for each control step: divide by
            # `env_step_ratio` to subtract the error one time per agent step
            self.reward -= error / self.env_step_ratio

        speed = float(np.linalg.norm(self.aviary.state(0)[2]))
        if error < self.config.reach_distance and speed < 0.1:
            self.reward = 100.0
            self.info.env_complete = True
            self.termination = True
```

The reward of an agent step is the sum over its control steps.
`compute_term_trunc_reward` runs one time for each control step, `env_step_ratio` times in each agent step.
With the default Config of this example, `env_step_ratio` is 4: `control_hz` 120 divided by `agent_hz` 30.
Thus `self.reward -= error` subtracts about 4 times the error in each agent step.
The division by `self.env_step_ratio` gives a penalty of one error for each agent step.
The built-in environments do not divide. Their reward pages give the terms for each control step.

`reset` does not call `compute_term_trunc_reward`. It calls `compute_state` at its end.
Thus the example sets `height_error` in `compute_state`, and the info of `reset` holds the real error.
A field that only `compute_term_trunc_reward` sets keeps its default value in the info of `reset`.

A success is an event of the task, thus the example sets `self.termination`.
After a termination, an algorithm that bootstraps uses no value of the next state.
A truncation tells it that the episode can continue, thus it adds the value of the next state.
The built-in environments do not all use the same flag.
On a success, these environments set `self.truncation`: `PyFlyt/QuadX-Waypoints-v5`, `PyFlyt/QuadX-Pole-Waypoints-v5`, `PyFlyt/QuadX-Ball-In-Cup-v5`, `PyFlyt/Fixedwing-Waypoints-v5` and `PyFlyt/Rocket-Landing-v5`.
On a success, these environments set `self.termination`: `PyFlyt/QuadX-Gates-v4`, `PyFlyt/QuadX-Obstacle-Avoidance-v0`, `PyFlyt/QuadX-Platform-Landing-v0`, `PyFlyt/Multirotor-Waypoints-v0` and `PyFlyt/Quadplane-Transition-v0`.

## 4. Run the environment

Run one episode with a proportional policy in flight mode 6.

```python
config = QuadXAltitudeEnvConfig(flight_mode=6, target_height_range=(1.5, 2.0))
env = config.instantiate()

observation, info = env.reset(seed=0)
print(env.observation_space.contains(observation), info)

termination, truncation = False, False
while not (termination or truncation):
    # mode 6: (vx, vy, yaw rate, vz); climb at the height error
    action = np.array([0.0, 0.0, 0.0, np.clip(observation[-1], 0.0, 0.8)])
    observation, reward, termination, truncation, info = env.step(action)

print(info)
env.close()
```

Make sure that the last `info` shows `'env_complete': True`.

## 5. Register the environment with Gymnasium

This step is optional.
After it, `gymnasium.make` makes the environment from its id, with the standard wrappers.

```python
gymnasium.register(id="MyProject/QuadX-Altitude-v0", entry_point=QuadXAltitudeEnv)

env = gymnasium.make("MyProject/QuadX-Altitude-v0", config=config)
env.reset(seed=0)
env.close()
```

In a package, give the entry point as a string: `"my_package.my_module:QuadXAltitudeEnv"`.

## Checklist

- Each fact that describes the task is a field of the Config.
- A rule across fields is a `model_validator(mode="after")` on the Config that raises `ValueError`.
- The environment reports facts through the info model. Set `self.info.<field>`. Do not set a dict key.
- To end an episode as a failure, set the info flag and call `self.mark_failure()`. Do not set the reward.
- After a failure, the base sets the reward of the agent step to `failure_penalty`, `-100`. It applies this value last.
- Use `self.np_random` for each random number. Then `reset(seed=...)` gives the same episode again.
- Add the bodies of the task in `reset_task` through `self.aviary.client`.
- The base registers those bodies for collision detection after `reset_task` returns.
- If the task takes reset options, subclass `ResetOptions` and override `parse_reset_options`. `RocketBaseEnv` is an example.
