# PyFlyt/Rocket-Landing-Wind-v0

```{pyflyt-unverified}
```

The agent lands a rocket on a pad at the origin. A new wind field blows in each episode.

```{pyflyt-clip} rocket_landing_wind
:alt: A yellow rocket with black fins that descends in wind toward a pad.

A scripted policy in `PyFlyt/Rocket-Landing-Wind-v0`.
```

| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/Rocket-Landing-Wind-v0` |
| Environment class | `PyFlyt.gymnasium_envs.RocketLandingEnv` |
| Config class | [`PyFlyt.gymnasium_envs.RocketLandingEnvConfig`](#rocketlandingenvconfig) |
| Default vehicle | `ROCKET_DEFAULT` |
| Status | Unverified |

## Quick start

```python
import gymnasium

from PyFlyt.gymnasium_envs import RocketLandingEnvConfig

env = gymnasium.make("PyFlyt/Rocket-Landing-Wind-v0")
default = env.unwrapped.config
env.close()
assert isinstance(default, RocketLandingEnvConfig)
```

This id makes the environment of [PyFlyt/Rocket-Landing-v5](rocket_landing).
Its default Config `default` is different only in `wind_randomizer`: a new wind field blows in each episode.
A policy for `PyFlyt/Rocket-Landing-v5` runs in this environment with no change.
The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

```{pyflyt-space} PyFlyt.gymnasium_envs.RocketLandingEnv
:kind: observation
```

The parts are the same as in [PyFlyt/Rocket-Landing-v5](rocket_landing.md#observation-space).
The observation does not contain the wind.

## Action space

```{pyflyt-space} PyFlyt.gymnasium_envs.RocketLandingEnv
:kind: action
```

The action is the same as in [PyFlyt/Rocket-Landing-v5](rocket_landing.md#action-space).

## Reward

The reward is the same as in [PyFlyt/Rocket-Landing-v5](rocket_landing.md#reward).

## Termination and truncation

The events are the same as in [PyFlyt/Rocket-Landing-v5](rocket_landing.md#termination-and-truncation).

## Info keys

```{pyflyt-info} PyFlyt.gymnasium_envs.RocketLandingEnv
```

## Config

Each field of `RocketLandingEnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.RocketLandingEnvConfig
```

The table gives the defaults of the class, with no wind.
If you give no `config` to `gymnasium.make`, the environment uses the default Config of the id.
If you give a Config, it replaces the default Config of the id.
To keep the wind, call `replace` on the default Config of the id:

```python
sparse = default.replace({"sparse_reward": True})
env = gymnasium.make("PyFlyt/Rocket-Landing-Wind-v0", config=sparse)
env.close()
```

The default `wind_randomizer` gives a power-law shear wind field.
The reference height is 10 m, and the exponent is 1/7.
At 10 m, the x velocity and the y velocity are each uniform between -3 m/s and 3 m/s. The vertical velocity is 0.
Thus the speed at 10 m is 4.24 m/s maximum. At 450 m, the speed is 1.72 times the speed at 10 m: 7.3 m/s maximum.

The environment samples the wind field at each `reset`, from the generator of the environment.
The same seed gives the same wind field.
`env.unwrapped.aviary.config.wind` is the wind field of the current episode.

```python
env = default.instantiate()
env.reset(seed=0)
print(env.aviary.config.wind)
env.close()
```

To fly in gusts, give a Randomizer with a `GustWindConfig` base:

```python
from PyFlyt.base import Randomizer, UniformConfig
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.wind import GustWindConfig

gusts = Randomizer[AnyWindFieldConfig](
    base=GustWindConfig(intensity=(1.0, 1.0, 0.5)),
    rules={"mean_velocity.0": UniformConfig(low=-3.0, high=3.0)},
)
config = default.replace({"wind_randomizer": gusts})
```

To fly in still air, set `wind_randomizer=None`.
That Config is the same as the default Config of `PyFlyt/Rocket-Landing-v5`.

```python
config = default.replace({"wind_randomizer": None})
print(config == RocketLandingEnvConfig())  # True
```

To fly in one wind field for each episode, set `wind` and `wind_randomizer=None`.
The Config rejects a `wind` together with a `wind_randomizer`.

## Notes

- `PyFlyt.gymnasium_envs` registers the id. No other environment class or Config class is necessary.
- `reset(options=...)` accepts the keys of `RocketResetOptions`. The [reset options](rocket_landing.md#reset-options) of `PyFlyt/Rocket-Landing-v5` apply.

## Verification

This environment is unverified.
A scripted controller holds the rocket upright and starts the burn at a calculated height.
From `start_pos` with no velocity, it completes the landing in 10 of 10 episodes in still air.
In the default wind, it completes 0 of 10 episodes: the rocket touches the floor 7 m to 46 m from the pad.
With a horizontal position loop, it completes 0 of 5 episodes in the default wind. The rocket touches the floor 5 m to 23 m from the pad.
To verify the environment, train PPO for 20000000 agent steps with the default Config and 3 seeds.
The check passes if 2 of the 3 seeds complete the landing in 50 % or more of 100 evaluation episodes.
Train the same on `PyFlyt/Rocket-Landing-v5` as the reference in still air.

The repository does not contain the code of the scripted controller above.
