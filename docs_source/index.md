---
html_theme.sidebar_secondary.remove: true
---

# PyFlyt

```{toctree}
:hidden:
tutorials
how_to
concepts
environments
reference
migration
changelog
cite
```

::::{div} pyflyt-hero

:::{div}

```{div} pyflyt-lead
PyFlyt is a flight simulator for reinforcement learning research on uncrewed aerial vehicles (UAV), with [Gymnasium](https://gymnasium.farama.org/) and [PettingZoo](https://pettingzoo.farama.org/) environments.
```

```sh
pip install "pyflyt>=2.0.0a1"
```

This command installs the newest PyFlyt 2.0 alpha, not PyFlyt 1.0: [Install PyFlyt](tutorials/installation) explains the versions.

```python
import gymnasium
import PyFlyt.gymnasium_envs  # noqa: F401, registers the environments

env = gymnasium.make("PyFlyt/QuadX-Hover-v5")
observation, info = env.reset(seed=0)
termination, truncation = False, False
while not (termination or truncation):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
env.close()
```

:::

:::{div}

```{pyflyt-clip} hero
:alt: A quadrotor, a fixed-wing plane, a tall yellow rocket and three small quadrotors on a checkered floor between temple buildings.

Vehicles of PyFlyt in one simulation: a quadrotor, a fixed-wing plane, a rocket and three small quadrotors. The physics engine is [PyBullet](https://pybullet.org/wordpress/).
```

:::

::::

Each snippet of this page runs as it is, with no display.

## Change the task

PyFlyt 2.0 has one idea: a [Config](concepts/config_instance) describes an object, and an Instance is the live object.
The Config of an environment holds each parameter of the task and of the vehicle.
You can save a Config to a file, compare two Configs by their hash and sample random Configs.

```python
import gymnasium

import PyFlyt.gymnasium_envs  # noqa: F401, registers the environments
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

# each field of the Config is one parameter of the task
config = QuadXHoverEnvConfig(sparse_reward=True, max_duration_seconds=20.0)
env = gymnasium.make("PyFlyt/QuadX-Hover-v5", config=config)
observation, info = env.reset(seed=0)
env.close()
```

PyFlyt also runs a simulation with no environment. [Fly your first simulation](tutorials/first_simulation) shows it.

## Learn PyFlyt

The [tutorials](tutorials) give 2 routes: one to use the environments, and one to build simulations and vehicles.
The [flight modes page](reference/flight_modes) gives the meaning of each flight mode and each action value.

## Environments

The [environments page](environments) lists each Gymnasium and PettingZoo environment, with a clip of each environment.
It also marks the unverified environments: no trained policy confirms their tasks yet.

## Cite PyFlyt

If you use PyFlyt in your research, cite the paper.
The [citation page](cite) gives the BibTeX entry.

PyFlyt 1.0 users: read the [migration guide](migration).
