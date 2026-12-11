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
PyFlyt is a flight simulator for reinforcement learning research on uncrewed aerial vehicles (UAV).
```

It supplies [Gymnasium](https://gymnasium.farama.org/) and [PettingZoo](https://pettingzoo.farama.org/) environments.
The physics engine is [PyBullet](https://pybullet.org/wordpress/).
One typed object, the [Config](concepts/config_instance) of the environment, holds each parameter of the task and of the vehicle.
You can save a Config to a file, compare two Configs by their hash and sample random Configs for domain randomization.

```sh
pip install "pyflyt>=2.0.0a1"
```

This command installs the newest PyFlyt 2.0 pre-release. `>=2.0.0a1` is the lowest version that it accepts, not the version that it installs.
PyFlyt 2.0 is an alpha: the API can change between alphas.
`pip install pyflyt` with no version installs PyFlyt 1.0, an earlier API that these pages do not describe.
[Install PyFlyt](tutorials/installation) explains the versions.

:::

:::{div}

```{pyflyt-clip} hero
:alt: A quadrotor, a fixed-wing plane, a tall yellow rocket and three small quadrotors on a checkered floor between temple buildings.

Vehicles of PyFlyt in one simulation: a quadrotor, a fixed-wing plane, a rocket and three small quadrotors.
```

:::

::::

## Quick start

Each snippet runs as it is, with no display.

::::{tab-set}

:::{tab-item} Gymnasium environment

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

:::{tab-item} Change the task

```python
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

# the Config of the environment: each field is one parameter of the task
config = QuadXHoverEnvConfig(sparse_reward=True, max_duration_seconds=20.0)
env = gymnasium.make("PyFlyt/QuadX-Hover-v5", config=config)
observation, info = env.reset(seed=0)
env.close()
```

:::

::::

PyFlyt also runs a simulation with no environment. [Fly your first simulation](tutorials/first_simulation) shows it.

## Learn PyFlyt

If you only use the environments, do 2 tutorials: [Install PyFlyt](tutorials/installation), then [Run your first environment](tutorials/first_environment).
To build simulations and vehicles, do [all 4 tutorials](tutorials) in order.
The [flight modes page](reference/flight_modes) gives the meaning of each flight mode and each action value.

## Environments

PyFlyt supplies 16 Gymnasium environments and 6 PettingZoo environments.
12 of them are unverified environments: no trained policy confirms their tasks yet.
The unverified environments are 8 Gymnasium environments and 4 PettingZoo environments.
The [environments page](environments) gives the full list, with a clip of each environment.

## Cite PyFlyt

If you use PyFlyt in your research, cite the paper.
The [citation page](cite) gives the BibTeX entry.

PyFlyt 1.0 users: read the [migration guide](migration).
