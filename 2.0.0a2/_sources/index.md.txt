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

:::::{div} pyflyt-hero

::::{div}

```{div} pyflyt-lead
PyFlyt is a flight simulator for reinforcement learning research on uncrewed aerial vehicles (UAV).
```

It uses the [PyBullet](https://pybullet.org/wordpress/) physics engine.
It supplies [Gymnasium](https://gymnasium.farama.org/) and [PettingZoo](https://pettingzoo.farama.org/) environments.
Each vehicle and each environment is a typed [Config](concepts/config_instance): one object that holds each parameter of the vehicle or the task.
You can save a Config to a file, compare two Configs by their hash and sample random Configs for domain randomization.

```sh
pip install "pyflyt>=2.0.0a1"
```

PyFlyt 2.0 is an alpha (a pre-release).
The API can change between alphas.
`pip install pyflyt` without a version installs the stable PyFlyt 1.0.
The [documentation of PyFlyt 1.0](https://taijunjet.com/PyFlyt/stable/) is the stable version.
The twelve environments marked "Unverified" have no trained policy.
To get the newest development version, install `pyflyt @ git+https://github.com/jjshoots/PyFlyt@v2`.

```{div} pyflyt-hero-actions
[Install PyFlyt](tutorials/installation) [Run your first environment](tutorials/first_environment) [Fly your first simulation](tutorials/first_simulation) [See the environments](environments)
```

::::

::::{div}

```{pyflyt-clip} hero
:alt: A quadrotor, a fixed-wing plane, a tall yellow rocket and three small quadrotors on a checkered floor between temple buildings.

Vehicles of PyFlyt in one Aviary: a quadrotor, a fixed-wing plane, a rocket and three small quadrotors.
```

::::

:::::

## Quick start

Each snippet runs as it is, with no display.

::::{tab-set}

:::{tab-item} Simulation

```python
import numpy as np
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X

aviary = AviaryConfig(drones=[QUADX_CF2X]).instantiate()
aviary.set_mode(7)  # position control: x, y, yaw, z
aviary.set_setpoint(0, np.array([1.0, 0.0, 0.0, 2.0]))
for _ in range(480):
    aviary.step()
print(aviary.state(0)[3])  # the position, near (1, 0, 2)
aviary.disconnect()
```

:::

:::{tab-item} Gymnasium environment

```python
import gymnasium
import PyFlyt.gym_envs  # noqa: F401, registers the environments

env = gymnasium.make("PyFlyt/QuadX-Hover-v5")
observation, info = env.reset(seed=0)
termination, truncation = False, False
while not (termination or truncation):
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
env.close()
```

:::

::::

The first snippet makes a config tree with one preset, then makes the Aviary from it.
The second snippet runs one episode of an environment with a random policy.

## Documentation

::::{grid} 1 2 2 4
:gutter: 3

:::{grid-item-card} Tutorials
:class-card: pyflyt-section-card

Learn PyFlyt step by step.

- [Install PyFlyt](tutorials/installation)
- [Fly your first simulation](tutorials/first_simulation)
- [Run your first environment](tutorials/first_environment)
- [Build your first vehicle](tutorials/first_vehicle)
:::

:::{grid-item-card} How-to guides
:class-card: pyflyt-section-card

Do one task.

- [Write a new vehicle class](how_to/custom_vehicle)
- [Add a mode controller](how_to/custom_mode_controller)
- [Write a custom environment](how_to/custom_environment)
- [All how-to guides](how_to)
:::

:::{grid-item-card} Concepts
:class-card: pyflyt-section-card

Understand the design.

- [Config, instantiate, Instance](concepts/config_instance)
- [Vehicles](concepts/vehicles)
- [The Aviary](concepts/aviary)
- [All concepts](concepts)
:::

:::{grid-item-card} Reference
:class-card: pyflyt-section-card

Find a fact.

- [API reference](reference)
- [Presets](reference/presets)
- [Flight modes](reference/flight_modes)
- [Glossary](reference/glossary)
:::

::::

## Environments

PyFlyt supplies 16 Gymnasium environments and 6 PettingZoo environments.
12 of them are unverified environments: no trained policy confirms their tasks yet.
The [environments page](environments) gives the full list.

```{raw} html
<div class="pyflyt-strip" role="list" aria-label="Environment gallery">
<a role="listitem" href="environments/quadx_hover.html"><img src="_static/clips/quadx_hover.jpg" alt="A quadrotor that holds a point above the floor" loading="lazy" width="208" height="156"><span>QuadX-Hover</span></a>
<a role="listitem" href="environments/quadx_waypoints.html"><img src="_static/clips/quadx_waypoints.jpg" alt="A small red quadrotor that flies above a checkered floor" loading="lazy" width="208" height="156"><span>QuadX-Waypoints</span></a>
<a role="listitem" href="environments/quadx_gates.html"><img src="_static/clips/quadx_gates.jpg" alt="A quadrotor near a green gate and a yellow gate" loading="lazy" width="208" height="156"><span>QuadX-Gates</span></a>
<a role="listitem" href="environments/quadx_pole_balance.html"><img src="_static/clips/quadx_pole_balance.jpg" alt="A quadrotor that balances a vertical pole" loading="lazy" width="208" height="156"><span>QuadX-Pole-Balance</span></a>
<a role="listitem" href="environments/quadx_pole_waypoints.html"><img src="_static/clips/quadx_pole_waypoints.jpg" alt="A quadrotor that balances a thin vertical pole while it flies" loading="lazy" width="208" height="156"><span>QuadX-Pole-Waypoints</span></a>
<a role="listitem" href="environments/quadx_ball_in_cup.html"><img src="_static/clips/quadx_ball_in_cup.jpg" alt="A quadrotor with a red cup and a ball on a string" loading="lazy" width="208" height="156"><span>QuadX-Ball-In-Cup</span></a>
<a role="listitem" href="environments/fixedwing_waypoints.html"><img src="_static/clips/fixedwing_waypoints.jpg" alt="A fixed-wing plane with blue wing tips in flight" loading="lazy" width="208" height="156"><span>Fixedwing-Waypoints</span></a>
<a role="listitem" href="environments/rocket_landing.html"><img src="_static/clips/rocket_landing.jpg" alt="A yellow rocket that descends high above the floor" loading="lazy" width="208" height="156"><span>Rocket-Landing</span></a>
<a role="listitem" href="environments/ma_quadx_hover.html"><img src="_static/clips/ma_quadx_hover.jpg" alt="Four quadrotors that each hold a point" loading="lazy" width="208" height="156"><span>MAQuadXHover</span></a>
<a role="listitem" href="environments/ma_fixedwing_dogfight.html"><img src="_static/clips/ma_fixedwing_dogfight.jpg" alt="Two teams of fixed-wing planes in flight" loading="lazy" width="208" height="156"><span>MAFixedwingDogfight</span></a>
<a role="listitem" href="environments/quadx_obstacle_avoidance.html"><img src="_static/clips/quadx_obstacle_avoidance.jpg" alt="A quadrotor that flies between grey pillars, seen from above" loading="lazy" width="208" height="156"><span>QuadX-Obstacle-Avoidance (unverified)</span></a>
<a role="listitem" href="environments/quadx_platform_landing.html"><img src="_static/clips/quadx_platform_landing.jpg" alt="A quadrotor above a grey platform that moves" loading="lazy" width="208" height="156"><span>QuadX-Platform-Landing (unverified)</span></a>
<a role="listitem" href="environments/multirotor_waypoints.html"><img src="_static/clips/multirotor_waypoints.jpg" alt="An octorotor that flies above a checkered floor" loading="lazy" width="208" height="156"><span>Multirotor-Waypoints (unverified)</span></a>
<a role="listitem" href="environments/multirotor_rotor_fault.html"><img src="_static/clips/multirotor_rotor_fault.jpg" alt="A hexarotor above the floor" loading="lazy" width="208" height="156"><span>Multirotor-Rotor-Fault (unverified)</span></a>
<a role="listitem" href="environments/fixedwing_thermal_soaring.html"><img src="_static/clips/fixedwing_thermal_soaring.jpg" alt="A glider with blue wing tips in a banked turn" loading="lazy" width="208" height="156"><span>Fixedwing-Thermal-Soaring (unverified)</span></a>
<a role="listitem" href="environments/quadplane_transition.html"><img src="_static/clips/quadplane.jpg" alt="A quadplane that hovers on its lift rotors" loading="lazy" width="208" height="156"><span>Quadplane-Transition (unverified)</span></a>
<a role="listitem" href="environments/rocket_landing_wind.html"><img src="_static/clips/rocket_landing_wind.jpg" alt="A yellow rocket that descends in wind toward a grey pad" loading="lazy" width="208" height="156"><span>Rocket-Landing-Wind (unverified)</span></a>
<a role="listitem" href="environments/airship_station_keeping.html"><img src="_static/clips/airship_station_keeping.jpg" alt="An airship that holds a point above the floor" loading="lazy" width="208" height="156"><span>Airship-Station-Keeping (unverified)</span></a>
<a role="listitem" href="environments/ma_quadx_formation.html"><img src="_static/clips/ma_quadx_formation.jpg" alt="Four quadrotors in a square that fly together" loading="lazy" width="208" height="156"><span>MAQuadXFormation (unverified)</span></a>
<a role="listitem" href="environments/ma_quadx_pursuit_evasion.html"><img src="_static/clips/ma_quadx_pursuit_evasion.jpg" alt="Two quadrotors that fly toward a third quadrotor" loading="lazy" width="208" height="156"><span>MAQuadXPursuitEvasion (unverified)</span></a>
<a role="listitem" href="environments/ma_quadx_slung_load.html"><img src="_static/clips/ma_quadx_slung_load.jpg" alt="Two quadrotors that carry a ball on ropes" loading="lazy" width="208" height="156"><span>MAQuadXSlungLoad (unverified)</span></a>
<a role="listitem" href="environments/ma_relay_scout.html"><img src="_static/clips/ma_relay_scout.jpg" alt="An airship and two small quadrotors that fly to targets" loading="lazy" width="208" height="156"><span>MARelayScout (unverified)</span></a>
</div>
```

## Cite PyFlyt

If you use PyFlyt in your research, cite the paper.
The [citation page](cite) gives the BibTeX entry.

PyFlyt 1.0 users: read the [migration guide](migration).
