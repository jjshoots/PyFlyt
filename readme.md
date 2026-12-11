# PyFlyt

PyFlyt is a flight simulator for reinforcement learning research on uncrewed aerial vehicles (UAVs).
It supplies [Gymnasium](https://gymnasium.farama.org/) and [PettingZoo](https://pettingzoo.farama.org/) environments.

<p align="center">
    <img src="readme_assets/pyflyt_cover_photo.png" alt="A quadrotor, a fixed-wing vehicle and a rocket that fly above a checkered floor in PyFlyt" width="600"/>
</p>

#### [Read the documentation](https://jjshoots.github.io/PyFlyt/2.0.0a1/)

This link goes to the documentation of PyFlyt 2.0 (`2.0.0a1`).
The [documentation of PyFlyt 1.0](https://jjshoots.github.io/PyFlyt/stable/) is the stable version.

PyFlyt uses the [PyBullet](https://pybullet.org/wordpress/) physics engine.
The project is in development.
If you want to use PyFlyt or to help with its development, open an issue.

> **This branch is PyFlyt 2.0. PyFlyt 2.0 is an alpha: the first alpha is `2.0.0a1`.**
> In PyFlyt 2.0, a typed Config describes each vehicle, each simulation and each environment.
> PyFlyt 2.0 is not compatible with the PyFlyt 1.0 API.
> If you have PyFlyt 1.0 code, read [MIGRATION.md](MIGRATION.md).
> [CHANGELOG.md](CHANGELOG.md) lists the changes.

## Installation

PyFlyt needs Python 3.10 or newer.
PyFlyt 2.0 is an alpha (a pre-release).
The API can change between alphas.
The version `>=2.0.0a1` in the commands below selects the newest PyFlyt 2.0 pre-release. `2.0.0a1` is the lowest version that it accepts, not the version that it installs.
With no version, the installer gets PyFlyt 1.0: PyPI has the PyFlyt 1.0 releases under the version numbers 0.x, for example `0.29.0`.

Use [uv](https://docs.astral.sh/uv/) (recommended):

```sh
uv add "pyflyt>=2.0.0a1"
```

Or use pip:

```sh
pip3 install wheel numpy
pip3 install "pyflyt>=2.0.0a1"
```

To get the newest development version, install from this branch:

```sh
uv add "pyflyt @ git+https://github.com/jjshoots/PyFlyt@v2"
```

> If you use pip, install `numpy` and `wheel` before `pyflyt`.
> Then the `pybullet` build finds `numpy` and supports fast camera images.
> uv does this step for you.

> On macOS, the `pybullet` build can fail with an error about `fdopen`.
> If it fails, put `CFLAGS="-Dfdopen=fdopen"` before the install command.

> On Linux, `pybullet` 3.2.7 has no wheel for recent toolchains, so pip builds it from source.
> With GCC 14, the build fails with an `incompatible-pointer-types` error.
> If it fails, put `CFLAGS="-Wno-error=incompatible-pointer-types"` before the install command.

`pip3 install pyflyt` without a version installs the stable PyFlyt 1.0 release.
This readme does not describe PyFlyt 1.0.

For development:

```sh
git clone -b v2 https://github.com/jjshoots/PyFlyt && cd PyFlyt
make install
make test-fast
```

[CONTRIBUTING.md](CONTRIBUTING.md) gives the development procedure.

## Quick start

### The simulator

One config tree describes a simulation.
The `AviaryConfig` lists the vehicles.
Its `instantiate()` method builds the Aviary, which is the live simulation.

```python
import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X

# 2 vehicles of different types, with no PyBullet window
config = AviaryConfig(
    drones=[
        QUADX_CF2X,
        FIXEDWING_DEFAULT.with_pose(start_pos=(5.0, 0.0, 5.0)),
    ],
    render=False,
)
aviary = config.instantiate()

# quadrotor: flight mode 7, the setpoint is x, y, yaw angle r, z
# fixed-wing: flight mode 0, the setpoint is roll, pitch, yaw, thrust
aviary.set_mode([7, 0])
aviary.set_setpoint(0, np.array([1.0, 0.0, 0.0, 2.0]))
aviary.set_setpoint(1, np.array([0.0, 0.0, 0.0, 0.8]))

for _ in range(480):
    aviary.step()

print(aviary.state(0)[3])  # position of the quadrotor
aviary.disconnect()
```

To open the PyBullet window, set the `render` field of the `AviaryConfig` to `True`.

### Gymnasium

A Config and a render mode build each environment.

```python
import gymnasium

from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

# each parameter of the environment is a field of its Config
config = QuadXHoverEnvConfig(sparse_reward=False, flight_dome_size=5.0)
env = gymnasium.make("PyFlyt/QuadX-Hover-v5", config=config, render_mode=None)
observation, info = env.reset(seed=0)

termination, truncation = False, False
while not (termination or truncation):
    # put your policy here
    action = env.action_space.sample()
    observation, reward, termination, truncation, info = env.step(action)
env.close()
```

To see the rollout in the PyBullet window, set `render_mode="human"`.
The [environment pages](https://jjshoots.github.io/PyFlyt/2.0.0a1/environments.html) give the spaces, the reward and the Config of each environment.

### PettingZoo

```python
from PyFlyt.pettingzoo_envs import MAFixedwingDogfightEnv, MAFixedwingDogfightEnvConfig

config = MAFixedwingDogfightEnvConfig(team_size=2)
env = MAFixedwingDogfightEnv(config, render_mode=None)
observations, infos = env.reset(seed=0)

while env.agents:
    # put your policy here
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}

    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

The multi-agent environments use the PettingZoo parallel API.
The [environment pages](https://jjshoots.github.io/PyFlyt/2.0.0a1/environments.html) include them.

## Where to go next

| Aim | Section of the documentation |
| --- | --- |
| Learn PyFlyt step by step | [Tutorials](https://jjshoots.github.io/PyFlyt/2.0.0a1/tutorials.html) |
| Do one task, for example build a vehicle | [How-to guides](https://jjshoots.github.io/PyFlyt/2.0.0a1/how_to.html) |
| Understand the design | [Concepts](https://jjshoots.github.io/PyFlyt/2.0.0a1/concepts.html) |
| Find the facts about one environment | [Environments](https://jjshoots.github.io/PyFlyt/2.0.0a1/environments.html) |
| Find a class or a function | [Reference](https://jjshoots.github.io/PyFlyt/2.0.0a1/reference.html) |

[`examples/core`](examples/core) contains scripts that you can run.
The scripts show cameras, mode controllers, custom vehicles, wind, a VTOL transition and an airship.

## Citation

If you use PyFlyt in your research, cite this paper:

```
@article{tai2023pyflyt,
  title={PyFlyt--UAV Simulation Environments for Reinforcement Learning Research},
  author={Tai, Jun Jet and Wong, Jim and Innocente, Mauro and Horri, Nadjim and Brusey, James and Phang, Swee King},
  journal={arXiv preprint arXiv:2304.01305},
  year={2023}
}
```

## Gallery

Each picture is a link to the page of that environment.
An environment marked "unverified" has no trained policy that confirms its task yet.

<table>
  <tr>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/quadx_hover.html"><img src="readme_assets/posters/quadx_hover.jpg" alt="A quadrotor that holds a position above the floor" width="160"/><br/><sub>PyFlyt/QuadX-Hover-v5</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/quadx_waypoints.html"><img src="readme_assets/posters/quadx_waypoints.jpg" alt="A quadrotor that flies to green waypoint markers" width="160"/><br/><sub>PyFlyt/QuadX-Waypoints-v5</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/quadx_gates.html"><img src="readme_assets/posters/quadx_gates.jpg" alt="A quadrotor in front of a row of square gates" width="160"/><br/><sub>PyFlyt/QuadX-Gates-v4</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/quadx_pole_balance.html"><img src="readme_assets/posters/quadx_pole_balance.jpg" alt="A quadrotor that balances a vertical pole" width="160"/><br/><sub>PyFlyt/QuadX-Pole-Balance-v5</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/quadx_pole_waypoints.html"><img src="readme_assets/posters/quadx_pole_waypoints.jpg" alt="A quadrotor that carries a pole to a waypoint marker" width="160"/><br/><sub>PyFlyt/QuadX-Pole-Waypoints-v5</sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/quadx_ball_in_cup.html"><img src="readme_assets/posters/quadx_ball_in_cup.jpg" alt="A quadrotor with a ball that hangs below it on a string" width="160"/><br/><sub>PyFlyt/QuadX-Ball-In-Cup-v5</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/fixedwing_waypoints.html"><img src="readme_assets/posters/fixedwing_waypoints.jpg" alt="A fixed-wing vehicle that flies to waypoint markers" width="160"/><br/><sub>PyFlyt/Fixedwing-Waypoints-v5</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/rocket_landing.html"><img src="readme_assets/posters/rocket_landing.jpg" alt="A rocket that descends to a landing pad" width="160"/><br/><sub>PyFlyt/Rocket-Landing-v5</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/ma_quadx_hover.html"><img src="readme_assets/posters/ma_quadx_hover.jpg" alt="Several quadrotors that each hold a position" width="160"/><br/><sub>MAQuadXHoverEnv</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/ma_fixedwing_dogfight.html"><img src="readme_assets/posters/ma_fixedwing_dogfight.jpg" alt="Two teams of fixed-wing vehicles in a dogfight" width="160"/><br/><sub>MAFixedwingDogfightEnv</sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/quadx_obstacle_avoidance.html"><img src="readme_assets/posters/quadx_obstacle_avoidance.jpg" alt="A quadrotor that flies between grey pillars, seen from above" width="160"/><br/><sub>PyFlyt/QuadX-Obstacle-Avoidance-v0 (unverified)</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/quadx_platform_landing.html"><img src="readme_assets/posters/quadx_platform_landing.jpg" alt="A quadrotor above a grey platform that moves" width="160"/><br/><sub>PyFlyt/QuadX-Platform-Landing-v0 (unverified)</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/multirotor_waypoints.html"><img src="readme_assets/posters/multirotor_waypoints.jpg" alt="An octorotor that flies above a checkered floor" width="160"/><br/><sub>PyFlyt/Multirotor-Waypoints-v0 (unverified)</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/multirotor_rotor_fault.html"><img src="readme_assets/posters/multirotor_rotor_fault.jpg" alt="A hexarotor above the floor" width="160"/><br/><sub>PyFlyt/Multirotor-Rotor-Fault-v0 (unverified)</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/fixedwing_thermal_soaring.html"><img src="readme_assets/posters/fixedwing_thermal_soaring.jpg" alt="A glider with blue wing tips in a banked turn" width="160"/><br/><sub>PyFlyt/Fixedwing-Thermal-Soaring-v0 (unverified)</sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/rocket_landing_wind.html"><img src="readme_assets/posters/rocket_landing_wind.jpg" alt="A yellow rocket that descends in wind toward a grey pad" width="160"/><br/><sub>PyFlyt/Rocket-Landing-Wind-v0 (unverified)</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/airship_station_keeping.html"><img src="readme_assets/posters/airship_station_keeping.jpg" alt="An airship that holds a point above the floor" width="160"/><br/><sub>PyFlyt/Airship-Station-Keeping-v0 (unverified)</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/ma_quadx_formation.html"><img src="readme_assets/posters/ma_quadx_formation.jpg" alt="Four quadrotors in a square that fly together" width="160"/><br/><sub>MAQuadXFormationEnv (unverified)</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/ma_quadx_pursuit_evasion.html"><img src="readme_assets/posters/ma_quadx_pursuit_evasion.jpg" alt="Two quadrotors that fly toward a third quadrotor" width="160"/><br/><sub>MAQuadXPursuitEvasionEnv (unverified)</sub></a></td>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/ma_quadx_slung_load.html"><img src="readme_assets/posters/ma_quadx_slung_load.jpg" alt="Two quadrotors that carry a ball on ropes" width="160"/><br/><sub>MAQuadXSlungLoadEnv (unverified)</sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="https://jjshoots.github.io/PyFlyt/2.0.0a1/environments/ma_relay_scout.html"><img src="readme_assets/posters/ma_relay_scout.jpg" alt="An airship and two small quadrotors that fly to targets" width="160"/><br/><sub>MARelayScoutEnv (unverified)</sub></a></td>
  </tr>
</table>
