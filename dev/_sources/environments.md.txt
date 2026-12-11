# Environments

PyFlyt supplies 16 Gymnasium environments and 6 PettingZoo environments.
12 of them are unverified environments: 8 Gymnasium environments and 4 PettingZoo environments. Each unverified environment has the mark Unverified on its card and on its page.
Each environment page has the same sections: Config, observation space, action space, reward, termination and info keys.
The [performance page](reference/performance) gives the steps per second of an environment.

## Names and versions

A Gymnasium id has the form `PyFlyt/<Task>-v<N>`.
The version `N` increases when the behaviour of the environment changes.
Each task of PyFlyt 1.0 has its PyFlyt 1.0 version plus 1.
The versions are not all equal, because each task had its own version in PyFlyt 1.0.
For example, `PyFlyt/QuadX-Hover-v4` became `PyFlyt/QuadX-Hover-v5`, and `PyFlyt/QuadX-Gates-v3` became `PyFlyt/QuadX-Gates-v4`.
A task that is new in PyFlyt 2.0 starts at `v0`.

The PettingZoo environments have no id. Their names start with `MA`, for multi-agent, and `metadata["name"]` holds the version.
PyFlyt 1.0 had 2 PettingZoo environments at version 2, `MAQuadXHoverEnvV2` and `MAFixedwingDogfightEnvV2`. Thus their PyFlyt 2.0 names end in `v3`, for example `ma_quadx_hover_v3`.

## Rules for each environment

| Topic | Rule |
| --- | --- |
| Arguments | An environment accepts 2 arguments: a `config` and a `render_mode`. Each parameter of the task is a field of the Config. A `config` of a different class raises `TypeError`. |
| Default Config | The `config` argument is optional. If you do not give it, the environment uses the default Config of its class. |
| Render mode | A Gymnasium environment accepts `None`, `"human"` (the PyBullet window) or `"rgb_array"` (frames from `env.render()`). A PettingZoo environment accepts `None` or `"human"`, and raises an error for each other value. |
| Rates | The agent acts at `agent_hz`. One agent step contains `env_step_ratio` control steps: `env_step_ratio` is the `control_hz` of the vehicle divided by `agent_hz`, a property of the Config. `metadata["render_fps"]` is `agent_hz`. |
| Reset | Each `reset` makes a new Aviary and sets the flight mode. Then it runs 10 control steps before the first observation. A Gymnasium `reset` rejects an unknown option key; a PettingZoo `reset` ignores it. |
| Seed | `reset(seed=...)` seeds the one random generator of the environment. The task, the Randomizer and the simulation use this generator. |
| Info | Each environment has a fixed set of keys in `info`. Each key is present after each `reset` and each `step`. |
| Failure | A crash or a limit ends the episode with a termination. The page of each environment gives the penalty and the events in its termination table. |
| Vehicle | The `vehicle_pool` field sets the vehicles. Each entry is a vehicle Config or a Randomizer. Each episode uses one entry. Each pose must be the default pose: `start_pos` and `start_orn` set the start. |
| Simulation | `env.unwrapped.aviary` is the Aviary of the current episode. |

The [environment Configs page](concepts/env_configs) explains the design.
If you have code for PyFlyt 1.0, read the [migration guide](migration). The constructor arguments are different.

```{toctree}
:hidden:
environments/quadx_hover
environments/quadx_waypoints
environments/quadx_gates
environments/quadx_pole_balance
environments/quadx_pole_waypoints
environments/quadx_ball_in_cup
environments/fixedwing_waypoints
environments/rocket_landing
environments/quadx_obstacle_avoidance
environments/quadx_platform_landing
environments/multirotor_waypoints
environments/multirotor_rotor_fault
environments/fixedwing_thermal_soaring
environments/quadplane_transition
environments/rocket_landing_wind
environments/airship_station_keeping
environments/ma_quadx_hover
environments/ma_fixedwing_dogfight
environments/ma_quadx_formation
environments/ma_quadx_pursuit_evasion
environments/ma_quadx_slung_load
environments/ma_relay_scout
```

## Gymnasium environments

`import PyFlyt.gymnasium_envs` registers these ids with [Gymnasium](https://gymnasium.farama.org/).

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} [PyFlyt/QuadX-Hover-v5](environments/quadx_hover)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadx_hover.jpg
:img-alt: A quadrotor that holds a point above the floor

Hold a quadrotor at one point.
:::

:::{grid-item-card} [PyFlyt/QuadX-Waypoints-v5](environments/quadx_waypoints)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadx_waypoints.jpg
:img-alt: A small red quadrotor that flies above a checkered floor

Fly a quadrotor to a sequence of waypoints.
:::

:::{grid-item-card} [PyFlyt/QuadX-Gates-v4](environments/quadx_gates)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadx_gates.jpg
:img-alt: A quadrotor near a green gate and a yellow gate

Fly a quadrotor through gates with camera images.
:::

:::{grid-item-card} [PyFlyt/QuadX-Pole-Balance-v5](environments/quadx_pole_balance)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadx_pole_balance.jpg
:img-alt: A quadrotor that balances a vertical pole

Hold a point and balance a pole on the quadrotor.
:::

:::{grid-item-card} [PyFlyt/QuadX-Pole-Waypoints-v5](environments/quadx_pole_waypoints)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadx_pole_waypoints.jpg
:img-alt: A quadrotor that balances a thin vertical pole while it flies

Fly to waypoints and balance a pole.
:::

:::{grid-item-card} [PyFlyt/QuadX-Ball-In-Cup-v5](environments/quadx_ball_in_cup)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadx_ball_in_cup.jpg
:img-alt: A quadrotor with a red cup and a ball on a string

Swing a ball into a cup on the quadrotor.
:::

:::{grid-item-card} [PyFlyt/Fixedwing-Waypoints-v5](environments/fixedwing_waypoints)
:class-card: pyflyt-env-card
:img-top: _static/clips/fixedwing_waypoints.jpg
:img-alt: A fixed-wing plane with blue wing tips in flight

Fly a fixed-wing plane to a sequence of waypoints.
:::

:::{grid-item-card} [PyFlyt/Rocket-Landing-v5](environments/rocket_landing)
:class-card: pyflyt-env-card
:img-top: _static/clips/rocket_landing.jpg
:img-alt: A yellow rocket that descends high above the floor

Land a rocket on a pad.
:::

::::

### Unverified Gymnasium environments

The environments below are unverified environments.
No trained policy confirms that an agent can learn their tasks.
A later release can change the task of an unverified environment.

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} [PyFlyt/QuadX-Obstacle-Avoidance-v0](environments/quadx_obstacle_avoidance)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadx_obstacle_avoidance.jpg
:img-alt: A quadrotor that flies between grey pillars, seen from above
:footer: Unverified
:class-footer: pyflyt-card-unverified

Fly a quadrotor to a goal through pillars, with a depth image from the onboard camera.
:::

:::{grid-item-card} [PyFlyt/QuadX-Platform-Landing-v0](environments/quadx_platform_landing)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadx_platform_landing.jpg
:img-alt: A quadrotor above a grey platform that moves
:footer: Unverified
:class-footer: pyflyt-card-unverified

Land a quadrotor on a platform that moves.
:::

:::{grid-item-card} [PyFlyt/Multirotor-Waypoints-v0](environments/multirotor_waypoints)
:class-card: pyflyt-env-card
:img-top: _static/clips/multirotor_waypoints.jpg
:img-alt: An octorotor that flies above a checkered floor
:footer: Unverified
:class-footer: pyflyt-card-unverified

Fly a different multirotor to waypoints in each episode.
:::

:::{grid-item-card} [PyFlyt/Multirotor-Rotor-Fault-v0](environments/multirotor_rotor_fault)
:class-card: pyflyt-env-card
:img-top: _static/clips/multirotor_rotor_fault.jpg
:img-alt: A hexarotor above the floor
:footer: Unverified
:class-footer: pyflyt-card-unverified

Hold a hexarotor at its spawn point. One rotor stops at a random time.
:::

:::{grid-item-card} [PyFlyt/Fixedwing-Thermal-Soaring-v0](environments/fixedwing_thermal_soaring)
:class-card: pyflyt-env-card
:img-top: _static/clips/fixedwing_thermal_soaring.jpg
:img-alt: A glider with blue wing tips in a banked turn
:footer: Unverified
:class-footer: pyflyt-card-unverified

Fly a glider that has no motor. Find thermals and climb in them to stay in the air.
:::

:::{grid-item-card} [PyFlyt/Quadplane-Transition-v0](environments/quadplane_transition)
:class-card: pyflyt-env-card
:img-top: _static/clips/quadplane.jpg
:img-alt: A quadplane that hovers on its lift rotors
:footer: Unverified
:class-footer: pyflyt-card-unverified

Take off from a pad, fly 2 waypoints on the wing, and land on the pad.
:::

:::{grid-item-card} [PyFlyt/Rocket-Landing-Wind-v0](environments/rocket_landing_wind)
:class-card: pyflyt-env-card
:img-top: _static/clips/rocket_landing_wind.jpg
:img-alt: A yellow rocket that descends in wind toward a grey pad
:footer: Unverified
:class-footer: pyflyt-card-unverified

Land a rocket on a pad at the origin. A new wind field blows in each episode.
:::

:::{grid-item-card} [PyFlyt/Airship-Station-Keeping-v0](environments/airship_station_keeping)
:class-card: pyflyt-env-card
:img-top: _static/clips/airship_station_keeping.jpg
:img-alt: An airship that turns into the wind and holds a point above the floor
:footer: Unverified
:class-footer: pyflyt-card-unverified

Hold an airship near a fixed point in a gusty wind.
:::

::::

## PettingZoo environments

The multi-agent environments use the parallel API of [PettingZoo](https://pettingzoo.farama.org/).
They have no registry id. Make them from their class in `PyFlyt.pettingzoo_envs`.

```python
from PyFlyt.pettingzoo_envs import MAQuadXHoverEnv, MAQuadXHoverEnvConfig

env = MAQuadXHoverEnv(MAQuadXHoverEnvConfig(sparse_reward=True))
observations, infos = env.reset(seed=0)
actions = {agent: env.action_space(agent).sample() for agent in env.agents}
observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} [MAQuadXHoverEnv](environments/ma_quadx_hover)
:class-card: pyflyt-env-card
:img-top: _static/clips/ma_quadx_hover.jpg
:img-alt: Four quadrotors that each hold a point

Many quadrotors each hold a point.
:::

:::{grid-item-card} [MAFixedwingDogfightEnv](environments/ma_fixedwing_dogfight)
:class-card: pyflyt-env-card
:img-top: _static/clips/ma_fixedwing_dogfight.jpg
:img-alt: Two teams of fixed-wing planes in flight

Two teams of fixed-wing planes fight.
:::

::::

### Unverified PettingZoo environments

The environments below are unverified environments.
No trained policy confirms that an agent can learn their tasks.
A later release can change the task of an unverified environment.

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} [MAQuadXFormationEnv](environments/ma_quadx_formation)
:class-card: pyflyt-env-card
:img-top: _static/clips/ma_quadx_formation.jpg
:img-alt: Four quadrotors in a square that fly together
:footer: Unverified
:class-footer: pyflyt-card-unverified

The quadrotors keep the shape of their spawn positions while the centre flies to waypoints.
:::

:::{grid-item-card} [MAQuadXPursuitEvasionEnv](environments/ma_quadx_pursuit_evasion)
:class-card: pyflyt-env-card
:img-top: _static/clips/ma_quadx_pursuit_evasion.jpg
:img-alt: Two quadrotors that fly toward a third quadrotor
:footer: Unverified
:class-footer: pyflyt-card-unverified

Pursuer quadrotors try to come near one evader quadrotor.
:::

:::{grid-item-card} [MAQuadXSlungLoadEnv](environments/ma_quadx_slung_load)
:class-card: pyflyt-env-card
:img-top: _static/clips/ma_quadx_slung_load.jpg
:img-alt: Two quadrotors that carry a ball on ropes to a green sphere
:footer: Unverified
:class-footer: pyflyt-card-unverified

A team of quadrotors carries one payload on tethers to a goal.
:::

:::{grid-item-card} [MARelayScoutEnv](environments/ma_relay_scout)
:class-card: pyflyt-env-card
:img-top: _static/clips/ma_relay_scout.jpg
:img-alt: An airship and two small quadrotors that fly to targets
:footer: Unverified
:class-footer: pyflyt-card-unverified

An airship relay and quadrotor scouts go to targets as one team.
:::

::::
