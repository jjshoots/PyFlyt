# Environments

PyFlyt supplies 8 Gymnasium environments and 2 PettingZoo environments.
Each environment page has the same sections: Config, observation space, action space, reward, termination and info keys.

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
environments/ma_quadx_hover
environments/ma_fixedwing_dogfight
```

## Gymnasium environments

`import PyFlyt.gym_envs` registers these ids with [Gymnasium](https://gymnasium.farama.org/).

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} PyFlyt/QuadX-Hover-v5
:link: environments/quadx_hover
:link-type: doc
:img-top: _static/clips/quadx_hover.jpg
:img-alt: A quadrotor that holds a point above the floor

Hold a quadrotor at one point.
:::

:::{grid-item-card} PyFlyt/QuadX-Waypoints-v5
:link: environments/quadx_waypoints
:link-type: doc
:img-top: _static/clips/quadx_waypoints.jpg
:img-alt: A small red quadrotor that flies above a checkered floor

Fly a quadrotor to a sequence of waypoints.
:::

:::{grid-item-card} PyFlyt/QuadX-Gates-v4
:link: environments/quadx_gates
:link-type: doc
:img-top: _static/clips/quadx_gates.jpg
:img-alt: A quadrotor near a green gate and a yellow gate

Fly a quadrotor through gates with camera images.
:::

:::{grid-item-card} PyFlyt/QuadX-Pole-Balance-v5
:link: environments/quadx_pole_balance
:link-type: doc
:img-top: _static/clips/quadx_pole_balance.jpg
:img-alt: A quadrotor that balances a vertical pole

Hold a point and balance a pole on the quadrotor.
:::

:::{grid-item-card} PyFlyt/QuadX-Pole-Waypoints-v5
:link: environments/quadx_pole_waypoints
:link-type: doc
:img-top: _static/clips/quadx_pole_waypoints.jpg
:img-alt: A quadrotor that balances a thin vertical pole while it flies

Fly to waypoints and balance a pole.
:::

:::{grid-item-card} PyFlyt/QuadX-Ball-In-Cup-v5
:link: environments/quadx_ball_in_cup
:link-type: doc
:img-top: _static/clips/quadx_ball_in_cup.jpg
:img-alt: A quadrotor with a red cup and a ball on a string

Swing a ball into a cup on the quadrotor.
:::

:::{grid-item-card} PyFlyt/Fixedwing-Waypoints-v5
:link: environments/fixedwing_waypoints
:link-type: doc
:img-top: _static/clips/fixedwing_waypoints.jpg
:img-alt: A fixed-wing plane with blue wing tips in flight

Fly a fixed-wing plane to a sequence of waypoints.
:::

:::{grid-item-card} PyFlyt/Rocket-Landing-v5
:link: environments/rocket_landing
:link-type: doc
:img-top: _static/clips/rocket_landing.jpg
:img-alt: A yellow rocket that descends high above the floor

Land a rocket on a pad.
:::

::::

```python
import gymnasium

from PyFlyt.gym_envs import QuadXHoverEnvConfig

env = gymnasium.make(
    "PyFlyt/QuadX-Hover-v5",
    config=QuadXHoverEnvConfig(sparse_reward=True),
    render_mode=None,
)
observation, info = env.reset(seed=0)
action = env.action_space.sample()
observation, reward, termination, truncation, info = env.step(action)
env.close()
```

## PettingZoo environments

The multi-agent environments use the parallel API of [PettingZoo](https://pettingzoo.farama.org/).
They have no registry id. Make them from their class in `PyFlyt.pz_envs`.

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} MAQuadXHoverEnv
:link: environments/ma_quadx_hover
:link-type: doc
:img-top: _static/clips/ma_quadx_hover.jpg
:img-alt: Four quadrotors that each hold a point

Many quadrotors each hold a point.
:::

:::{grid-item-card} MAFixedwingDogfightEnv
:link: environments/ma_fixedwing_dogfight
:link-type: doc
:img-top: _static/clips/ma_fixedwing_dogfight.jpg
:img-alt: Two teams of fixed-wing planes in flight

Two teams of fixed-wing planes fight.
:::

::::

```python
from PyFlyt.pz_envs import MAQuadXHoverEnv, MAQuadXHoverEnvConfig

env = MAQuadXHoverEnv(MAQuadXHoverEnvConfig(sparse_reward=True))
observations, infos = env.reset(seed=0)
actions = {agent: env.action_space(agent).sample() for agent in env.agents}
observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

## Rules for each environment

| Topic | Rule |
| --- | --- |
| Arguments | An environment accepts 2 arguments: a `config` and a `render_mode`. Each parameter of the task is a field of the Config. A `config` of a different class raises `TypeError`. |
| Default Config | The `config` argument is optional. If you do not give it, the environment uses the default Config of its class. |
| Render mode | A Gymnasium environment accepts `None`, `"human"` (the PyBullet window) or `"rgb_array"` (frames from `env.render()`). A PettingZoo environment accepts `None` or `"human"`. |
| Rates | The agent acts at `agent_hz`. One agent step contains `control_hz / agent_hz` control steps. `metadata["render_fps"]` is `agent_hz`. |
| Reset | Each `reset` makes a new Aviary and sets the flight mode. Then it runs 10 control steps before the first observation. A Gymnasium `reset` rejects an unknown option key; a PettingZoo `reset` ignores it. |
| Seed | `reset(seed=...)` seeds the one random generator of the environment. The task, the Randomizer and the simulation use this generator. |
| Info | Each environment has a fixed set of keys in `info`. Each key is present after each `reset` and each `step`. |
| Vehicle | The `drone_config` field sets the vehicle. Its pose must be the default pose: `start_pos` and `start_orn` set the start. If you set the `randomizer` field, it samples a new vehicle for each episode. |
| Simulation | `env.unwrapped.aviary` is the Aviary of the current episode. |

The [environment Configs page](concepts/env_configs) explains the design.
If you have code for PyFlyt 1.0, read the [migration guide](migration). The ids are the same, but the constructor arguments are different.
