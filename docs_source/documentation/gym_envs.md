# Gymnasium Environments

```{figure} https://raw.githubusercontent.com/jjshoots/PyFlyt/master/readme_assets/quadx_waypoint.gif
    :width: 65%
```

Natively, PyFlyt provides various default [Gymnasium](https://gymnasium.farama.org/) environments for testing reinforcement learning algorithms.
Usage is no different to how Gymnasium environments are initialized:

```python
import gymnasium
import PyFlyt.gym_envs # noqa

env = gymnasium.make("PyFlyt/QuadX-Hover-v4", render_mode="human")

term, trunc = False, False
obs, _ = env.reset()
while not (term or trunc):
    obs, rew, term, trunc, _ = env.step(env.action_space.sample())
env.close()
```

```{toctree}
:hidden:
gym_envs/quadx_hover_env
gym_envs/quadx_pole_balance_env
gym_envs/quadx_waypoints_env
gym_envs/quadx_pole_waypoints_env
gym_envs/quadx_ball_in_cup_env
gym_envs/fixedwing_waypoints_env
gym_envs/rocket_landing_env
```
