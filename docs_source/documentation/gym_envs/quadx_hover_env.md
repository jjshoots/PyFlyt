# `PyFlyt/QuadX-Hover-v4`

```{figure} https://raw.githubusercontent.com/jjshoots/PyFlyt/master/readme_assets/quadx_hover.gif
    :width: 50%
```

## Task Description

The goal of this environment is to hover a quadrotor drone for as long as possible.

## Usage

```python
import gymnasium
import PyFlyt.gym_envs

env = gymnasium.make("PyFlyt/QuadX-Hover-v4", render_mode="human")

term, trunc = False, False
obs, _ = env.reset()
while not (term or trunc):
    obs, rew, term, trunc, _ = env.step(env.action_space.sample())
env.close()
```

## Training with Stable Baselines3

Install the optional dependency with `pip install stable-baselines3`.
This example runs one PPO rollout without rendering, then uses the updated policy for one episode.
A single rollout is enough to check the setup, but learning to hover takes more training.

```python
import gymnasium
import PyFlyt.gym_envs
from stable_baselines3 import PPO

env = gymnasium.make("PyFlyt/QuadX-Hover-v4")
model = PPO("MlpPolicy", env, device="cpu")
model.learn(total_timesteps=2048)

term, trunc = False, False
obs, _ = env.reset()
while not (term or trunc):
    action, _ = model.predict(obs, deterministic=True)
    obs, rew, term, trunc, _ = env.step(action)
env.close()
```

## Environment Options

```{eval-rst}
.. autoclass:: PyFlyt.gym_envs.quadx_envs.quadx_hover_env.QuadXHoverEnv
```
