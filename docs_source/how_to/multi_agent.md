# Run a multi-agent environment

This guide shows how to run and change the PettingZoo environments of PyFlyt.
The environments are in `PyFlyt.pettingzoo_envs`.

They use the PettingZoo [parallel API](https://pettingzoo.farama.org/api/parallel/).
All live agents act in each agent step.
The observations, the rewards and the flags are dicts with the agent name as the key.

| Environment | Config | Task |
| --- | --- | --- |
| [`MAQuadXHoverEnv`](../environments/ma_quadx_hover) | `MAQuadXHoverEnvConfig` | Each quadrotor stays at its own point. |
| [`MAFixedwingDogfightEnv`](../environments/ma_fixedwing_dogfight) | `MAFixedwingDogfightEnvConfig` | 2 teams of fixed-wing vehicles fight. |

The environments in the next table are unverified environments. No trained policy confirms that an agent can learn their tasks.

| Environment | Config | Task |
| --- | --- | --- |
| [`MAQuadXFormationEnv`](../environments/ma_quadx_formation) | `MAQuadXFormationEnvConfig` | The quadrotors keep a shape and fly it through waypoints. |
| [`MAQuadXPursuitEvasionEnv`](../environments/ma_quadx_pursuit_evasion) | `MAQuadXPursuitEvasionEnvConfig` | Pursuer quadrotors try to come near one evader quadrotor. |
| [`MAQuadXSlungLoadEnv`](../environments/ma_quadx_slung_load) | `MAQuadXSlungLoadEnvConfig` | A team of quadrotors carries one payload on tethers to a goal. |
| [`MARelayScoutEnv`](../environments/ma_relay_scout) | `MARelayScoutEnvConfig` | An airship relay and quadrotor scouts go to targets as one team. |

## Run one episode

1. Make the environment from its Config and a render mode.
2. Call `reset`.
3. Give one action for each agent in `env.agents` until the list is empty.

```python
import numpy as np

from PyFlyt.pettingzoo_envs import MAQuadXHoverEnv, MAQuadXHoverEnvConfig

env = MAQuadXHoverEnv(MAQuadXHoverEnvConfig(), render_mode=None)
observations, infos = env.reset(seed=0)
print(env.agents)  # ['uav_0', 'uav_1', 'uav_2', 'uav_3']

while env.agents:
    # put your policies here
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)

env.close()
```

`config.instantiate(render_mode)` returns the same environment.
The only render mode opens the PyBullet window. Use `render_mode=None` for a headless run.

The agent names are `uav_0`, `uav_1` and so on, in the order of the vehicles in the Aviary.
After termination or truncation, an agent goes out of `env.agents`.
Its vehicle stays in the simulation and receives an action of zeros.

## Set the number and the spawn poses of the vehicles

In the QuadX environments, the number of agents is the number of spawn positions.
Give one entry in `start_orn` for each entry in `start_pos`. If the lengths are different, the Config raises an error.

```python
config = MAQuadXHoverEnvConfig(
    start_pos=[(0.0, 0.0, 1.0), (0.0, 2.0, 1.0)],
    start_orn=[(0.0, 0.0, 0.0), (0.0, 0.0, np.pi / 2)],
    flight_dome_size=5.0,
    max_duration_seconds=5.0,
)
env = config.instantiate()
observations, infos = env.reset(seed=0)
print(env.agents, observations["uav_0"].shape)
env.close()
```

In the dogfight environment, there are 2 teams of `team_size` vehicles.
The environment samples the spawn poses on each `reset`.

```python
from PyFlyt.pettingzoo_envs import MAFixedwingDogfightEnvConfig

env = MAFixedwingDogfightEnvConfig(team_size=1, flatten_observation=False).instantiate()
observations, infos = env.reset(seed=0)
print(sorted(observations["uav_0"]))  # ['others', 'self']
print(infos["uav_0"])
env.close()
```

## Change or randomize the vehicle

Each agent flies one entry of `vehicle_pool`.
If an entry is a Randomizer, each agent gets its own sample on each `reset`.

```python
from PyFlyt.base import Randomizer, ScaledConfig
from PyFlyt.core.vehicles import QUADX_CF2X

randomizer = Randomizer(
    base=QUADX_CF2X,
    rules={"rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1)},
)
env = MAQuadXHoverEnvConfig(vehicle_pool=(randomizer,)).instantiate()
env.reset(seed=0)

coefs = [vehicle.rotors.rotors[0].thrust_coef for vehicle in env.aviary.config.drones]
print(len(set(coefs)))  # 4: each agent has a different vehicle
env.close()
```

## Read the simulation

`env.aviary` is the Aviary of the current episode. It has one vehicle for each agent.
`env.agent_name_mapping` gives the index of the vehicle of an agent.

```python
env = MAQuadXHoverEnvConfig().instantiate()
env.reset(seed=0)
index = env.agent_name_mapping["uav_2"]
print(env.aviary.state(index)[3])  # the position of uav_2
env.close()
```

## Use the AEC API

Use the conversion functions of PettingZoo. They work on each parallel environment.

```python
from pettingzoo.utils import parallel_to_aec

aec_env = parallel_to_aec(MAQuadXHoverEnvConfig().instantiate())
aec_env.reset(seed=0)
print(aec_env.agent_selection)
aec_env.close()
```

## Write a multi-agent task

`MAPyFlytBaseEnv` supplies `reset` and `step`, as `PyFlytBaseEnv` does for Gymnasium.
`MAQuadXFleetEnv` and `MAFixedwingBaseEnv` add the action space of one vehicle type.
`MAQuadXBaseEnv` adds the spawn poses of `MAQuadXEnvConfig` to `MAQuadXFleetEnv`.
A QuadX task that samples its own spawn poses derives from `MAQuadXFleetEnv` and `MAQuadXFleetEnvConfig`.
Implement these hooks in your environment class:

| Hook | Your task |
| --- | --- |
| `observation_space(agent)` | Return the observation space of an agent. |
| `spawn_poses()` | Return the `(n, 3)` spawn positions and orientations. The QuadX base reads them from the Config. |
| `compute_observation_by_id(agent_id)` | Return the observation of one agent. |
| `compute_term_trunc_reward_by_id(agent_id)` | Return `(termination, truncation, reward)` of one agent. Set the fields of `self.infos[agent_id]`. |

On a failure of an agent, call `self.mark_failure(agent_id)`. The base then sets the reward of that agent to `failure_penalty` at the end of the agent step.
These hooks are optional: `configure_drone`, `uses_camera`, `post_spawn`, `reset_task`, `update_states`, `actions_to_setpoints` and `post_step`.
`MAQuadXHoverEnv` is the smallest complete example.
The [PettingZoo reference](../reference/pettingzoo_envs) describes each hook.
