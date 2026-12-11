# Run your first environment

In this tutorial, you run an episode of a Gymnasium environment and then change its Config.
The environments are in the package `PyFlyt.gymnasium_envs`.

## Run an episode

1. Make a new file with the name `first_environment.py`.
2. Add this code.

   ```python
   import gymnasium

   import PyFlyt.gymnasium_envs  # noqa: F401, the import registers the environments

   env = gymnasium.make("PyFlyt/QuadX-Hover-v5")
   observation, info = env.reset(seed=0)

   termination, truncation = False, False
   while not (termination or truncation):
       action = env.action_space.sample()  # put your policy here
       observation, reward, termination, truncation, info = env.step(action)

   print(info)
   env.close()
   ```

3. Run the file.
4. Make sure that the output is a dict with the keys `out_of_bounds`, `env_complete` and `collision`.

The import of `PyFlyt.gymnasium_envs` registers each environment with [Gymnasium](https://gymnasium.farama.org/).
The random policy does not hold the quadrotor in the air.
Thus the episode ends with a termination, and one key of `info` is `True`.

## Change the Config

An environment takes 2 arguments: a `config` and a `render_mode`.
Each parameter of the task is a field of the Config.

1. Add this code to the end of the file.

   ```python
   from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

   config = QuadXHoverEnvConfig(sparse_reward=True, flight_dome_size=5.0, agent_hz=30)
   env = gymnasium.make("PyFlyt/QuadX-Hover-v5", config=config)
   observation, info = env.reset(seed=0)
   print(observation.shape)
   env.close()
   ```

2. Run the file.
3. Make sure that the new output is `(21,)`.

The 21 values are the angular velocity (3), the orientation quaternion (4), the linear velocity (3) and the position (3).
Then come the previous action (4) and the throttle of each rotor (4).
The [observation section of the environment page](../environments/quadx_hover.md#observation-space) gives each value.
Set `angle_representation="euler"` to get 3 Euler angles in place of the quaternion: the shape is then `(20,)`.

## See a Config reject a bad value

A Config examines its values when you make it.
If a value is bad, the Config raises an error that names the field.

1. Add this code to the end of the file.

   ```python
   import pydantic

   try:
       QuadXHoverEnvConfig(agent_hz=50)
   except pydantic.ValidationError as error:
       print(error)
   ```

2. Run the file.
3. Make sure that the message contains `agent_hz` and `control_hz`.

The message says that `agent_hz` (50) must divide the `control_hz` of the vehicle (120).
`control_hz` is the {term}`control step` rate, a field of the vehicle Config. The preset `QUADX_CF2X`, a Crazyflie 2.X quadrotor, sets 120.
To change it, give a changed vehicle: `vehicle_pool=(QUADX_CF2X.replace({"control_hz": 240}),)`.
The {term}`physics step` rate is `physics_hz` of the {term}`Aviary`, 240 Hz.

## Get frames

The render mode is not a field of the Config.
It is the second argument of the environment.

1. Add this code to the end of the file.

   ```python
   env = gymnasium.make("PyFlyt/QuadX-Hover-v5", render_mode="rgb_array")
   env.reset(seed=0)
   frame = env.render()
   print(frame.shape)
   env.close()
   ```

2. Run the file.
3. Make sure that the output is `(480, 480, 3)`.

The frame has 3 channels: red, green and blue.

This render mode is headless.
To open the PyBullet window on your computer, use the render mode `"human"`.

## Result

You ran an episode, changed the task with a Config and got a frame from the environment.
The [Environments](../environments) section describes each environment.

## Next

- **Use the environments:** read the [Environments](../environments) section and the [how-to guides](../how_to). For example, [Write a custom environment](../how_to/custom_environment) adds a task.
- **Build simulations and vehicles:** do [Fly your first simulation](first_simulation), then [Build your first vehicle](first_vehicle).
