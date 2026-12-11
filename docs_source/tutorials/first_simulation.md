# Fly your first simulation

In this tutorial, you put a quadrotor in a simulation, command it and read its state.
The simulator is in the package `PyFlyt.core`.

## Start a simulation

1. Make a new file with the name `first_simulation.py`.
2. Add this code.

   ```python
   import numpy as np

   from PyFlyt.core import AviaryConfig
   from PyFlyt.core.vehicles import QUADX_CF2X

   # the Config describes the simulation
   config = AviaryConfig(drones=[QUADX_CF2X], render=False)

   # the Aviary is the live simulation
   aviary = config.instantiate()

   # flight mode 7 is position control
   aviary.set_mode(7)

   # 120 control steps are 1 second
   for _ in range(120):
       aviary.step()

   print(aviary.state(0)[3])
   ```

3. Run the file.
4. Make sure that the output is a position near `(0, 0, 1)`.

The code does 4 things:

- `QUADX_CF2X` is a preset. It is the Config of a Crazyflie 2.x quadrotor with a spawn pose at `(0, 0, 1)`.
- `AviaryConfig` is the root of the config tree. It holds the vehicles and the physics rate.
- `instantiate()` builds the Aviary. The Aviary owns the PyBullet client and the vehicles.
- `step()` moves the simulation forward by 1 control step. Here, a control step is 1/120 s.

The simulation is headless.
To open the PyBullet window on your computer, change `render=False` to `render=True`.

## Command the vehicle

In flight mode 7, the setpoint is `(x, y, r, z)`: the position in m, the yaw angle `r` in rad and the height in m.
When you select a flight mode, the vehicle sets the setpoint to its current pose.
Thus the quadrotor stayed in its position in the first part.

1. Add this code to the end of the file.

   ```python
   aviary.set_setpoint(0, np.array([1.0, 0.0, 0.0, 2.0]))
   for _ in range(480):
       aviary.step()

   print(aviary.state(0)[3])
   ```

2. Run the file.
3. Make sure that the second output is a position near `(1.1, 0.0, 2.0)`.

After 4 s, the vehicle is at the setpoint height, but it is past the setpoint in x. It stops at `(1, 0, 2)` in approximately 10 s.
The [flight modes page](../reference/flight_modes) tells how the vehicle holds a height.

The vehicle keeps a setpoint until you give a new setpoint.

## Read the state

`aviary.state(0)` is the state of vehicle 0.
The state is an array with the shape `(4, 3)`.

| Row | Content | Reference frame |
| --- | --- | --- |
| 0 | Angular velocity | Body frame |
| 1 | Orientation as Euler angles: roll, pitch, yaw | Ground frame |
| 2 | Linear velocity | Body frame |
| 3 | Position | Ground frame |

`aviary.aux_state(0)` is the auxiliary state of vehicle 0.
For a quadrotor, the auxiliary state is the throttle of each of the 4 rotors.

1. Add this code to the end of the file.

   ```python
   ang_vel, ang_pos, lin_vel, lin_pos = aviary.state(0)
   print(lin_vel)
   print(aviary.aux_state(0))

   aviary.disconnect()
   ```

2. Run the file.
3. Make sure that the last output has 4 values.

`disconnect()` closes the PyBullet client.
Call it at the end of each simulation.

## Result

You made an `AviaryConfig`, built an Aviary from it and flew a quadrotor to a setpoint.
The page [Flight modes and state](../reference/flight_modes) lists each flight mode of each vehicle.

## Next

[Run your first environment](first_environment).
