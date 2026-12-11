# Build your first vehicle

In this tutorial, you build a new quadrotor as a Config and fly it.
You write data only. You do not write a new class.

A multirotor is a `MultirotorConfig`.
It contains a URDF file, one `RotorSpec` for each rotor, a mixer, a flight controller and a drag body.
The {term}`mixer` changes the `[roll, pitch, yaw, thrust]` command of the flight controller into one {term}`pwm` for each rotor: a command from 0 to 1.
A {term}`drag body` is a link that feels only aerodynamic drag. Its Config is a `BoringBodiesConfig`.
This tutorial uses the Crazyflie URDF file that PyFlyt supplies.

## Describe the rotors

1. Make a new file with the name `first_vehicle.py`.
2. Add this code.

   ```python
   import math

   import numpy as np

   from PyFlyt.core import AviaryConfig
   from PyFlyt.core.components import (
       BoringBodiesConfig,
       BoringBodySpec,
       RotorsConfig,
       RotorSpec,
   )
   from PyFlyt.core.vehicles import QUADX_CF2X, GeometryMixerConfig, MultirotorConfig

   THRUST_COEF = 3.16e-10
   TORQUE_COEF = 7.94e-12
   # thrust = thrust_coef * rpm^2, thus each rotor gives 0.5 N at full throttle
   MAX_RPM = math.sqrt(0.5 / THRUST_COEF)


   def rotor(link_id: int, spin: int) -> RotorSpec:
       """Returns the Spec of one rotor."""
       return RotorSpec(
           link_id=link_id,
           thrust_coef=THRUST_COEF,
           torque_coef=spin * TORQUE_COEF,
           max_rpm=MAX_RPM,
       )


   rotors = RotorsConfig(rotors=[rotor(0, -1), rotor(1, -1), rotor(2, +1), rotor(3, +1)])
   print(len(rotors.rotors))
   ```

3. Run the file.
4. Make sure that the output is `4`.

A `RotorSpec` is the data of one rotor.
Its `link_id` names the link of the URDF file that the rotor pushes.
In this URDF file, links 0 to 3 are the propellers.
The sign of `torque_coef` is the direction of the spin.

## Build the vehicle Config

1. Add this code to the end of the file.

   ```python
   my_quad = MultirotorConfig(
       urdf_path="vehicles/cf2x/cf2x.urdf",
       rotors=rotors,
       mixer=GeometryMixerConfig(),
       # use the flight controller of the preset, with its gains
       controller=QUADX_CF2X.controller,
       # link 4 is the body, which has drag only
       body=BoringBodiesConfig(
           bodies=[
               BoringBodySpec(
                   link_id=4,
                   drag_coefs=(3.0, 3.0, 3.0),
                   normal_areas=(4.0e-4, 4.0e-4, 4.0e-4),
               )
           ]
       ),
   )
   print(my_quad.variant, list(my_quad.builtin_modes()))
   ```

2. Run the file.
3. Make sure that the new output is `multirotor [-1, 0, 1, 2, 3, 4, 5, 6, 7]`.

`multirotor` is the {term}`variant` of the Config: the name of its class in its family. The list gives the flight modes.

The Config has 4 parts:

- `urdf_path` is a path in the `models` directory of PyFlyt. For your own URDF file, give an absolute path.
- `GeometryMixerConfig` calculates the mixer from the positions of the rotor links in the URDF file.
- `controller` is the flight controller. It supplies flight modes 0 to 7.
- `body` is a component that applies drag to the body link.
  `drag_coefs` holds the drag coefficients along the x, y and z axes, with no unit.
  `normal_areas` holds the areas that face these axes, in m².
  On each axis, the drag force is `0.5 * 1.225 * drag_coef * normal_area * v²` in N, with `v` the airspeed along that axis in m/s.

## Fly the vehicle

1. Add this code to the end of the file.

   ```python
   aviary = AviaryConfig(drones=[my_quad]).instantiate()
   aviary.set_mode(7)
   aviary.set_setpoint(0, np.array([0.0, 0.0, 0.0, 2.0]))
   for _ in range(480):
       aviary.step()

   print(aviary.state(0)[3])
   aviary.disconnect()
   ```

2. Run the file.
3. Make sure that the last output is a position near `(0, 0, 2)`.

Your vehicle is in the same list as a preset.
The Aviary does not know that the Config is new.

## Result

You built a vehicle from Specs and Configs, and you flew it to a height of 2 m.
You did not change PyFlyt, and you did not register the vehicle.

## Next

To write a new vehicle class with its own control law, read [Build a custom vehicle](../how_to/custom_vehicle).
