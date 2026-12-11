# Presets

A preset is a complete vehicle Config that PyFlyt supplies.
Each preset has a builder function, which returns a new Config, and a constant, which holds one Config.

The build generates this table from `PyFlyt.core.vehicles.presets`.

```{pyflyt-presets}
QUADX_CF2X: A small quadrotor, a model of the Crazyflie 2.x. It has 4 rotors in an X.
HEX_X: A hexarotor with 6 rotors in an X, all in one plane.
OCT_X: An octorotor with 8 rotors in an X, all in one plane.
COAX_X8: An octorotor with 4 arms. Each arm has 2 rotors, one above the other, that turn in opposite directions.
Y6: A hexarotor with 3 arms, 120 degrees apart. Each arm has 2 rotors, one above the other, that turn in opposite directions.
QUADPLANE_DEFAULT: A plane that can also hover. It has 4 lift rotors for vertical flight, 1 cruise rotor for forward flight and a fixed wing.
AIRSHIP_DEFAULT: An airship that almost floats in the air. It has 2 thrusters that tilt to push forward or up.
FIXEDWING_DEFAULT: A small plane with a fixed wing, a tail and 1 motor.
ACROWING: A small plane for aerobatics. It has the same layout as `FIXEDWING_DEFAULT` with different wing and tail parameters.
GLIDER: The plane of `FIXEDWING_DEFAULT` with no motor. It starts at 15 m/s.
ROCKET_DEFAULT: A rocket at 1:10 scale. It has 1 main engine (the booster) on a gimbal that tilts it, and 4 small fins near the top (the finlets).
```

The multirotor names give the rotor layout:

- CF2X: the Crazyflie 2.x, a small commercial quadrotor, in the X layout.
- Quad-X, hex-X and oct-X: 4, 6 or 8 rotors in one plane. The X layout has no arm on the x axis of the body frame: the front of the vehicle is between 2 arms.
- Coaxial X8: the arms of a quad-X, with 2 rotors on each arm, 8 in total.
- Y6: 3 arms, as the letter Y, with 2 rotors on each arm, 6 in total.
- Coaxial: 2 rotors on one arm, one above the other. They turn in opposite directions.

`QUADX_CF2X`, `FIXEDWING_DEFAULT`, `ACROWING` and `ROCKET_DEFAULT` have the parameters of the same vehicles in PyFlyt 1.0.
The other multirotor presets use the rotors and the flight controller gains of `QUADX_CF2X`.

A Config is frozen, thus it is safe to use the constant in many places.
To make a different vehicle, call `replace` on the constant.

```python
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.vehicles.presets import HEX_X, quadx_cf2x

print(quadx_cf2x() == QUADX_CF2X)  # True
slow = QUADX_CF2X.replace({"control_hz": 60})
print(slow.control_hz, len(HEX_X.rotors.rotors))  # 60 6
```

The presets module also supplies one vehicle pool, `MORPHOLOGY_FRAMES`, with the builder `morphology_frames()`.
A vehicle pool is a tuple of vehicle Configs or Randomizers, for the `vehicle_pool` field of an environment Config.
`MORPHOLOGY_FRAMES` holds 5 randomized multirotors with 4 to 8 rotors.
It is the default `vehicle_pool` of `PyFlyt/Multirotor-Waypoints-v0`.

```python
from PyFlyt.core.vehicles import MORPHOLOGY_FRAMES

print(len(MORPHOLOGY_FRAMES))  # 5
```

The [flight modes page](flight_modes.md) gives the setpoint of each built-in flight mode.
