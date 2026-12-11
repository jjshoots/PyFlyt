# Vehicles

A vehicle is a `DroneConfig` subclass that contains component Configs, and the `DroneInstance` that the Config builds.

The classes are in `PyFlyt.core.vehicles`.
The prose of these pages says "vehicle". The API uses the name `drone` for a vehicle: `AviaryConfig.drones`, `DroneConfig` and `aviary.drones`.
The info model `AircraftEnvInfo` also names a vehicle.

```{pyflyt-diagram} vehicle_composition
:alt: The parts of a Multirotor. A setpoint goes through an optional mode controller, then the flight controller, then the mixer, then the Motors component, which applies forces to the PyBullet body. The state goes from PyBullet to the controllers again. Flight mode -1 sends the setpoint to the Motors component directly.

The composition of a `Multirotor` and the path of one control step. Each box names the field of `MultirotorConfig` that describes it. The other vehicle classes have the same structure with different components.
```

## `DroneConfig`

Each vehicle Config has the fields of `DroneConfig`.

```{pyflyt-config} PyFlyt.core.vehicles.DroneConfig
```

The spawn pose is a part of the Config.
Thus the hash of a simulation includes the spawn pose of each vehicle.
`with_pose(start_pos, start_orn_euler)` returns a copy of the Config at a new spawn pose.

## The vehicle classes

Each vehicle class adds its components to the fields of `DroneConfig`.

| Config | Instance | Fields that the class adds |
| --- | --- | --- |
| `MultirotorConfig` | `Multirotor` | `rotors`, `mixer`, `controller`, `body`, `rotational_drag_coef`, `pwm_floor` |
| `FixedwingConfig` | `Fixedwing` | `surfaces`, `rotors`, `actuation_map`, `starting_velocity` |
| `RocketConfig` | `Rocket` | `bodies`, `finlets`, `finlet_map`, `boosters`, `gimbal`, `starting_fuel_ratio` |
| `QuadplaneConfig` | `Quadplane` | `lift_rotors`, `cruise_rotors`, `surfaces`, `hover_mixer`, `hover_controller`, `pwm_floor`, `starting_velocity` |
| `AirshipConfig` | `Airship` | `envelope`, `bodies`, `thrusters`, `gimbal` |

The [vehicles reference](../reference/vehicles) lists each field of each class.

## A multirotor is data

One class describes a multirotor with each number of rotors.
For example, a hexacopter is a `MultirotorConfig` with 6 `RotorSpec` entries.

```{pyflyt-config} PyFlyt.core.vehicles.MultirotorConfig
:no-inherited:
```

The mixer maps the `[roll, pitch, yaw, thrust]` command to a command for each rotor.
The `mixer` field accepts 2 Config classes:

- A `SignMixerConfig` holds an explicit matrix.
- A `GeometryMixerConfig` calculates the matrix from the rotor positions in the URDF. It rejects a rotor layout that is not controllable.

The `controller` field holds the flight controller.
If `controller` is `None`, the multirotor has only flight mode `-1`.

## Presets

A preset is a complete vehicle Config that PyFlyt supplies.
The presets are in `PyFlyt.core.vehicles.presets`.
Each preset has a function that returns a new Config, and a constant that holds one Config.
The [presets](../reference/presets) page lists them.

A Config is frozen, thus many objects can share the constant safely.
To make a different vehicle, use `replace` on the constant.

```python
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.vehicles.presets import HEX_X, quadx_cf2x

print(quadx_cf2x() == QUADX_CF2X)  # True

fleet = AviaryConfig(
    drones=[
        QUADX_CF2X.replace({"control_hz": 60}),
        HEX_X.with_pose(start_pos=(2.0, 0.0, 1.0)),
    ]
).instantiate()
fleet.set_mode(7)
for _ in range(60):
    fleet.step()
fleet.disconnect()
```

## Flight modes and setpoints

A flight mode is an integer that selects the meaning of the setpoint.
`aviary.set_mode` selects the flight mode, and `aviary.set_setpoint` gives the setpoint.
`config.builtin_modes()` lists the flight modes that the vehicle supplies.
A [mode controller](controllers) adds one more flight mode.

Each vehicle class has its own flight modes.
The [flight modes](../reference/flight_modes) page gives the setpoint of each flight mode.

```python
import numpy as np

from PyFlyt.core.vehicles import AIRSHIP_DEFAULT, ROCKET_DEFAULT

aviary = AviaryConfig(
    drones=[
        ROCKET_DEFAULT.with_pose(start_pos=(0.0, 0.0, 50.0)),
        AIRSHIP_DEFAULT.with_pose(start_pos=(20.0, 0.0, 15.0)),
    ]
).instantiate()

print(list(ROCKET_DEFAULT.builtin_modes()), list(AIRSHIP_DEFAULT.builtin_modes()))
aviary.set_mode([0, 0])

# rocket: ignition at half throttle; airship: forward and up
aviary.set_setpoint(0, np.array([0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0]))
aviary.set_setpoint(1, np.array([0.6, 0.0, 0.3]))
for _ in range(120):
    aviary.step()

print(aviary.aux_state(0).shape, aviary.aux_state(1).shape)  # (9,) (6,)
aviary.disconnect()
```

## State and auxiliary state

`drone.state`, or `aviary.state(i)`, is a `(4, 3)` array.
Its rows are the angular velocity, the orientation, the linear velocity and the position.
The velocities are in the body frame.
The orientation and the position are in the ground frame.

`drone.aux_state`, or `aviary.aux_state(i)`, is the auxiliary state.
The vehicle joins the state of each component, in the order of its component list.

The [flight modes](../reference/flight_modes) page gives the layout of both arrays for each preset.

## The 5 methods that the Aviary calls

The Aviary operates each vehicle through the same 5 methods.

| Method | When | Operation |
| --- | --- | --- |
| `reset()` | On `aviary.reset()` | Restores the spawn pose. Resets the components and the controllers. |
| `update_control(physics_step)` | Each physics step | Runs the flight controller at `control_hz` |
| `update_physics()` | Each physics step | Applies the forces of each component |
| `update_state()` | Each physics step | Reads `state` from the simulation and joins `aux_state` |
| `update_last(physics_step)` | Each physics step | Takes the camera image at the `fps` of the camera |

## Related pages

- [Components](components) explains the contents of a vehicle Config.
- [Controllers](controllers) explains the flight controller and the mode controllers.
- [Build your first vehicle](../tutorials/first_vehicle) makes a vehicle from data.
- [Build a custom vehicle](../how_to/custom_vehicle) writes a new vehicle class.
