# Components

A component is one group of physics elements of a vehicle, such as its rotors or its wings.

Each component module in `PyFlyt.core.components` has 3 classes.

| Class | Example | Role |
| --- | --- | --- |
| **Spec** | `RotorSpec` | One physical element: one rotor. It is frozen data. |
| **Config** | `RotorsConfig` | The full array: a list of Specs and the values that the array shares. It is a member of the `ComponentConfig` variant family. |
| **Instance** | `Motors` | The live component. It stacks the Specs into numpy arrays one time, at construction. |

```python
from PyFlyt.core.components import RotorsConfig, RotorSpec

rotors = RotorsConfig(
    rotors=[
        RotorSpec(link_id=0, thrust_coef=3.16e-10, torque_coef=-7.94e-12, max_rpm=39777.0),
        RotorSpec(link_id=1, thrust_coef=3.16e-10, torque_coef=+7.94e-12, max_rpm=39777.0),
    ]
)
print(len(rotors.rotors), rotors.variant)  # 2 rotors
```

The `link_id` of a Spec names the URDF link on which the element acts.
The URDF holds the geometry and the inertia.
The Specs hold the aerodynamics and the actuation.

The vehicle makes the Instance of each component and gives it a `DroneContext`.

```python
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X

aviary = AviaryConfig(drones=[QUADX_CF2X]).instantiate()
motors = aviary.drones[0].components[-1]

print(type(motors).__name__)  # Motors
print(motors.get_states())  # one throttle for each rotor, shape (4,)
aviary.disconnect()
```

## The components of PyFlyt

| Module | Spec | Config | Instance | Model | State from `get_states` |
| --- | --- | --- | --- | --- | --- |
| `motors` | `RotorSpec` | `RotorsConfig` | `Motors` | Propellers. A throttle gives thrust and reaction torque, with a first-order lag and throttle noise. | The throttle of each rotor, `(n,)` |
| `lifting_surfaces` | `LiftingSurfaceSpec` | `LiftingSurfacesConfig` | `LiftingSurfaces` | Wings and control surfaces. Lift, drag and pitch moment, with stall. | The actuation of each surface, `(n,)` |
| `boring_bodies` | `BoringBodySpec` | `BoringBodiesConfig` | `BoringBodies` | Bodies that feel only aerodynamic drag. | None, `(0,)` |
| `boosters` | `BoosterSpec` | `BoostersConfig` | `Boosters` | Rocket boosters. Thrust with a throttle, fuel burn, and the mass and inertia of the tank. | Ignition, fuel ratio and throttle of each booster, `(3n,)` |
| `gimbals` | `GimbalSpec` | `GimbalsConfig` | `Gimbals` | Gimbals with 2 axes that point the thrust. | 2 angles for each gimbal, `(2n,)` |
| `buoyancy` | `BuoyancySpec` | `BuoyancyConfig` | `Buoyancy` | The static lift of the air that the vehicle displaces. | None, `(0,)` |

The [components reference](../reference/components) lists the fields of each Spec.

## What an Instance does

```{pyflyt-diagram} component_lifecycle
:alt: A flow of the methods of a component Instance. reset comes first. Then each physics step runs physics_update, the PyBullet step, state_update and get_states, and get_states supplies the auxiliary state of the vehicle.

The life cycle of a component Instance. The vehicle calls `reset` one time for each reset of the Aviary. Then it calls the other methods in each physics step. `physics_update` and `state_update` are optional.
```

Each component Instance has 2 methods:

- `reset()` makes the mutable state: throttles, fuel, gimbal angles.
- `get_states()` returns that state as a flat array. The vehicle joins these arrays into its auxiliary state.

A component that applies forces also has a `physics_update(...)` method.
The vehicle calls it on each physics step.
A component that needs the airflow also has a `state_update(rotation_matrix)` method.

The arguments of `physics_update` are different for each component.
For example, `Motors` takes a pwm array, and `Boosters` takes an ignition array and a pwm array.
Thus the vehicle calls `physics_update` on the concrete component.

`Gimbals` applies no force.
Its `compute_rotation(command)` method returns one rotation matrix for each gimbal.
The vehicle gives these matrices to `Motors.physics_update(..., rotation=...)` or to `Boosters.physics_update(..., rotation=...)`.
The matrices change the direction of the thrust.

## Optional rotor effects

`RotorsConfig` has 3 effects that are off by default.
You turn each effect on in the Config only.

| Field | Effect |
| --- | --- |
| `ground_effect`, `ground_effect_cap` | The Cheeseman-Bennett model: more thrust near the ground. Each rotor must then set `radius`. |
| `rotor_drag_coef` | Linear rotor drag (Faessler): a force in the rotor plane, against the velocity of the rotor. |
| `battery` | A shared battery. Its voltage decreases under load and with use. This decreases the maximum RPM. |

```python
from PyFlyt.core.components import BatterySpec

cf2x_rotors = QUADX_CF2X.rotors
realistic_rotors = cf2x_rotors.replace(
    {
        "rotors": [rotor.replace({"radius": 0.023}) for rotor in cf2x_rotors.rotors],
        "ground_effect": True,
        "rotor_drag_coef": 1e-4,
        "battery": BatterySpec(internal_resistance=0.1, discharge_rate=0.002),
    }
)
realistic = QUADX_CF2X.replace({"rotors": realistic_rotors})

aviary = AviaryConfig(drones=[realistic]).instantiate()
aviary.set_mode(7)
for _ in range(120):
    aviary.step()
aviary.disconnect()
```

The numbers in this snippet are examples. They do not come from a measurement.

The sections below give each field of [`RotorsConfig`](#rotorsconfig) and of [`BatterySpec`](#batteryspec).

```{pyflyt-config} PyFlyt.core.components.RotorsConfig
```

```{pyflyt-config} PyFlyt.core.components.motors.BatterySpec
```

## What PyFlyt does not model

This list gives limits of the physics model. Each limit comes from the code:

- Each link is a rigid body of PyBullet. No part of a vehicle bends.
- The thrust of a rotor is `thrust_coef * rpm²`. Airspeed and wind do not change it. Only the optional rotor drag uses the airspeed of a rotor.
- The air of one rotor or one surface does not change the air of another one. For example, PyFlyt has no downwash from a rotor or a wing.
- The air density is `1.225` kg/m³ for the drag and the lift at each height. A buoyancy component has its own `fluid_density` field.
- The state of a vehicle comes directly from PyBullet. PyFlyt adds no sensor noise, no sensor delay and no state estimator.
- The repository has no comparison of the simulation with flight data.

## Related pages

- [Vehicles](vehicles) explains how a vehicle joins its components.
- [Build a custom vehicle](../how_to/custom_vehicle) makes a new vehicle from components.
