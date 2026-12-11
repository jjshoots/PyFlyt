# Write a new vehicle class

This guide adds a new type of vehicle to PyFlyt: a quadrotor with no flight controller.
Its one flight mode takes one pwm value for each rotor.

Write a new class only if the actuators or the control law are different from the PyFlyt vehicles.
If you only need a new airframe of an existing class, write a Config.
The tutorial [Build your first vehicle](../tutorials/first_vehicle) shows that procedure.

A new type of vehicle is 2 classes: a `DroneConfig` subclass and a `DroneInstance` subclass.
You do not change PyFlyt, and you do not register the classes.
[Vehicles](../concepts/vehicles) explains the design.
The snippets of this page run in order as one script.

## 1. Write the Config class

1. Subclass `DroneConfig`.
2. Add one field for each component Config.
3. Implement `builtin_modes`. Return the flight modes that the vehicle supplies.
4. Implement `instantiate` in one line: return the live vehicle.

```python
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from PyFlyt.base.types import FloatArray
from PyFlyt.core import AviaryConfig
from PyFlyt.core.components import BoringBodies, BoringBodiesConfig, Motors, RotorsConfig
from PyFlyt.core.vehicles import (
    QUADX_CF2X,
    AviaryContext,
    DroneConfig,
    DroneInstance,
)


class DirectQuadConfig(DroneConfig):
    """A quadrotor that is commanded by rotor pwm only.

    Attributes:
        rotors (RotorsConfig): the rotors; their order is the setpoint order.
        body (BoringBodiesConfig): the drag bodies.
    """

    rotors: RotorsConfig
    body: BoringBodiesConfig

    def builtin_modes(self) -> Sequence[int]:
        """The flight modes this vehicle implements itself.

        Returns:
            Sequence[int]: mode 0 only.
        """
        return (0,)

    def instantiate(self, ctx: AviaryContext) -> DirectQuad:
        """Instantiates the live vehicle.

        Args:
            ctx (AviaryContext): the context from the Aviary.

        Returns:
            DirectQuad: the live vehicle.
        """
        return DirectQuad(self, ctx)
```

Python registers the class in the `DroneConfig` variant family when it defines the class.
The variant is `direct_quad`.

## 2. Write the Instance class

Subclass `DroneInstance`.
The base class loads the URDF, reads the state and resets the components.
It also joins the auxiliary state and captures the camera image.
You write 5 methods.

| Method | Your task |
| --- | --- |
| `__init__` | Instantiate each component with `self.drone_ctx`. Append each component to `self.components`. |
| `_reset_hook` | Select the first flight mode. Set the setpoint to zero. |
| `set_mode` | Call `self._select_mode(mode)`. It validates the flight mode and stores it. |
| `update_control` | Change `self.setpoint` into actuator commands, one time for each control step. |
| `update_physics` | Call `physics_update` on each component. The Aviary calls this method each physics step. |

If a component needs the airflow, also override `_component_state_update`.
Drag bodies and lifting surfaces need the airflow.

```python
class DirectQuad(DroneInstance):
    """A live quadrotor with one flight mode: mode 0, one pwm per rotor in [0, 1]."""

    def __init__(self, config: DirectQuadConfig, ctx: AviaryContext) -> None:
        """Instantiates the body and the rotors.

        Args:
            config (DirectQuadConfig): the Config of this vehicle.
            ctx (AviaryContext): the context from the Aviary.
        """
        super().__init__(config, ctx)
        self.config: DirectQuadConfig = config

        self.body: BoringBodies = config.body.instantiate(self.drone_ctx)
        self.motors: Motors = config.rotors.instantiate(self.drone_ctx)

        # the order here is the order of `aux_state`
        self.components.append(self.body)
        self.components.append(self.motors)

        self.num_rotors = len(config.rotors.rotors)
        self.setpoint = np.zeros(self.num_rotors)
        self.pwm: FloatArray = np.zeros(self.num_rotors)

    def _reset_hook(self) -> None:
        """Selects mode 0 and zeroes the commands."""
        self.set_mode(0)
        self.setpoint = np.zeros(self.num_rotors)
        self.pwm = np.zeros(self.num_rotors)

    def set_mode(self, mode: int) -> None:
        """Sets the flight mode.

        Args:
            mode (int): 0, or the mode of a configured mode controller.
        """
        self._select_mode(mode)

    def update_control(self, physics_step: int) -> None:
        """Copies the setpoint to the rotor commands, at the control rate.

        Args:
            physics_step (int): the current physics step.
        """
        if physics_step % self.physics_control_ratio != 0:
            return

        # a mode controller, if one is selected, produces the mode 0 setpoint
        _, setpoint = self._cascade_mode_controller()
        self.pwm = np.clip(setpoint, 0.0, 1.0)

    def update_physics(self) -> None:
        """Applies the drag and the rotor forces."""
        self.body.physics_update()
        self.motors.physics_update(self.pwm)

    def _component_state_update(self, rotation: FloatArray) -> None:
        """Gives the drag body the rotation it needs to find its airflow.

        Args:
            rotation (FloatArray): (3, 3) world to body rotation matrix.
        """
        self.body.state_update(rotation)
```

## 3. Fly the vehicle

1. Write a function that returns a new Config on each call.
2. Put the Config in the `drones` list of an `AviaryConfig`.
3. Select flight mode 0 and give one pwm value for each rotor.

```python
def direct_quad() -> DirectQuadConfig:
    """Builds the direct quadrotor on the Crazyflie airframe.

    Returns:
        DirectQuadConfig: the preset.
    """
    assert QUADX_CF2X.body is not None
    return DirectQuadConfig(
        urdf_path="vehicles/cf2x/cf2x.urdf",
        rotors=QUADX_CF2X.rotors,
        body=QUADX_CF2X.body,
    )


DIRECT_QUAD = direct_quad()

# the new vehicle goes in the same list as the presets
aviary = AviaryConfig(
    drones=[DIRECT_QUAD, QUADX_CF2X.with_pose(start_pos=(1.0, 0.0, 1.0))]
).instantiate()
aviary.set_mode([0, 7])

# 60 % throttle on every rotor: more than the weight, so it climbs
aviary.set_setpoint(0, np.full(4, 0.6))
for _ in range(120):
    aviary.step()

print(aviary.state(0)[3, 2] > 1.0)  # True
print(aviary.aux_state(0))  # the four throttles
aviary.disconnect()
```

A throttle of 60 % gives more thrust than the weight, thus the vehicle climbs.

## 4. Check the result

Make sure that the new vehicle goes to JSON and back again.

```python
config = AviaryConfig(drones=[DIRECT_QUAD])
loaded = AviaryConfig.model_validate_json(config.model_dump_json())
print(type(loaded.drones[0]).__name__, loaded.drones[0].variant)  # DirectQuadConfig direct_quad
```

## Checklist

- Each field uses a type from `PyFlyt.base.types`.
- A rule across fields is a `model_validator(mode="after")` that raises `ValueError`.
- `instantiate` contains only `return X(self, ctx)`.
- `__init__` stacks the values of the Config into numpy arrays.
- `reset` makes the state that changes.
- Each random number comes from `ctx.np_random`.

The directory [`examples/core/custom_uavs`](https://github.com/jjshoots/PyFlyt/tree/v2/examples/core/custom_uavs) contains a complete vehicle with its own URDF.
