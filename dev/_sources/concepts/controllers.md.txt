# Controllers

A controller is a Config, as each other object in PyFlyt. Its gains are data in the config tree.

Thus PyFlyt serializes the gains with the vehicle, and the hash of the vehicle includes them.
PyFlyt has 2 variant families of controllers, in `PyFlyt.core.vehicles.controllers`.

| Root | Instance | Role |
| --- | --- | --- |
| `FlightControllerConfig` | `FlightController` | Supplies the built-in flight modes of a vehicle |
| `ModeControllerConfig` | `ModeController` | Adds one custom flight mode above a built-in flight mode |

## Flight controllers

In each control step, a flight controller changes a setpoint into a normalized command.

`QuadXCascadeConfig` is the flight controller that PyFlyt supplies.
It is a cascade of PID controllers.
It supplies flight modes 0 to 7 of each multirotor preset.
It has one `PIDConfig` for each loop of the cascade.

```{pyflyt-config} PyFlyt.core.vehicles.controllers.quadx_cascade.QuadXCascadeConfig
```

Each loop gives its output to the next loop as a setpoint:

| Field | Input of the loop | Output of the loop | Dimensions |
| --- | --- | --- | --- |
| `lin_pos` | Horizontal position | Horizontal velocity | 2 |
| `lin_vel` | Horizontal velocity | Angle | 2 |
| `ang_pos` | Angle | Angular velocity | 3 |
| `ang_vel` | Angular velocity | Body torque | 3 |
| `z_pos` | Height | Vertical velocity | 1 |
| `z_vel` | Vertical velocity | Thrust | 1 |

In flight modes 1 to 7, the cascade adds the hover thrust to the output of `z_vel`.
The hover thrust is the thrust command that holds the weight of the vehicle when the vehicle is level.
The vehicle calculates it when the Aviary builds the vehicle, and gives it to `instantiate` with the control period.
Thus the integral term of `z_vel` corrects only the remaining error.

A `PIDConfig` has 4 tuples of the same length.

```{pyflyt-config} PyFlyt.core.vehicles.controllers.PIDConfig
```

The gains are fields, thus you change them with `replace`.

```python
from __future__ import annotations

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.vehicles.controllers import PIDConfig

cascade = QUADX_CF2X.controller
assert cascade is not None

stiffer = cascade.replace(
    {"z_pos": PIDConfig(kp=(2.0,), ki=(0.0,), kd=(0.0,), lim=(1.0,))}
)
drone = QUADX_CF2X.replace({"controller": stiffer})

aviary = AviaryConfig(drones=[drone]).instantiate()
aviary.set_mode(7)
for _ in range(120):
    aviary.step()
aviary.disconnect()
```

You can also use a `PIDConfig` alone.

```python
import numpy as np

pid = PIDConfig(kp=(1.0,), ki=(0.1,), kd=(0.0,), lim=(1.0,)).instantiate(period=1 / 120)
pid.reset()
print(pid.step(np.array([0.0]), np.array([0.5])))  # state, setpoint
```

## Mode controllers

A mode controller adds one flight mode to a vehicle.
Its Config has 2 fields.

```{pyflyt-config} PyFlyt.core.vehicles.controllers.ModeControllerConfig
```

When you select the new flight mode, the vehicle resets the mode controller.
Then, in each control step, the vehicle calls `controller.step(state, setpoint)`.
The vehicle gives the result to the flight mode `base_mode` as its setpoint.

A vehicle lists its mode controllers in the `mode_controllers` field.
Thus the mode controllers are in the config tree.
The vehicle Config validates them at construction with 3 rules:

- `mode` must not be a built-in flight mode of the vehicle.
- Two mode controllers cannot have the same `mode`.
- `base_mode` must be a built-in flight mode of the vehicle.

The `instantiate` method of the Config names the Instance class before Python defines it.
Thus the module needs `from __future__ import annotations` as its first line.
The first snippet of this page has that line.

```python
import pydantic

from PyFlyt.base.types import FloatArray
from PyFlyt.core.vehicles.controllers import ModeController, ModeControllerConfig


class ClimbConfig(ModeControllerConfig):
    """Climbs at a fixed rate and ignores the setpoint.

    Attributes:
        rate (float): the climb rate in m/s.
    """

    rate: float = 0.5

    def instantiate(self, control_period: float) -> Climb:
        """Instantiates the live mode controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            Climb: the live mode controller.
        """
        return Climb(self, control_period)


class Climb(ModeController):
    """The live climb mode controller."""

    def __init__(self, config: ClimbConfig, control_period: float) -> None:
        """Stores the Config.

        Args:
            config (ClimbConfig): the Config of this mode controller.
            control_period (float): seconds per control step.
        """
        super().__init__(config, control_period)
        self.config: ClimbConfig = config

    def reset(self) -> None:
        """Resets the mode controller; it has no state."""

    def step(self, state: FloatArray, setpoint: FloatArray) -> FloatArray:
        """Returns a mode 6 setpoint: no horizontal velocity, a fixed climb.

        Args:
            state (FloatArray): the (4, 3) state of the vehicle.
            setpoint (FloatArray): the setpoint given to this mode, unused.

        Returns:
            FloatArray: ``[vx, vy, yaw rate, vz]``.
        """
        return np.array([0.0, 0.0, 0.0, self.config.rate])


climber = QUADX_CF2X.replace(
    {"mode_controllers": [ClimbConfig(mode=8, base_mode=6)]}
)
print(climber.mode_controllers[0].variant)  # climb

try:
    QUADX_CF2X.replace({"mode_controllers": [ClimbConfig(mode=7, base_mode=6)]})
except pydantic.ValidationError as error:
    print(error.errors()[0]["msg"])  # mode 7 is a built-in mode
```

The live vehicle accepts the new flight mode in `set_mode`.

```python
aviary = AviaryConfig(drones=[climber]).instantiate()
aviary.set_mode(8)
for _ in range(240):
    aviary.step()

print(aviary.state(0)[3, 2] > 1.5)  # True: the vehicle went up from 1 m
aviary.disconnect()
```

## Related pages

- [Add a mode controller](../how_to/custom_mode_controller) gives the full procedure.
- The [flight modes](../reference/flight_modes) page lists the built-in flight modes.
