# Controllers

A controller is a Config, as each other object in PyFlyt. Its gains are data in the config tree.

Thus PyFlyt serializes the gains with the vehicle, and the hash of the vehicle includes them.
PyFlyt has 2 variant families of controllers, in `PyFlyt.core.vehicles.controllers`.

| Root | Instance | Role |
| --- | --- | --- |
| `FlightControllerConfig` | `FlightController` | Supplies the built-in flight modes of a vehicle |
| `ModeControllerConfig` | `ModeController` | Adds one custom flight mode above a built-in flight mode |
The snippets of this page run in order as one script.

## Flight controllers

In each control step, a flight controller changes a setpoint into a normalized command.

`QuadXCascadeConfig` is the flight controller that PyFlyt supplies.
It supplies flight modes 0 to 7 of each multirotor preset.
It is a cascade of PID loops, and each loop has one `PIDConfig`.
A `PIDConfig` has 4 tuples of the same length: the gains `kp`, `ki`, `kd` and the output limit `lim`.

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
Thus the vehicle does not fall below a height setpoint at the start, and the integral term of `z_vel` corrects only the remaining error.
The hover thrust does not include the tilt, the battery, the ground effect, a rotor fault or a load on a tether. The integral term corrects these.
For example, `QUADX_CF2X` in flight mode 7 with the setpoint `(1, 0, 0, 2)` is near `(1.10, 0.00, 1.99)` after 4 s and near `(1.00, 0.00, 2.00)` after 10 s.

The reference pages give the fields and the defaults of {py:class}`~PyFlyt.core.vehicles.controllers.quadx_cascade.QuadXCascadeConfig` and {py:class}`~PyFlyt.core.vehicles.controllers.pid.PIDConfig`.
The gains are fields, thus you change them with `replace`.

```python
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
Its Config, a subclass of {py:class}`~PyFlyt.core.vehicles.controllers.base.ModeControllerConfig`, has 2 fields: the new flight mode `mode`, and the built-in flight mode `base_mode` below it.

When you select the new flight mode, the vehicle resets the mode controller.
Then, in each control step, the vehicle calls `controller.step(state, setpoint)`.
The vehicle gives the result to the flight mode `base_mode` as its setpoint.

A vehicle lists its mode controllers in the `mode_controllers` field.
Thus the mode controllers are in the config tree.
The vehicle Config validates them at construction with [3 rules](../how_to/custom_mode_controller.md#rules).
For example, `mode` cannot be a built-in flight mode:

```python
import pydantic

from PyFlyt.core.vehicles.controllers import ModeController, ModeControllerConfig


class ClimbConfig(ModeControllerConfig):
    """Climbs at a fixed rate."""

    rate: float = 0.5

    def instantiate(self, control_period: float) -> ModeController:
        """Builds the live mode controller. The how-to guide writes it."""
        raise NotImplementedError


try:
    QUADX_CF2X.replace({"mode_controllers": [ClimbConfig(mode=7, base_mode=6)]})
except pydantic.ValidationError as error:
    print(error.errors()[0]["msg"])  # mode 7 is a built-in mode
```

## Related pages

- [Add a mode controller](../how_to/custom_mode_controller) gives the full procedure.
- The [flight modes](../reference/flight_modes) page lists the built-in flight modes.
