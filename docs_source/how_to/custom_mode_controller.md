# Add a mode controller

This guide adds flight mode 8 to the quadrotor preset.
In flight mode 8, the vehicle flies to a point `(x, y, z)` and turns at a constant yaw rate.

A mode controller adds one flight mode to a vehicle. You do not change the vehicle class.
The mode controller receives the state and the setpoint of the new flight mode.
It returns a setpoint for one built-in flight mode of the vehicle.
Here, that built-in flight mode is 6. Its setpoint is `(vx, vy, yaw rate, vz)`.
[Controllers](../concepts/controllers) explains the design.
The snippets of this page run in order as one script.

## 1. Write the Config class

1. Subclass `ModeControllerConfig`.
2. Add one field for each parameter.
3. Implement `instantiate` in one line.

The base class supplies 2 fields.
`mode` is the new flight mode. `base_mode` is the built-in flight mode that receives the output.

```python
from __future__ import annotations

import numpy as np

from PyFlyt.base.types import FloatArray, PositiveFloat
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.vehicles.controllers import ModeController, ModeControllerConfig


class GoAndSpinConfig(ModeControllerConfig):
    """Flies to the setpoint position while yawing at a fixed rate.

    Attributes:
        yaw_rate (float): the yaw rate in rad/s.
        gain (PositiveFloat): velocity commanded per metre of position error.
        max_speed (PositiveFloat): limit of the commanded speed in m/s.
    """

    yaw_rate: float = 0.5
    gain: PositiveFloat = 1.0
    max_speed: PositiveFloat = 1.0

    def instantiate(self, control_period: float) -> GoAndSpin:
        """Instantiates the live mode controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            GoAndSpin: the live mode controller.
        """
        return GoAndSpin(self, control_period)
```

## 2. Write the Instance class

1. Subclass `ModeController`.
2. Implement `reset`. Clear each integrator and all other internal data there.
3. Implement `step(state, setpoint)`. Return the setpoint of the base flight mode.

The vehicle calls `reset()` each time you select the flight mode.
The vehicle calls `step` one time for each control step.
`state` is the `(4, 3)` state of the vehicle.
`setpoint` is the array that you gave to `set_setpoint`.

```python
class GoAndSpin(ModeController):
    """The live go-and-spin mode controller."""

    def __init__(self, config: GoAndSpinConfig, control_period: float) -> None:
        """Stores the Config.

        Args:
            config (GoAndSpinConfig): the Config of this mode controller.
            control_period (float): seconds per control step.
        """
        super().__init__(config, control_period)
        self.config: GoAndSpinConfig = config

    def reset(self) -> None:
        """Resets the mode controller; a proportional law has no state."""

    def step(self, state: FloatArray, setpoint: FloatArray) -> FloatArray:
        """Computes the mode 6 setpoint that flies towards the target.

        Args:
            state (FloatArray): the (4, 3) state of the vehicle.
            setpoint (FloatArray): the (3,) target position.

        Returns:
            FloatArray: ``[vx, vy, yaw rate, vz]`` in the ground frame.
        """
        velocity = self.config.gain * (setpoint - state[3])
        speed = float(np.linalg.norm(velocity))
        if speed > self.config.max_speed:
            velocity *= self.config.max_speed / speed
        return np.array([velocity[0], velocity[1], self.config.yaw_rate, velocity[2]])
```

## 3. Attach the mode controller to a vehicle

1. Put the Config in the `mode_controllers` field of the vehicle Config.
2. Select flight mode 8 with `set_mode`.
3. Call `set_setpoint` immediately after `set_mode`, before the subsequent `step`.

When you select the flight mode, the vehicle sets a setpoint for the base flight mode.
Thus you must give the setpoint of your flight mode before the simulation continues.

```python
vehicle = QUADX_CF2X.replace(
    {"mode_controllers": [GoAndSpinConfig(mode=8, base_mode=6, yaw_rate=1.0)]}
)

aviary = AviaryConfig(drones=[vehicle]).instantiate()
aviary.set_mode(8)
aviary.set_setpoint(0, np.array([1.0, 1.0, 2.0]))

for _ in range(720):
    aviary.step()

print(aviary.state(0)[3])  # near (1, 1, 2)
print(aviary.state(0)[0, 2])  # yaw rate, near 1 rad/s
aviary.disconnect()
```

## 4. Check the result

Make sure that the 2 printed values agree with the comments in the snippet.
The position is near `(1, 1, 2)`. The yaw rate is near 1 rad/s.

## Rules

- `mode` must be a new flight mode. It cannot be a built-in flight mode of the vehicle.
- 2 mode controllers of one vehicle cannot have the same `mode`.
- `base_mode` must be a built-in flight mode of the vehicle.
- The vehicle Config examines these rules when you make it. An error occurs before a simulation exists.
- You select the shape of the setpoint of your flight mode.
- The mode controller is in the vehicle Config. Thus it goes into the JSON and it changes the hash.
- To fly the custom flight mode in a QuadX environment, override `setpoint_bounds()` on the Config. Return a `SetpointBounds` with a finite `low` and `high`.
- The environment uses these bounds as its action space. If `setpoint_bounds()` returns `None`, the environment Config raises a `ValueError`.
- Before you load a saved vehicle Config, import the module that defines the mode controller.
