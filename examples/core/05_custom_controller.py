"""Register a custom controller that holds x=1, y=1, z=1 while spinning.

The custom-controller escape hatch is unchanged from 1.0: subclass
``ControlClass``, then ``register_controller`` it onto a drone under a fresh mode
id, cascading into a built-in base mode. Here the controller emits a mode-6
command ``[vx, vy, yaw-rate, vz]`` that drives the drone toward (1, 1, 1) while
constantly yawing at 0.5 rad/s.
"""

import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.vehicles.controllers import ControlClass


class CustomController(ControlClass):
    """A custom controller that inherits from ControlClass."""

    def reset(self):
        """Reset the internal state of the controller here."""
        pass

    def step(self, state: np.ndarray, setpoint: np.ndarray):
        """Step the controller here.

        Args:
            state (np.ndarray): Current state of the UAV
            setpoint (np.ndarray): Desired setpoint

        """
        # a command to base flight mode 6 keeping the drone at x=1, y=1, z=1, yawrate=0.5
        target_velocity = np.array([1.0, 1.0, 1.0]) - state[-1]
        target_yaw_rate = 0.5
        return np.array([*target_velocity[:2], target_yaw_rate, target_velocity[-1]])


# environment setup
env = AviaryConfig(drones=[QUADX_CF2X], render=False).instantiate()

# register our custom controller on the first drone as mode id 8, based off mode 6
env.drones[0].register_controller(
    controller_constructor=CustomController, controller_id=8, base_mode=6
)

# switch to our new custom controller
env.set_mode(8)

# run the sim
for i in range(1000):
    env.step()

print("Final linear position:", env.state(0)[-1])

env.disconnect()
