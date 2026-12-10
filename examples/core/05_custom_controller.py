"""Add a custom flight mode that holds x=1, y=1, z=1 while spinning.

A custom controller is config, like everything else: subclass
``ModeControllerConfig`` (its data) and ``ModeController`` (the live
controller), then list the config in the drone's ``mode_controllers`` under a
fresh mode id, cascading into a built-in base mode. Here the controller emits a
mode-6 command ``[vx, vy, yaw-rate, vz]`` that drives the drone toward the
target while constantly yawing.
"""

from __future__ import annotations

import numpy as np

from PyFlyt.base.types import Vec3
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.vehicles.controllers import ModeController, ModeControllerConfig


class HoldAndSpinConfig(ModeControllerConfig):
    """Config (data) for the custom controller.

    Attributes:
        target (Vec3): the position to hold.
        yaw_rate (float): the constant yaw rate, rad/s.
    """

    target: Vec3 = (1.0, 1.0, 1.0)
    yaw_rate: float = 0.5

    def instantiate(self, control_period: float) -> HoldAndSpin:
        """Instantiates the live controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            HoldAndSpin: the live controller.
        """
        return HoldAndSpin(self, control_period)


class HoldAndSpin(ModeController):
    """A custom controller that flies to a target while yawing."""

    def __init__(self, config: HoldAndSpinConfig, control_period: float) -> None:
        """Stores the target as an array.

        Args:
            config (HoldAndSpinConfig): the config describing this controller.
            control_period (float): seconds per control step.
        """
        super().__init__(config, control_period)
        self.config: HoldAndSpinConfig = config
        self.target = np.array(config.target)

    def reset(self) -> None:
        """Reset the internal state of the controller here."""

    def step(self, state: np.ndarray, setpoint: np.ndarray) -> np.ndarray:
        """Step the controller here.

        Args:
            state (np.ndarray): current state of the UAV.
            setpoint (np.ndarray): the setpoint given to this mode, unused.

        Returns:
            np.ndarray: a base mode 6 command ``[vx, vy, yaw-rate, vz]``.
        """
        target_velocity = self.target - state[-1]
        return np.array(
            [*target_velocity[:2], self.config.yaw_rate, target_velocity[-1]]
        )


# our custom controller is mode id 8 on the drone, based off mode 6
drone = QUADX_CF2X.replace(
    {"mode_controllers": [HoldAndSpinConfig(mode=8, base_mode=6)]}
)

# environment setup
env = AviaryConfig(drones=[drone], render=False).instantiate()

# switch to our new custom controller
env.set_mode(8)

# run the sim
for i in range(1000):
    env.step()

print("Final linear position:", env.state(0)[-1])

env.disconnect()
