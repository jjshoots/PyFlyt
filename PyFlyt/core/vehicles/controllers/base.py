"""Flight controller bases: configs, the controller protocol, and PID gains.

A *flight controller* owns everything about a vehicle's built-in flight modes:
which modes exist, the setpoint preset applied on a mode change, and the
cascade that turns a setpoint into a normalized command vector each control
step. Controllers are configs like everything else — gains are data.

The 1.0 ``ControlClass`` ABC is re-exported here as the interface for
user-registered custom controllers (``DroneInstance.register_controller``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from PyFlyt.base import ClassConfig, ClassInstance


class ControlClass(ABC):
    """Basic controller class to implement custom controllers.

    Subclass this and register instances via
    ``DroneInstance.register_controller`` to add custom flight modes.
    """

    @abstractmethod
    def reset(self) -> None:
        """Resets the internal state of the controller."""

    @abstractmethod
    def step(self, state: np.ndarray, setpoint: np.ndarray) -> np.ndarray:
        """Steps the controller.

        Args:
            state (np.ndarray): the current state.
            setpoint (np.ndarray): the current setpoint.

        Returns:
            np.ndarray: the controller's output command.
        """


class FlightControllerConfig(ClassConfig):
    """Family root for flight controller configs."""

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.vehicles.controllers._registry"

    @abstractmethod
    def instantiate(self, control_period: float) -> FlightController:
        """Instantiates the live controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            FlightController: the live controller.
        """
        raise NotImplementedError


class FlightController(ClassInstance):
    """A live flight controller implementing a vehicle's built-in modes.

    Mode ``-1`` (raw actuator commands) is a drone-level convention and never
    reaches the controller.
    """

    def __init__(self, config: FlightControllerConfig, control_period: float) -> None:
        """Stores the config and control period.

        Args:
            config (FlightControllerConfig): the config describing this
                controller.
            control_period (float): seconds per control step.
        """
        self.config = config
        self.control_period = control_period

    @property
    @abstractmethod
    def valid_modes(self) -> Sequence[int]:
        """The built-in flight modes this controller implements.

        Returns:
            Sequence[int]: valid mode integers (excluding -1).
        """
        raise NotImplementedError

    @abstractmethod
    def default_setpoint(self, mode: int, state: np.ndarray) -> np.ndarray:
        """The setpoint preset applied when switching into ``mode``.

        Args:
            mode (int): the mode being switched into.
            state (np.ndarray): the vehicle's current (4, 3) state.

        Returns:
            np.ndarray: the preset setpoint.
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self, mode: int) -> None:
        """Resets internal controller state for the given mode.

        Args:
            mode (int): the mode being switched into.
        """
        raise NotImplementedError

    @abstractmethod
    def step(self, mode: int, state: np.ndarray, setpoint: np.ndarray) -> np.ndarray:
        """Runs one control step, cascading the setpoint down to a command.

        Args:
            mode (int): the active flight mode.
            state (np.ndarray): the vehicle's current (4, 3) state.
            setpoint (np.ndarray): the current setpoint.

        Returns:
            np.ndarray: the normalized command vector for the mixer.
        """
        raise NotImplementedError
