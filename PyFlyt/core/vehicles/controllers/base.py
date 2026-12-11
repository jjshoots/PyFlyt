"""Flight controller bases: the two controller config families.

A *flight controller* (:class:`FlightControllerConfig`) owns everything about a
vehicle's built-in flight modes: which modes exist, the setpoint preset applied
on a mode change, and the cascade that turns a setpoint into a normalized
command vector each control step. Controllers are configs like everything
else — gains are data. The vehicle hands its controller one runtime value
besides the control period: the hover thrust, the collective command that
holds the vehicle's weight at level hover, read from the simulated body.

A *mode controller* (:class:`ModeControllerConfig`) adds a custom flight mode
on top of any vehicle. It is bound to a new mode id and cascades into one of
the vehicle's built-in modes: each control step its output becomes the setpoint
of that base mode. A vehicle config lists its mode controllers in
``DroneConfig.mode_controllers``, so a custom controller is part of the config
tree (serialized and hashed) like everything else::

    class HoldConfig(ModeControllerConfig):
        target: Vec3 = (1.0, 1.0, 1.0)

        def instantiate(self, control_period: float) -> Hold:
            return Hold(self, control_period)

    class Hold(ModeController):
        def reset(self) -> None: ...
        def step(self, state: FloatArray, setpoint: FloatArray) -> FloatArray: ...

    drone = QUADX_CF2X.replace({"mode_controllers": [HoldConfig(mode=8, base_mode=6)]})

Defining the config subclass registers it in the family, so no import-trigger
edit is needed for a controller defined outside PyFlyt.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base import AnyVariant, ClassConfig, ClassInstance, FrozenModel
from PyFlyt.base.types import FloatArray, FrozenSequence, StrictInt


class SetpointBounds(FrozenModel):
    """The lower and upper bound of each setpoint value of one flight mode.

    An env whose action is the setpoint of that mode uses these as its action
    space. Every bound is finite.

    Attributes:
        low (FrozenSequence[float]): the lower bound of each setpoint value.
        high (FrozenSequence[float]): the upper bound of each setpoint value.
    """

    low: FrozenSequence[float]
    high: FrozenSequence[float]

    @model_validator(mode="after")
    def _check_finite_and_ordered(self) -> Self:
        """Rejects unpaired, infinite or inverted bounds.

        Returns:
            Self: the validated bounds.
        """
        if len(self.low) != len(self.high):
            raise ValueError(
                f"`low` ({len(self.low)} values) and `high` ({len(self.high)} "
                f"values) must have one value per setpoint value."
            )
        if not all(math.isfinite(v) for v in (*self.low, *self.high)):
            raise ValueError(
                f"Every bound must be finite, got `low` {self.low} and `high` "
                f"{self.high}."
            )
        if any(lo > hi for lo, hi in zip(self.low, self.high)):
            raise ValueError(
                f"Each `low` must not exceed its `high`, got `low` {self.low} "
                f"and `high` {self.high}."
            )
        return self


class FlightControllerConfig(ClassConfig):
    """Family root for flight controller configs."""

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.vehicles.controllers._registry"

    @abstractmethod
    def valid_modes(self) -> Sequence[int]:
        """The built-in flight modes this controller implements.

        This is config data, so a vehicle config can validate its custom
        ``mode_controllers`` against it.

        Returns:
            Sequence[int]: valid mode integers (excluding -1).
        """
        raise NotImplementedError

    @abstractmethod
    def instantiate(
        self, control_period: float, hover_thrust: float
    ) -> FlightController:
        """Instantiates the live controller.

        Args:
            control_period (float): seconds per control step.
            hover_thrust (float): the collective thrust command, on the pwm
                scale, that holds the vehicle's weight at level hover; the
                vehicle computes it from the simulated body and its rotors.

        Returns:
            FlightController: the live controller.
        """
        raise NotImplementedError


if TYPE_CHECKING:
    AnyFlightControllerConfig = FlightControllerConfig
else:
    AnyFlightControllerConfig = AnyVariant(FlightControllerConfig)


class FlightController(ClassInstance):
    """A live flight controller implementing a vehicle's built-in modes.

    Mode ``-1`` (raw actuator commands) is a drone-level convention and never
    reaches the controller.
    """

    def __init__(
        self, config: FlightControllerConfig, control_period: float, hover_thrust: float
    ) -> None:
        """Stores the config, the control period and the hover thrust.

        Args:
            config (FlightControllerConfig): the config describing this
                controller.
            control_period (float): seconds per control step.
            hover_thrust (float): the collective thrust command, on the pwm
                scale, that holds the vehicle's weight at level hover.
        """
        self.config = config
        self.control_period = control_period
        self.hover_thrust = hover_thrust

    @abstractmethod
    def default_setpoint(self, mode: int, state: FloatArray) -> FloatArray:
        """The setpoint preset applied when switching into ``mode``.

        Args:
            mode (int): the mode being switched into.
            state (FloatArray): the vehicle's current (4, 3) state.

        Returns:
            FloatArray: the preset setpoint.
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
    def step(self, mode: int, state: FloatArray, setpoint: FloatArray) -> FloatArray:
        """Runs one control step, cascading the setpoint down to a command.

        Args:
            mode (int): the active flight mode.
            state (FloatArray): the vehicle's current (4, 3) state.
            setpoint (FloatArray): the current setpoint.

        Returns:
            FloatArray: the normalized command vector for the mixer.
        """
        raise NotImplementedError


class ModeControllerConfig(ClassConfig):
    """Family root for custom flight-mode controllers.

    A mode controller adds flight mode ``mode`` to a vehicle. While that mode
    is selected, the controller's output is fed, as a setpoint, into the
    vehicle's built-in mode ``base_mode``.

    Attributes:
        mode (StrictInt): the flight mode id this controller is selected by;
            must not collide with one of the vehicle's built-in modes.
        base_mode (StrictInt): the built-in mode this controller's output is
            interpreted in.
    """

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.vehicles.controllers._registry"

    mode: StrictInt
    base_mode: StrictInt

    def setpoint_bounds(self) -> None | SetpointBounds:
        """The bounds of this mode's setpoint, for an env whose action it is.

        A QuadX env flown in this mode takes its action space from these
        bounds, and refuses the mode when there are none. Override this to fly
        the mode in such an env.

        Returns:
            None | SetpointBounds: ``None`` by default: no bounds declared.
        """
        return None

    @abstractmethod
    def instantiate(self, control_period: float) -> ModeController:
        """Instantiates the live controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            ModeController: the live controller.
        """
        raise NotImplementedError


if TYPE_CHECKING:
    AnyModeControllerConfig = ModeControllerConfig
else:
    AnyModeControllerConfig = AnyVariant(ModeControllerConfig)


class ModeController(ClassInstance):
    """A live custom flight-mode controller.

    The owning vehicle resets it each time its mode is selected, then steps it
    once per control step ahead of the base mode it cascades into.
    """

    def __init__(self, config: ModeControllerConfig, control_period: float) -> None:
        """Stores the config and control period.

        Args:
            config (ModeControllerConfig): the config describing this
                controller.
            control_period (float): seconds per control step.
        """
        self.config = config
        self.control_period = control_period

    @abstractmethod
    def reset(self) -> None:
        """Resets the internal state of the controller."""
        raise NotImplementedError

    @abstractmethod
    def step(self, state: FloatArray, setpoint: FloatArray) -> FloatArray:
        """Steps the controller.

        Args:
            state (FloatArray): the vehicle's current (4, 3) state.
            setpoint (FloatArray): the setpoint given to this controller's mode.

        Returns:
            FloatArray: the setpoint for the base mode.
        """
        raise NotImplementedError
