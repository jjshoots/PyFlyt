"""Base PyFlyt Environment for the QuadX model using the Gymnasium API."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Literal, TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import PositiveFloat, StrictInt
from PyFlyt.core.vehicles import (
    ModeControllerConfig,
    MultirotorConfig,
    SetpointBounds,
)
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.gym_envs.base_env import Matrix, ObsT, PyFlytBaseEnv
from PyFlyt.gym_envs.env_config import (
    EnvConfig,
    RenderMode,
    check_flight_mode_supported,
)
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo

SetpointKind = Literal["thrust", "rate", "angle", "velocity", "height", "position"]
"""What one action value of a QuadX flight mode commands; the kind fixes the
bounds of the value (see :func:`quadx_action_bounds`)."""

QUADX_SETPOINT_KINDS: Mapping[int, tuple[SetpointKind, ...]] = MappingProxyType(
    {
        -1: ("thrust", "thrust", "thrust", "thrust"),  # the pwm of each rotor
        0: ("rate", "rate", "rate", "thrust"),  # vp, vq, vr, T
        1: ("angle", "angle", "angle", "velocity"),  # p, q, r, vz
        2: ("rate", "rate", "rate", "height"),  # vp, vq, vr, z
        3: ("angle", "angle", "angle", "height"),  # p, q, r, z
        4: ("velocity", "velocity", "rate", "height"),  # u, v, vr, z
        5: ("velocity", "velocity", "rate", "velocity"),  # u, v, vr, vz
        6: ("velocity", "velocity", "rate", "velocity"),  # vx, vy, vr, vz
        7: ("position", "position", "angle", "height"),  # x, y, r, z
    }
)
"""The kind of each action value of each built-in QuadX flight mode. With
:func:`quadx_action_bounds`, the one bounds table of the Gymnasium and the
PettingZoo QuadX envs."""

_POSITION_KINDS: frozenset[SetpointKind] = frozenset({"height", "position"})


def _kind_bounds(
    kind: SetpointKind, flight_dome_size: float, max_setpoint_velocity: float
) -> tuple[float, float]:
    """The (low, high) bounds of one action value.

    Args:
        kind (SetpointKind): what the value commands.
        flight_dome_size (float): radius of the allowable flying area, m.
        max_setpoint_velocity (float): largest linear-velocity setpoint, m/s.

    Returns:
        tuple[float, float]: the lower and the upper bound.
    """
    if kind in ("rate", "angle"):
        return (-math.pi, math.pi)  # rad/s or rad
    if kind == "thrust":
        return (0.0, 0.8)  # a normalized thrust or rotor pwm
    if kind == "velocity":
        return (-max_setpoint_velocity, max_setpoint_velocity)
    if kind == "height":
        return (0.0, flight_dome_size)
    return (-flight_dome_size, flight_dome_size)


def _custom_mode_bounds(
    flight_mode: int, mode_controllers: Sequence[ModeControllerConfig]
) -> SetpointBounds:
    """The bounds that the mode controller of a custom flight mode declares.

    Args:
        flight_mode (int): the custom flight mode.
        mode_controllers (Sequence[ModeControllerConfig]): the custom modes of
            the vehicle.

    Returns:
        SetpointBounds: the bounds of the mode controller's setpoint.

    Raises:
        ValueError: if no mode controller declares bounds for `flight_mode`.
    """
    for controller in mode_controllers:
        if controller.mode != flight_mode:
            continue
        bounds = controller.setpoint_bounds()
        if bounds is None:
            raise ValueError(
                f"`flight_mode` ({flight_mode}) is the custom mode of "
                f"{type(controller).__name__}, which declares no action bounds. "
                f"Override `setpoint_bounds()` on {type(controller).__name__} "
                f"to return a `SetpointBounds` with a finite `low` and `high`."
            )
        return bounds
    raise ValueError(
        f"`flight_mode` ({flight_mode}) is neither a built-in QuadX flight mode "
        f"nor a mode of the vehicle's `mode_controllers`."
    )


def quadx_action_bounds(
    flight_mode: int,
    flight_dome_size: float,
    max_setpoint_velocity: float,
    mode_controllers: Sequence[ModeControllerConfig],
) -> SetpointBounds:
    """The finite action bounds of a QuadX env flown in `flight_mode`.

    Angles and angular rates are in [-pi, pi], thrust and pwm in [0, 0.8],
    linear velocities in [-`max_setpoint_velocity`, `max_setpoint_velocity`],
    x and y in [-`flight_dome_size`, `flight_dome_size`] and a height in
    [0, `flight_dome_size`]. A custom mode takes the bounds that its mode
    controller declares.

    Args:
        flight_mode (int): the flight mode of the vehicle.
        flight_dome_size (float): radius of the allowable flying area, m.
        max_setpoint_velocity (float): largest linear-velocity setpoint, m/s.
        mode_controllers (Sequence[ModeControllerConfig]): the custom modes of
            the vehicle.

    Returns:
        SetpointBounds: the bounds of each action value.

    Raises:
        ValueError: if a bound would be infinite, or a custom mode declares
            no bounds.
    """
    if not math.isfinite(max_setpoint_velocity):
        raise ValueError(
            f"`max_setpoint_velocity` ({max_setpoint_velocity}) must be finite."
        )
    kinds = QUADX_SETPOINT_KINDS.get(flight_mode)
    if kinds is None:
        return _custom_mode_bounds(flight_mode, mode_controllers)
    if not math.isfinite(flight_dome_size) and _POSITION_KINDS.intersection(kinds):
        raise ValueError(
            f"`flight_mode` ({flight_mode}) commands a position, so its action "
            f"bounds need a finite `flight_dome_size` (now {flight_dome_size}). "
            f"Set `flight_dome_size` on the env config."
        )
    pairs = [_kind_bounds(k, flight_dome_size, max_setpoint_velocity) for k in kinds]
    return SetpointBounds(low=[p[0] for p in pairs], high=[p[1] for p in pairs])


def quadx_action_space(bounds: SetpointBounds) -> spaces.Box:
    """The action space that some action bounds describe.

    Args:
        bounds (SetpointBounds): the bounds, from :func:`quadx_action_bounds`.

    Returns:
        spaces.Box: a float64 box from `low` to `high`.
    """
    return spaces.Box(
        low=np.array(bounds.low), high=np.array(bounds.high), dtype=np.float64
    )


class QuadXEnvConfig(EnvConfig[MultirotorConfig]):
    """What every QuadX env is built from.

    Attributes:
        drone_config (MultirotorConfig): the vehicle to fly; defaults to the
            CrazyFlie quad-X (`QUADX_CF2X`). Any 4-actuator multirotor works,
            enabling morphology studies.
        flight_mode (StrictInt): the flight mode of the UAV; it fixes the
            meaning and the bounds of the action.
        flight_dome_size (PositiveFloat): radius of the allowable flying area
            around the origin, m. A flight mode that commands a position
            needs it finite: it bounds that action.
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s; the action is in [-`max_setpoint_velocity`,
            `max_setpoint_velocity`].
    """

    drone_config: MultirotorConfig = QUADX_CF2X
    flight_mode: StrictInt = 0
    flight_dome_size: PositiveFloat = np.inf
    max_setpoint_velocity: PositiveFloat = math.pi

    @model_validator(mode="after")
    def _check_flight_mode_supported(self) -> Self:
        """Rejects a `flight_mode` that the vehicle does not implement.

        Returns:
            Self: the validated config.
        """
        check_flight_mode_supported(self.vehicle, self.flight_mode)
        return self

    @model_validator(mode="after")
    def _check_action_bounds_finite(self) -> Self:
        """Rejects a config whose action space would have an infinite bound.

        Returns:
            Self: the validated config.
        """
        _ = self.action_bounds
        return self

    @property
    def action_bounds(self) -> SetpointBounds:
        """The bounds of the action of the configured flight mode.

        Returns:
            SetpointBounds: see :func:`quadx_action_bounds`.
        """
        return quadx_action_bounds(
            self.flight_mode,
            self.flight_dome_size,
            self.max_setpoint_velocity,
            self.vehicle.mode_controllers,
        )


QuadXConfigT = TypeVar("QuadXConfigT", bound=QuadXEnvConfig)
QuadXInfoT = TypeVar("QuadXInfoT", bound=AircraftEnvInfo)


class QuadXBaseEnv(PyFlytBaseEnv[ObsT, QuadXConfigT, QuadXInfoT]):
    """Base PyFlyt Environment for the QuadX model using the Gymnasium API."""

    def __init__(
        self,
        config: QuadXConfigT,
        render_mode: None | RenderMode,
        info_type: type[QuadXInfoT],
    ) -> None:
        """Builds the QuadX action space for the configured flight mode.

        Args:
            config (QuadXConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[QuadXInfoT]): the info model this env reports.
        """
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_space=quadx_action_space(config.action_bounds),
            auxiliary_dim=4,
            flight_mode=config.flight_mode,
        )

    def compute_base_term_trunc_reward(self) -> None:
        """Applies the termination rules that every QuadX task shares."""
        # exceed step count
        self.compute_step_limit()

        # if anything hits the floor, basically game over
        if np.any(self.aviary.contact_array[self.aviary.planeId]):
            self.info.collision = True
            self.mark_failure()

        # exceed flight dome
        if np.linalg.norm(self.aviary.state(0)[-1]) > self.config.flight_dome_size:
            self.info.out_of_bounds = True
            self.mark_failure()

    def yaw_rate_penalty(self) -> float:
        """The dense-reward penalty that discourages spinning about the yaw axis.

        Returns:
            float: 0.01 times the squared yaw rate.
        """
        yaw_rate = abs(self.aviary.state(0)[0][2])
        return 0.01 * yaw_rate**2

    def render_matrices(self) -> tuple[Matrix, Matrix]:
        """The view and projection matrices a frame is rendered with.

        Returns:
            tuple[Matrix, Matrix]: those of the debug visualizer in human
                mode, else those of the onboard camera.
        """
        if self.render_mode == "human":
            return self.camera_parameters[2], self.camera_parameters[3]
        return super().render_matrices()
