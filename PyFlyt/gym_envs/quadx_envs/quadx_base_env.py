"""Base PyFlyt Environment for the QuadX model using the Gymnasium API."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base import FrozenModel
from PyFlyt.base.types import FrozenSequence, PositiveFloat, StrictInt
from PyFlyt.core.vehicles import MultirotorConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.gym_envs.base_env import Matrix, ObsT, PyFlytBaseEnv
from PyFlyt.gym_envs.env_config import (
    EnvConfig,
    RenderMode,
    check_flight_mode_supported,
)
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo


class ActionBounds(FrozenModel):
    """The lower and upper bound of each action value of one flight mode.

    Attributes:
        low (FrozenSequence[float]): the lower bound of each action value.
        high (FrozenSequence[float]): the upper bound of each action value.
    """

    low: FrozenSequence[float]
    high: FrozenSequence[float]

    def box(self) -> spaces.Box:
        """The action space these bounds describe.

        Returns:
            spaces.Box: a float64 box from `low` to `high`.
        """
        return spaces.Box(
            low=np.array(self.low), high=np.array(self.high), dtype=np.float64
        )


_RATE = (-math.pi, math.pi)  # an angular rate, rad/s
_ANGLE = (-math.pi, math.pi)  # an angle, rad
_THRUST = (0.0, 0.8)  # a normalized thrust or rotor pwm
_SPEED = (-math.inf, math.inf)  # a linear velocity, m/s
_HEIGHT = (0.0, math.inf)  # a height above the floor, m
_POSITION = (-math.inf, math.inf)  # a horizontal position, m


def _bounds(values: Sequence[tuple[float, float]]) -> ActionBounds:
    """Builds the bounds of one flight mode from one (low, high) pair per value.

    Args:
        values (Sequence[tuple[float, float]]): the (low, high) pair of each
            action value.

    Returns:
        ActionBounds: the bounds of the flight mode.
    """
    return ActionBounds(low=[v[0] for v in values], high=[v[1] for v in values])


QUADX_ACTION_BOUNDS: Mapping[int, ActionBounds] = MappingProxyType(
    {
        -1: _bounds([_THRUST, _THRUST, _THRUST, _THRUST]),  # the pwm of each rotor
        0: _bounds([_RATE, _RATE, _RATE, _THRUST]),  # vp, vq, vr, T
        1: _bounds([_ANGLE, _ANGLE, _ANGLE, _SPEED]),  # p, q, r, vz
        2: _bounds([_RATE, _RATE, _RATE, _HEIGHT]),  # vp, vq, vr, z
        3: _bounds([_ANGLE, _ANGLE, _ANGLE, _HEIGHT]),  # p, q, r, z
        4: _bounds([_SPEED, _SPEED, _RATE, _HEIGHT]),  # u, v, vr, z
        5: _bounds([_SPEED, _SPEED, _RATE, _SPEED]),  # u, v, vr, vz
        6: _bounds([_SPEED, _SPEED, _RATE, _SPEED]),  # vx, vy, vr, vz
        7: _bounds([_POSITION, _POSITION, _ANGLE, _HEIGHT]),  # x, y, r, z
    }
)
"""The action bounds of each built-in QuadX flight mode, shared by the
Gymnasium and the PettingZoo QuadX envs. A custom flight mode (a
`ModeControllerConfig` of the vehicle) is not in the table; its action is
unbounded."""

_UNBOUNDED = _bounds([_POSITION, _POSITION, _POSITION, _POSITION])


def quadx_action_space(flight_mode: int) -> spaces.Box:
    """The action space of a QuadX env flown in `flight_mode`.

    Args:
        flight_mode (int): the flight mode of the vehicle.

    Returns:
        spaces.Box: the bounds of `QUADX_ACTION_BOUNDS` for a built-in mode,
            an unbounded box for a custom mode.
    """
    return QUADX_ACTION_BOUNDS.get(flight_mode, _UNBOUNDED).box()


class QuadXEnvConfig(EnvConfig[MultirotorConfig]):
    """What every QuadX env is built from.

    Attributes:
        drone_config (MultirotorConfig): the vehicle to fly; defaults to the
            CrazyFlie quad-X (`QUADX_CF2X`). Any 4-actuator multirotor works,
            enabling morphology studies.
        flight_mode (StrictInt): the flight mode of the UAV; it fixes the
            meaning and the bounds of the action.
        flight_dome_size (PositiveFloat): radius of the allowable flying area
            around the origin.
    """

    drone_config: MultirotorConfig = QUADX_CF2X
    flight_mode: StrictInt = 0
    flight_dome_size: PositiveFloat = np.inf

    @model_validator(mode="after")
    def _check_flight_mode_supported(self) -> Self:
        """Rejects a `flight_mode` that the vehicle does not implement.

        Returns:
            Self: the validated config.
        """
        check_flight_mode_supported(self.vehicle, self.flight_mode)
        return self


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
            action_space=quadx_action_space(config.flight_mode),
            auxiliary_dim=4,
            flight_mode=config.flight_mode,
        )

    def compute_base_term_trunc_reward(self) -> None:
        """Applies the termination rules that every QuadX task shares."""
        # exceed step count
        self.compute_step_limit()

        # if anything hits the floor, basically game over
        if np.any(self.aviary.contact_array[self.aviary.planeId]):
            self.reward = -100.0
            self.info.collision = True
            self.termination |= True

        # exceed flight dome
        if np.linalg.norm(self.aviary.state(0)[-1]) > self.config.flight_dome_size:
            self.reward = -100.0
            self.info.out_of_bounds = True
            self.termination |= True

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
