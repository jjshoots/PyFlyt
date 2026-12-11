"""Base PyFlyt Environment for the QuadX model using the Gymnasium API."""

from __future__ import annotations

import math
from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer
from PyFlyt.base.types import FloatArray, FrozenSequence, PositiveFloat, StrictInt
from PyFlyt.core.vehicles import (
    MultirotorConfig,
    SetpointBounds,
)
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.env_base.action_bounds import quadx_action_bounds
from PyFlyt.env_base.env_config import (
    EnvConfig,
    RenderMode,
    check_flight_mode_supported,
    check_pool_agrees,
)
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.base_env import Matrix, ObsT, PyFlytBaseEnv


def quadx_action_space(bounds: SetpointBounds) -> spaces.Box:
    """The action space that some action bounds describe.

    Args:
        bounds (SetpointBounds): the bounds, from
            :func:`~PyFlyt.env_base.action_bounds.quadx_action_bounds`.

    Returns:
        spaces.Box: a float64 box from `low` to `high`.
    """
    return spaces.Box(
        low=np.array(bounds.low), high=np.array(bounds.high), dtype=np.float64
    )


class QuadXEnvConfig(EnvConfig[MultirotorConfig]):
    """What every QuadX env is built from.

    Attributes:
        vehicle_pool (FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]]):
            the vehicles to fly, one per episode; defaults to the Crazyflie
            quad-X (`QUADX_CF2X`) alone. Any multirotor works. The auxiliary
            state has one value per rotor of the largest vehicle of the pool,
            zero-padded for a smaller one. Every entry must fly `flight_mode`
            with the same action bounds, so flight mode -1 (one pwm per
            rotor) needs one rotor count over the pool.
        flight_mode (StrictInt): the flight mode of the vehicle; it fixes the
            meaning and the bounds of the action.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. `inf` (the default) sets no bound. A flight mode that
            commands a position needs it finite: it bounds that action (x and y
            in [-size, size], the height in [0, size]).
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s; the action is in [-`max_setpoint_velocity`,
            `max_setpoint_velocity`].
    """

    vehicle_pool: FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]] = (
        Field(default=(QUADX_CF2X,), min_length=1, validate_default=True)
    )
    flight_mode: StrictInt = 0
    flight_dome_size: PositiveFloat = np.inf
    max_setpoint_velocity: PositiveFloat = math.pi

    @model_validator(mode="after")
    def _check_flight_mode_supported(self) -> Self:
        """Rejects a `flight_mode` that a vehicle of the pool does not implement.

        Returns:
            Self: the validated config.
        """
        check_flight_mode_supported(self.pool_vehicles, self.flight_mode)
        return self

    @model_validator(mode="after")
    def _check_action_bounds_finite(self) -> Self:
        """Rejects a config whose action space would have an infinite bound.

        Returns:
            Self: the validated config.
        """
        _ = self.action_bounds
        return self

    @model_validator(mode="after")
    def _check_pool_action_bounds_agree(self) -> Self:
        """Rejects a pool whose vehicles give `flight_mode` different action bounds.

        Returns:
            Self: the validated config.
        """
        check_pool_agrees(
            f"action bounds in `flight_mode` {self.flight_mode}",
            [self.vehicle_action_bounds(v) for v in self.pool_vehicles],
        )
        return self

    def vehicle_action_bounds(self, vehicle: MultirotorConfig) -> SetpointBounds:
        """The bounds of the action of the configured flight mode, for one vehicle.

        Args:
            vehicle (MultirotorConfig): a vehicle of the pool.

        Returns:
            SetpointBounds: see :func:`~PyFlyt.env_base.action_bounds.quadx_action_bounds`.
        """
        return quadx_action_bounds(
            self.flight_mode,
            self.flight_dome_size,
            self.max_setpoint_velocity,
            vehicle.mode_controllers,
            len(vehicle.rotors.rotors),
        )

    @property
    def action_bounds(self) -> SetpointBounds:
        """The bounds of the action of the configured flight mode.

        Every entry of the pool has the same bounds
        (`_check_pool_action_bounds_agree`).

        Returns:
            SetpointBounds: see :func:`~PyFlyt.env_base.action_bounds.quadx_action_bounds`.
        """
        return self.vehicle_action_bounds(self.vehicle)

    @property
    def num_rotors(self) -> int:
        """Number of rotors of the vehicle: the size of a flight mode -1 action.

        Returns:
            int: the length of `vehicle.rotors.rotors`.
        """
        return len(self.vehicle.rotors.rotors)

    @property
    def auxiliary_dim(self) -> int:
        """Size of the auxiliary state: one slot per rotor of the largest vehicle.

        Returns:
            int: the largest rotor count of the pool; a vehicle with fewer
                rotors fills the remaining slots with zeros.
        """
        return max(len(vehicle.rotors.rotors) for vehicle in self.pool_vehicles)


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
            auxiliary_dim=config.auxiliary_dim,
            flight_mode=config.flight_mode,
        )

    def compute_auxiliary(self) -> FloatArray:
        """Returns the rotor throttles, padded with zeros to `auxiliary_dim`.

        Returns:
            FloatArray: (auxiliary_dim,) throttles, zeros after the last rotor
                of a vehicle smaller than the largest of the pool.
        """
        aux_state = self.aviary.aux_state(0)
        padded = np.zeros((self.auxiliary_space.shape[0],))
        padded[: aux_state.shape[0]] = aux_state
        return padded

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
