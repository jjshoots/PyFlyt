"""Base PyFlyt Environment for the airship using the Gymnasium API."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer
from PyFlyt.base.types import FrozenSequence, StrictInt, Vec3
from PyFlyt.core.vehicles import AirshipConfig, SetpointBounds
from PyFlyt.core.vehicles.presets import AIRSHIP_DEFAULT
from PyFlyt.env_base.action_bounds import airship_action_bounds
from PyFlyt.env_base.env_config import (
    EnvConfig,
    RenderMode,
    check_flight_mode_supported,
    check_pool_agrees,
)
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.base_env import ObsT, PyFlytBaseEnv


class AirshipEnvConfig(EnvConfig[AirshipConfig]):
    """What every airship env is built from.

    Attributes:
        vehicle_pool (FrozenSequence[AirshipConfig | Randomizer[AirshipConfig]]):
            the vehicles to fly, one per episode; defaults to the
            thrust-vectored blimp (`AIRSHIP_DEFAULT`) alone. Every entry must
            give the same action bounds and auxiliary state size.
        flight_mode (StrictInt): the flight mode of the airship; it fixes the
            meaning and the bounds of the action.
        start_pos (Vec3): spawn position of the vehicle.
    """

    vehicle_pool: FrozenSequence[AirshipConfig | Randomizer[AirshipConfig]] = Field(
        default=(AIRSHIP_DEFAULT,), min_length=1, validate_default=True
    )
    flight_mode: StrictInt = 0
    start_pos: Vec3 = (0.0, 0.0, 5.0)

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
        """Rejects a config whose action bounds cannot be built.

        Returns:
            Self: the validated config.
        """
        _ = self.action_bounds
        return self

    @model_validator(mode="after")
    def _check_pool_sizes_agree(self) -> Self:
        """Rejects a pool whose vehicles give different action bounds or auxiliary sizes.

        Returns:
            Self: the validated config.
        """
        check_pool_agrees(
            "action bounds and auxiliary state size",
            [
                (self.vehicle_action_bounds(v), self.vehicle_auxiliary_dim(v))
                for v in self.pool_vehicles
            ],
        )
        return self

    def vehicle_action_bounds(self, vehicle: AirshipConfig) -> SetpointBounds:
        """The bounds of the action of the configured flight mode, for one vehicle.

        Args:
            vehicle (AirshipConfig): a vehicle of the pool.

        Returns:
            SetpointBounds: see :func:`~PyFlyt.env_base.action_bounds.airship_action_bounds`.
        """
        return airship_action_bounds(
            self.flight_mode, len(vehicle.thrusters.rotors), vehicle.mode_controllers
        )

    @staticmethod
    def vehicle_auxiliary_dim(vehicle: AirshipConfig) -> int:
        """Size of the auxiliary state of one vehicle.

        Args:
            vehicle (AirshipConfig): a vehicle of the pool.

        Returns:
            int: one throttle per thruster, then 2 axis states per gimbal.
        """
        return len(vehicle.thrusters.rotors) + 2 * len(vehicle.gimbal.gimbals)

    @property
    def action_bounds(self) -> SetpointBounds:
        """The bounds of the action of the configured flight mode.

        Every entry of the pool has the same bounds (`_check_pool_sizes_agree`).

        Returns:
            SetpointBounds: see :func:`~PyFlyt.env_base.action_bounds.airship_action_bounds`.
        """
        return self.vehicle_action_bounds(self.vehicle)

    @property
    def auxiliary_dim(self) -> int:
        """Size of the auxiliary state in the observation.

        Returns:
            int: one throttle per thruster, then 2 axis states per gimbal.
        """
        return self.vehicle_auxiliary_dim(self.vehicle)


AirshipConfigT = TypeVar("AirshipConfigT", bound=AirshipEnvConfig)
AirshipInfoT = TypeVar("AirshipInfoT", bound=AircraftEnvInfo)


class AirshipBaseEnv(PyFlytBaseEnv[ObsT, AirshipConfigT, AirshipInfoT]):
    """Base PyFlyt Environment for the airship using the Gymnasium API.

    The action is the setpoint of the configured flight mode; any contact
    ends the episode as a failure.
    """

    def __init__(
        self,
        config: AirshipConfigT,
        render_mode: None | RenderMode,
        info_type: type[AirshipInfoT],
    ) -> None:
        """Builds the airship action space for the configured flight mode.

        Args:
            config (AirshipConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[AirshipInfoT]): the info model this env reports.
        """
        bounds = config.action_bounds
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_space=spaces.Box(
                low=np.array(bounds.low), high=np.array(bounds.high), dtype=np.float64
            ),
            auxiliary_dim=config.auxiliary_dim,
            flight_mode=config.flight_mode,
        )

    def compute_base_term_trunc_reward(self) -> None:
        """Applies the termination rules that every airship task shares."""
        # exceed step count
        self.compute_step_limit()

        # any contact, with the floor or anything else
        if np.any(self.aviary.contact_array):
            self.info.collision = True
            self.mark_failure()
