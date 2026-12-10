"""Base PyFlyt Environment for the airship using the Gymnasium API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import StrictInt, Vec3
from PyFlyt.core.vehicles import AirshipConfig, ModeControllerConfig, SetpointBounds
from PyFlyt.core.vehicles.presets import AIRSHIP_DEFAULT
from PyFlyt.gym_envs.base_env import ObsT, PyFlytBaseEnv
from PyFlyt.gym_envs.env_config import (
    EnvConfig,
    RenderMode,
    check_flight_mode_supported,
    custom_mode_bounds,
)
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo


def airship_action_bounds(
    flight_mode: int,
    num_thrusters: int,
    mode_controllers: Sequence[ModeControllerConfig],
) -> SetpointBounds:
    """The finite action bounds of an airship env flown in `flight_mode`.

    Mode 0 (``[forward, yaw, climb]``) has 3 values in [-1, 1] and needs
    exactly 2 thrusters. Mode -1 (the pwm of each thruster, then the tilt of
    each gimbal) has ``2 * num_thrusters`` values in [-1, 1]. A custom mode
    takes the bounds that its mode controller declares.

    Args:
        flight_mode (int): the flight mode of the vehicle.
        num_thrusters (int): the thruster count of the vehicle.
        mode_controllers (Sequence[ModeControllerConfig]): the custom modes of
            the vehicle.

    Returns:
        SetpointBounds: the bounds of each action value.

    Raises:
        ValueError: if mode 0 is asked of an airship that does not have 2
            thrusters, or a custom mode declares no bounds.
    """
    if flight_mode == 0:
        if num_thrusters != 2:
            raise ValueError(
                f"`flight_mode` ({flight_mode}) is the [forward, yaw, climb] "
                f"mixer of a two-thruster airship, but the vehicle has "
                f"{num_thrusters} thrusters; use `flight_mode` -1."
            )
        return SetpointBounds(low=[-1.0] * 3, high=[1.0] * 3)
    if flight_mode == -1:
        size = 2 * num_thrusters
        return SetpointBounds(low=[-1.0] * size, high=[1.0] * size)
    return custom_mode_bounds(flight_mode, mode_controllers, "airship")


class AirshipEnvConfig(EnvConfig[AirshipConfig]):
    """What every airship env is built from.

    Attributes:
        drone_config (AirshipConfig): the vehicle to fly; defaults to the
            thrust-vectored blimp (`AIRSHIP_DEFAULT`).
        flight_mode (StrictInt): the flight mode of the airship; it fixes the
            meaning and the bounds of the action.
        start_pos (Vec3): spawn position of the vehicle.
    """

    drone_config: AirshipConfig = AIRSHIP_DEFAULT
    flight_mode: StrictInt = 0
    start_pos: Vec3 = (0.0, 0.0, 5.0)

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
        """Rejects a config whose action bounds cannot be built.

        Returns:
            Self: the validated config.
        """
        _ = self.action_bounds
        return self

    @property
    def action_bounds(self) -> SetpointBounds:
        """The bounds of the action of the configured flight mode.

        Returns:
            SetpointBounds: see :func:`airship_action_bounds`.
        """
        return airship_action_bounds(
            self.flight_mode,
            len(self.vehicle.thrusters.rotors),
            self.vehicle.mode_controllers,
        )

    @property
    def auxiliary_dim(self) -> int:
        """Size of the auxiliary state in the observation.

        Returns:
            int: one throttle per thruster, then 2 axis states per gimbal.
        """
        return len(self.vehicle.thrusters.rotors) + 2 * len(self.vehicle.gimbal.gimbals)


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
