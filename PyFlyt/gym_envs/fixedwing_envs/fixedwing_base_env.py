"""Base PyFlyt Environment for the Fixedwing model using the Gymnasium API."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import FloatArray, PositiveFloat, StrictInt
from PyFlyt.core.vehicles import FixedwingConfig
from PyFlyt.core.vehicles.presets import FIXEDWING_DEFAULT
from PyFlyt.gym_envs.base_env import ObsT, PyFlytBaseEnv
from PyFlyt.gym_envs.env_config import (
    EnvConfig,
    RenderMode,
    check_flight_mode_supported,
)
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo


class FixedwingEnvConfig(EnvConfig[FixedwingConfig]):
    """What every Fixedwing env is built from.

    Attributes:
        drone_config (FixedwingConfig): the vehicle to fly; defaults to the
            standard plane (`FIXEDWING_DEFAULT`).
        flight_mode (StrictInt): the flight mode of the UAV.
        flight_dome_size (PositiveFloat): radius of the allowable flying area
            around the origin.
    """

    drone_config: FixedwingConfig = FIXEDWING_DEFAULT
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


FixedwingConfigT = TypeVar("FixedwingConfigT", bound=FixedwingEnvConfig)
FixedwingInfoT = TypeVar("FixedwingInfoT", bound=AircraftEnvInfo)


class FixedwingBaseEnv(PyFlytBaseEnv[ObsT, FixedwingConfigT, FixedwingInfoT]):
    """Base PyFlyt Environment for the Fixedwing model using the Gymnasium API."""

    def __init__(
        self,
        config: FixedwingConfigT,
        render_mode: None | RenderMode,
        info_type: type[FixedwingInfoT],
    ) -> None:
        """Builds the Fixedwing action space.

        Args:
            config (FixedwingConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[FixedwingInfoT]): the info model this env reports.
        """
        high = np.ones((4,), dtype=np.float64)
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_space=spaces.Box(low=-high, high=high, dtype=np.float64),
            auxiliary_dim=6,
            flight_mode=config.flight_mode,
        )

    def action_to_setpoint(self, action: FloatArray) -> FloatArray:
        """Maps the agent's action to the setpoint of the vehicle.

        Args:
            action (FloatArray): roll, pitch, yaw and thrust, each in [-1, 1].

        Returns:
            FloatArray: the action with the thrust remapped to [0, 1].
        """
        setpoint = action.copy()
        setpoint[..., -1] = (setpoint[..., -1] / 2.0) + 0.5
        return setpoint

    def compute_base_term_trunc_reward(self) -> None:
        """Applies the termination rules that every Fixedwing task shares."""
        # exceed step count
        self.compute_step_limit()

        # collision
        if np.any(self.aviary.contact_array):
            self.reward = -100.0
            self.info.collision = True
            self.termination |= True

        # exceed flight dome
        if np.linalg.norm(self.aviary.state(0)[-1]) > self.config.flight_dome_size:
            self.reward = -100.0
            self.info.out_of_bounds = True
            self.termination |= True
