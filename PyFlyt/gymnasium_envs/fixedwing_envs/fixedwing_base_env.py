"""Base PyFlyt Environment for the Fixedwing model using the Gymnasium API."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer
from PyFlyt.base.types import FloatArray, FrozenSequence, PositiveFloat, StrictInt
from PyFlyt.core.vehicles import FixedwingConfig
from PyFlyt.core.vehicles.presets import FIXEDWING_DEFAULT
from PyFlyt.env_base.env_config import (
    EnvConfig,
    RenderMode,
    check_flight_mode_supported,
    check_pool_agrees,
)
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.base_env import ObsT, PyFlytBaseEnv


class FixedwingEnvConfig(EnvConfig[FixedwingConfig]):
    """What every Fixedwing env is built from.

    Attributes:
        vehicle_pool (FrozenSequence[FixedwingConfig | Randomizer[FixedwingConfig]]):
            the vehicles to fly, one per episode; defaults to the standard
            plane (`FIXEDWING_DEFAULT`) alone. An unpowered vehicle
            (`rotors=None`, e.g. `GLIDER`) flies with a 3-value action. Every
            entry must have the same actuator and rotor counts.
        flight_mode (StrictInt): the flight mode of the vehicle.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. `inf` (the default) sets no bound.
    """

    vehicle_pool: FrozenSequence[FixedwingConfig | Randomizer[FixedwingConfig]] = Field(
        default=(FIXEDWING_DEFAULT,), min_length=1, validate_default=True
    )
    flight_mode: StrictInt = 0
    flight_dome_size: PositiveFloat = np.inf

    @model_validator(mode="after")
    def _check_flight_mode_supported(self) -> Self:
        """Rejects a `flight_mode` that a vehicle of the pool does not implement.

        Returns:
            Self: the validated config.
        """
        check_flight_mode_supported(self.pool_vehicles, self.flight_mode)
        return self

    @model_validator(mode="after")
    def _check_pool_actuators_agree(self) -> Self:
        """Rejects a pool whose vehicles have different actuator or rotor counts.

        Returns:
            Self: the validated config.
        """
        check_pool_agrees(
            "(actuator count, rotor count)",
            [
                (v.num_actuators, 0 if v.rotors is None else len(v.rotors.rotors))
                for v in self.pool_vehicles
            ],
        )
        return self


FixedwingConfigT = TypeVar("FixedwingConfigT", bound=FixedwingEnvConfig)
FixedwingInfoT = TypeVar("FixedwingInfoT", bound=AircraftEnvInfo)


class FixedwingBaseEnv(PyFlytBaseEnv[ObsT, FixedwingConfigT, FixedwingInfoT]):
    """Base PyFlyt Environment for the Fixedwing model using the Gymnasium API.

    In flight mode -1 the action is one command per actuator: each surface,
    then each rotor. In the other modes it is roll, pitch, yaw and thrust for
    a powered vehicle, and roll, pitch and yaw for an unpowered one. The
    auxiliary state has one value per actuator of the vehicle.
    """

    def __init__(
        self,
        config: FixedwingConfigT,
        render_mode: None | RenderMode,
        info_type: type[FixedwingInfoT],
    ) -> None:
        """Builds the Fixedwing action space, sized from the vehicle.

        Args:
            config (FixedwingConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[FixedwingInfoT]): the info model this env reports.
        """
        vehicle = config.vehicle
        powered = vehicle.rotors is not None
        num_rotors = 0 if vehicle.rotors is None else len(vehicle.rotors.rotors)
        if config.flight_mode == -1:
            # one command per actuator; the rotor commands come last
            action_dim, num_thrusts = vehicle.num_actuators, num_rotors
        else:
            action_dim, num_thrusts = (4, 1) if powered else (3, 0)
        high = np.ones((action_dim,), dtype=np.float64)
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_space=spaces.Box(low=-high, high=high, dtype=np.float64),
            auxiliary_dim=vehicle.num_actuators,
            flight_mode=config.flight_mode,
        )
        self.powered: bool = powered
        self.raw_actuation: bool = config.flight_mode == -1
        self.num_thrusts: int = num_thrusts

    def action_to_setpoint(self, action: FloatArray) -> FloatArray:
        """Maps the agent's action to the setpoint of the vehicle.

        Args:
            action (FloatArray): each value in [-1, 1]. In flight mode -1, one
                command per surface, then one per rotor. Else roll, pitch, yaw
                and thrust; roll, pitch and yaw only for an unpowered vehicle.

        Returns:
            FloatArray: the action with each thrust remapped to [0, 1]; for an
                unpowered vehicle outside flight mode -1, the action with a
                zero thrust appended.
        """
        if not self.powered and not self.raw_actuation:
            return np.concatenate([action, np.zeros((1,), dtype=np.float64)])
        setpoint = action.copy()
        if self.num_thrusts:
            thrusts = setpoint[..., -self.num_thrusts :]
            setpoint[..., -self.num_thrusts :] = (thrusts / 2.0) + 0.5
        return setpoint

    def compute_base_term_trunc_reward(self) -> None:
        """Applies the termination rules that every Fixedwing task shares."""
        # exceed step count
        self.compute_step_limit()

        # collision
        if np.any(self.aviary.contact_array):
            self.info.collision = True
            self.mark_failure()

        # exceed flight dome
        if np.linalg.norm(self.aviary.state(0)[-1]) > self.config.flight_dome_size:
            self.info.out_of_bounds = True
            self.mark_failure()
