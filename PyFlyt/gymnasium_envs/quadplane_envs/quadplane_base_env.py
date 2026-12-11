"""Base PyFlyt Environment for the Quadplane model using the Gymnasium API."""

from __future__ import annotations

import math
from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer
from PyFlyt.base.types import FloatArray, FrozenSequence, PositiveFloat, Vec3
from PyFlyt.core.vehicles import QuadplaneConfig, SetpointBounds
from PyFlyt.core.vehicles.presets import QUADPLANE_DEFAULT
from PyFlyt.env_base.env_config import EnvConfig, RenderMode, check_pool_agrees
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.base_env import ObsT, PyFlytBaseEnv


class QuadplaneEnvConfig(EnvConfig[QuadplaneConfig]):
    """What every Quadplane env is built from.

    Attributes:
        vehicle_pool (FrozenSequence[QuadplaneConfig | Randomizer[QuadplaneConfig]]):
            the vehicles to fly, one per episode; defaults to the quadplane
            VTOL (`QUADPLANE_DEFAULT`) alone. Every entry must have the same
            actuator counts and the same cruise thrust axis.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin.
    """

    vehicle_pool: FrozenSequence[QuadplaneConfig | Randomizer[QuadplaneConfig]] = Field(
        default=(QUADPLANE_DEFAULT,), min_length=1, validate_default=True
    )
    flight_dome_size: PositiveFloat = math.inf

    @model_validator(mode="after")
    def _check_cruise_rotors_aligned(self) -> Self:
        """Rejects cruise rotors that push along different axes.

        The env reads one forward axis from the cruise rotors (see
        :attr:`forward_axis`), so every cruise rotor must share it.

        Returns:
            Self: the validated config.
        """
        for index, vehicle in enumerate(self.pool_vehicles):
            units = {rotor.thrust_unit for rotor in vehicle.cruise_rotors.rotors}
            if len(units) > 1:
                raise ValueError(
                    f"Every rotor of `vehicle_pool[{index}].cruise_rotors` must "
                    f"have the same `thrust_unit`: the env reads one forward "
                    f"axis from them. Got {sorted(units)}."
                )
        return self

    @model_validator(mode="after")
    def _check_pool_actuators_agree(self) -> Self:
        """Rejects a pool whose vehicles differ in actuators or in forward axis.

        Returns:
            Self: the validated config.
        """
        check_pool_agrees(
            "(lift rotor count, cruise rotor count, surface count, cruise "
            "`thrust_unit`)",
            [
                (
                    len(v.lift_rotors.rotors),
                    len(v.cruise_rotors.rotors),
                    len(v.surfaces.surfaces),
                    v.cruise_rotors.rotors[0].thrust_unit,
                )
                for v in self.pool_vehicles
            ],
        )
        return self

    @property
    def action_bounds(self) -> SetpointBounds:
        """The bounds of the action: one value per actuator, in flight mode -1.

        Returns:
            SetpointBounds: [0, 1] for each lift and cruise rotor, then
                [-1, 1] for each surface; the order of flight mode -1.
        """
        vehicle = self.vehicle
        num_rotors = len(vehicle.lift_rotors.rotors) + len(vehicle.cruise_rotors.rotors)
        num_surfaces = len(vehicle.surfaces.surfaces)
        return SetpointBounds(
            low=(0.0,) * num_rotors + (-1.0,) * num_surfaces,
            high=(1.0,) * (num_rotors + num_surfaces),
        )

    @property
    def num_lift_rotors(self) -> int:
        """Number of lift rotors: the first values of the action.

        Returns:
            int: the length of the vehicle's `lift_rotors.rotors`.
        """
        return len(self.vehicle.lift_rotors.rotors)

    @property
    def forward_axis(self) -> Vec3:
        """The body-frame axis along which the cruise rotors push.

        Returns:
            Vec3: the `thrust_unit` of the first cruise rotor.
        """
        return self.vehicle.cruise_rotors.rotors[0].thrust_unit


QuadplaneConfigT = TypeVar("QuadplaneConfigT", bound=QuadplaneEnvConfig)
QuadplaneInfoT = TypeVar("QuadplaneInfoT", bound=AircraftEnvInfo)


class QuadplaneBaseEnv(PyFlytBaseEnv[ObsT, QuadplaneConfigT, QuadplaneInfoT]):
    """Base PyFlyt Environment for the Quadplane model using the Gymnasium API.

    The vehicle flies in flight mode -1: the action is one command per
    actuator, which is the only mode that reaches the cruise rotors and the
    surfaces. A task adds its own contact rules: a quadplane may stand on the
    ground, so this base does not end the episode on contact.
    """

    def __init__(
        self,
        config: QuadplaneConfigT,
        render_mode: None | RenderMode,
        info_type: type[QuadplaneInfoT],
    ) -> None:
        """Builds the Quadplane action space, sized from the vehicle.

        Args:
            config (QuadplaneConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[QuadplaneInfoT]): the info model this env reports.
        """
        bounds = config.action_bounds
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_space=spaces.Box(
                low=np.array(bounds.low),
                high=np.array(bounds.high),
                dtype=np.float64,
            ),
            # one auxiliary value per actuator: the throttle of each rotor,
            # then the actuation of each surface
            auxiliary_dim=len(bounds.low),
            flight_mode=-1,
        )

    def compute_base_term_trunc_reward(self) -> None:
        """Applies the termination rules that every Quadplane task shares."""
        # exceed step count
        self.compute_step_limit()

        # exceed flight dome
        if np.linalg.norm(self.aviary.state(0)[-1]) > self.config.flight_dome_size:
            self.info.out_of_bounds = True
            self.mark_failure()

    def forward_speed(self, lin_vel: FloatArray) -> float:
        """The body-frame linear velocity along the cruise thrust axis.

        Args:
            lin_vel (FloatArray): (3,) body-frame linear velocity, m/s.

        Returns:
            float: the forward speed, m/s; negative when flying backwards.
        """
        return float(np.dot(lin_vel, self.config.forward_axis))
