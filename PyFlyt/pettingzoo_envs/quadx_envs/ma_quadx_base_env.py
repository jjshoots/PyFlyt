"""Base PyFlyt Environment for a fleet of QuadX models using the PettingZoo API."""

from __future__ import annotations

import math
from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    PositiveFloat,
    PositiveInt,
    StrictInt,
    Vec3,
)
from PyFlyt.core.vehicles import MultirotorConfig, SetpointBounds
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.env_base.action_bounds import quadx_action_bounds
from PyFlyt.env_base.env_config import (
    AngleRepresentation,
    check_flight_mode_supported,
    check_pool_agrees,
)
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.pettingzoo_envs.ma_base_env import (
    MAEnvConfig,
    MAPyFlytBaseEnv,
    MARenderMode,
    ObsT,
)


def quadx_action_space(bounds: SetpointBounds) -> spaces.Box:
    """The action space of one agent that some action bounds describe.

    Args:
        bounds (SetpointBounds): the bounds, from
            :func:`~PyFlyt.env_base.action_bounds.quadx_action_bounds`.

    Returns:
        spaces.Box: a float64 box from `low` to `high`.
    """
    return spaces.Box(
        low=np.array(bounds.low), high=np.array(bounds.high), dtype=np.float64
    )


class MAQuadXFleetEnvConfig(MAEnvConfig[MultirotorConfig]):
    """What every multi-agent env with a QuadX action space is built from.

    It holds the vehicle, the flight mode and the action bounds, and no spawn
    poses: a task that places its vehicles itself builds on this class, a
    task with fixed spawn poses on :class:`MAQuadXEnvConfig`.

    Attributes:
        vehicle_pool (FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]]):
            the vehicles the agents fly; defaults to the Crazyflie quad-X
            (`QUADX_CF2X`) alone. Any multirotor works: the auxiliary state
            and a flight mode -1 action have one value per rotor. Every entry
            must have the same rotor count and the same action bounds.
        flight_mode (StrictInt): the flight mode of every vehicle.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. An agent farther than this from the
            origin is out (`out_of_bounds`) and its episode ends as a failure.
            A flight mode that commands a position needs it finite: it bounds
            that action (x and y in [-size, size], the height in [0, size]).
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s; the action is in [-`max_setpoint_velocity`,
            `max_setpoint_velocity`].
        angle_representation (AngleRepresentation): whether the observation
            carries the orientation as Euler angles or as a quaternion.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
    """

    vehicle_pool: FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]] = (
        Field(default=(QUADX_CF2X,), min_length=1, validate_default=True)
    )
    flight_mode: StrictInt = 0
    flight_dome_size: PositiveFloat = 10.0
    max_setpoint_velocity: PositiveFloat = math.pi
    angle_representation: AngleRepresentation = "euler"
    agent_hz: PositiveInt = 40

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
    def _check_pool_sizes_agree(self) -> Self:
        """Rejects a pool whose vehicles differ in rotor count or action bounds.

        Every agent has the same spaces, whichever entry it flies.

        Returns:
            Self: the validated config.
        """
        check_pool_agrees(
            f"rotor count and action bounds in `flight_mode` {self.flight_mode}",
            [
                (len(v.rotors.rotors), self.vehicle_action_bounds(v))
                for v in self.pool_vehicles
            ],
        )
        return self

    def vehicle_action_bounds(self, vehicle: MultirotorConfig) -> SetpointBounds:
        """The bounds of the action of the configured flight mode, for one vehicle.

        Args:
            vehicle (MultirotorConfig): a vehicle of the pool.

        Returns:
            SetpointBounds: see
                :func:`~PyFlyt.env_base.action_bounds.quadx_action_bounds`.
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

        Every entry of the pool has the same bounds (`_check_pool_sizes_agree`).

        Returns:
            SetpointBounds: see
                :func:`~PyFlyt.env_base.action_bounds.quadx_action_bounds`.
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
        """Size of the auxiliary state in the observation.

        Returns:
            int: one throttle per rotor of the vehicle, `num_rotors`.
        """
        return self.num_rotors


class MAQuadXEnvConfig(MAQuadXFleetEnvConfig):
    """What every multi-agent QuadX env with fixed spawn poses is built from.

    Attributes:
        vehicle_pool (FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]]):
            the vehicles the agents fly; defaults to the Crazyflie quad-X
            (`QUADX_CF2X`) alone. Any multirotor works: the auxiliary state
            and a flight mode -1 action have one value per rotor. Every entry
            must have the same rotor count and the same action bounds.
        start_pos (FrozenSequence[Vec3]): spawn position of every agent; its length is
            the number of agents.
        start_orn (FrozenSequence[Vec3]): spawn orientation of every agent, in Euler
            angles (radians); one per entry of `start_pos`.
        flight_mode (StrictInt): the flight mode of every vehicle.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. An agent farther than this from the
            origin is out (`out_of_bounds`) and its episode ends as a failure.
            A flight mode that commands a position needs it finite: it bounds
            that action (x and y in [-size, size], the height in [0, size]).
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s; the action is in [-`max_setpoint_velocity`,
            `max_setpoint_velocity`].
        angle_representation (AngleRepresentation): whether the observation
            carries the orientation as Euler angles or as a quaternion.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
    """

    start_pos: FrozenSequence[Vec3] = Field(
        default=(
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
        ),
        min_length=1,
        validate_default=True,
    )
    start_orn: FrozenSequence[Vec3] = Field(
        default=((0.0, 0.0, 0.0),) * 4, validate_default=True
    )

    @model_validator(mode="after")
    def _check_one_start_orn_per_start_pos(self) -> Self:
        """Rejects spawn orientations that do not pair with the spawn positions.

        Returns:
            Self: the validated config.
        """
        if len(self.start_orn) != len(self.start_pos):
            raise ValueError(
                f"`start_orn` ({len(self.start_orn)} entries) must have one "
                f"entry per agent, as `start_pos` ({len(self.start_pos)} "
                f"entries) does."
            )
        return self

    @property
    def num_agents(self) -> int:
        """Number of agents, and of vehicles, in the env.

        Returns:
            int: the number of entries of `start_pos`.
        """
        return len(self.start_pos)


MAQuadXFleetConfigT = TypeVar("MAQuadXFleetConfigT", bound=MAQuadXFleetEnvConfig)
MAQuadXConfigT = TypeVar("MAQuadXConfigT", bound=MAQuadXEnvConfig)
MAQuadXInfoT = TypeVar("MAQuadXInfoT", bound=AircraftEnvInfo)


class MAQuadXFleetEnv(MAPyFlytBaseEnv[ObsT, MAQuadXFleetConfigT, MAQuadXInfoT]):
    """Base PettingZoo env for a fleet of QuadX models that the task places.

    It builds the QuadX action space of every agent; the task implements
    `spawn_poses`.
    """

    def __init__(
        self,
        config: MAQuadXFleetConfigT,
        render_mode: None | MARenderMode,
        info_type: type[MAQuadXInfoT],
    ) -> None:
        """Builds the QuadX action space for the configured flight mode.

        Args:
            config (MAQuadXFleetConfigT): the config describing this env.
            render_mode (None | MARenderMode): how to render, or ``None`` to
                not render.
            info_type (type[MAQuadXInfoT]): the info model this env reports
                for every agent.
        """
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_spaces=[quadx_action_space(config.action_bounds)]
            * config.num_agents,
            auxiliary_dims=[config.auxiliary_dim] * config.num_agents,
            flight_modes=[config.flight_mode] * config.num_agents,
        )


class MAQuadXBaseEnv(MAQuadXFleetEnv[ObsT, MAQuadXConfigT, MAQuadXInfoT]):
    """Base PyFlyt Environment for a fleet of QuadX models using the PettingZoo API.

    The vehicles spawn at the `start_pos` / `start_orn` of the config.
    """

    # TODO: make it so results don't have to be computed every aviary step;
    # moving to compute-once changes the summed rewards (patterns.md, Open 2)
    results_per_substep = True

    def spawn_poses(self) -> tuple[FloatArray, FloatArray]:
        """Where every vehicle spawns this episode.

        Returns:
            tuple[FloatArray, FloatArray]: the configured (num_agents, 3)
                positions and (num_agents, 3) Euler orientations.
        """
        return (
            np.array(self.config.start_pos, dtype=np.float64),
            np.array(self.config.start_orn, dtype=np.float64),
        )
