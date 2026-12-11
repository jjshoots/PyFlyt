"""Base PyFlyt Environment for a fleet of Fixedwing models using the PettingZoo API."""

from __future__ import annotations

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
    StrictBool,
)
from PyFlyt.core.utils.compile_helpers import jitter
from PyFlyt.core.vehicles import FixedwingConfig
from PyFlyt.core.vehicles.presets import ACROWING
from PyFlyt.env_base.env_config import AngleRepresentation, check_pool_agrees
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.pettingzoo_envs.ma_base_env import (
    MAEnvConfig,
    MAPyFlytBaseEnv,
    MARenderMode,
    ObsT,
)


class MAFixedwingEnvConfig(MAEnvConfig[FixedwingConfig]):
    """What every multi-agent Fixedwing env is built from.

    Attributes:
        vehicle_pool (FrozenSequence[FixedwingConfig | Randomizer[FixedwingConfig]]):
            the vehicles the agents fly; defaults to the aerobatic `ACROWING`
            alone. Any powered fixed-wing works (`rotors` set). Every entry
            must have the same actuator count.
        assisted_flight (StrictBool): whether the action is the compact
            roll, pitch, yaw, thrust command (4 values) instead of one
            command per actuator (`num_actuators` values, 6 for `ACROWING`).
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. An agent farther than this from the
            origin is out (`out_of_bounds`) and its episode ends as a failure.
        max_duration_seconds (PositiveFloat): maximum simulation time of the
            environment.
        angle_representation (AngleRepresentation): whether the observation
            carries the orientation as Euler angles or as a quaternion.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
        world_scale (PositiveFloat): size factor of the ground plane only:
            at 1.0 a flat floor 200 m x 200 m centred on the origin, top face
            at z = 0. It scales nothing else (vehicles, distances, gravity).
    """

    vehicle_pool: FrozenSequence[FixedwingConfig | Randomizer[FixedwingConfig]] = Field(
        default=(ACROWING,), min_length=1, validate_default=True
    )
    assisted_flight: StrictBool = True
    flight_dome_size: PositiveFloat = 300.0
    max_duration_seconds: PositiveFloat = 60.0
    angle_representation: AngleRepresentation = "euler"
    agent_hz: PositiveInt = 30
    world_scale: PositiveFloat = 5.0

    @model_validator(mode="after")
    def _check_vehicle_powered(self) -> Self:
        """Rejects an unpowered vehicle: the fleet flies powered aircraft.

        Returns:
            Self: the validated config.
        """
        for index, vehicle in enumerate(self.pool_vehicles):
            if vehicle.rotors is None:
                raise ValueError(
                    f"The `rotors` of `vehicle_pool[{index}]` must be set: the "
                    "multi-agent fixed-wing envs fly powered aircraft."
                )
        return self

    @model_validator(mode="after")
    def _check_pool_actuators_agree(self) -> Self:
        """Rejects a pool whose vehicles have different actuator counts.

        Returns:
            Self: the validated config.
        """
        check_pool_agrees(
            "actuator count", [v.num_actuators for v in self.pool_vehicles]
        )
        return self


MAFixedwingConfigT = TypeVar("MAFixedwingConfigT", bound=MAFixedwingEnvConfig)
MAFixedwingInfoT = TypeVar("MAFixedwingInfoT", bound=AircraftEnvInfo)


class MAFixedwingBaseEnv(MAPyFlytBaseEnv[ObsT, MAFixedwingConfigT, MAFixedwingInfoT]):
    """Base PyFlyt Environment for a fleet of Fixedwing models using the PettingZoo API."""

    def __init__(
        self,
        config: MAFixedwingConfigT,
        render_mode: None | MARenderMode,
        info_type: type[MAFixedwingInfoT],
    ) -> None:
        """Builds the Fixedwing action space, sized from the vehicle.

        Args:
            config (MAFixedwingConfigT): the config describing this env.
            render_mode (None | MARenderMode): how to render, or ``None`` to
                not render.
            info_type (type[MAFixedwingInfoT]): the info model this env
                reports for every agent.
        """
        num_actuators = config.vehicle.num_actuators
        high = np.ones(4 if config.assisted_flight else num_actuators)
        num_agents = config.num_agents
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_spaces=[spaces.Box(low=-high, high=high, dtype=np.float64)]
            * num_agents,
            auxiliary_dims=[num_actuators] * num_agents,
            flight_modes=[0 if config.assisted_flight else -1] * num_agents,
        )

    def uses_camera(self, agent_id: int) -> bool:
        """Whether the vehicle of an agent carries the onboard camera.

        Args:
            agent_id (int): the agent id.

        Returns:
            bool: when rendering, the first aircraft only.
        """
        return self.render_mode is not None and agent_id == 0

    def post_spawn(self) -> None:
        """Pulls the debug camera back to where the whole fleet is in view."""
        self.aviary.client.resetDebugVisualizerCamera(
            cameraDistance=50,
            cameraYaw=30,
            cameraPitch=-30,
            cameraTargetPosition=[0, 0, 1],
        )

    def actions_to_setpoints(self, actions: FloatArray) -> FloatArray:
        """Maps the agents' actions to the setpoints of the vehicles.

        Args:
            actions (FloatArray): (num_possible_agents, action_dim) actions,
                each value in [-1, 1].

        Returns:
            FloatArray: the actions with the thrust remapped to [0, 1].
        """
        setpoints = actions.copy()
        setpoints[..., -1] = (setpoints[..., -1] / 2.0) + 0.5
        return setpoints

    @staticmethod
    def compute_rotation_forward(orn: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Computes the rotation matrix and forward vector of an aircraft given its orientation.

        Args:
            orn (FloatArray): an [n, 3] array of each drone's orientation

        Returns:
            tuple[FloatArray, FloatArray]: an [n, 3, 3] rotation matrix and an
                [n, 3] forward vector of each aircraft.
        """
        # use the jitted component to generate all the memory intensive copies
        rx, ry, rz, forward_vector = (
            MAFixedwingBaseEnv._jitted_compute_unit_rotation_forward(orn)
        )

        # order of operations for multiplication matters here
        return rz @ ry @ rx, forward_vector

    @staticmethod
    @jitter
    def _jitted_compute_unit_rotation_forward(
        orn: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Jitted unit to compute rotation matrices and forward vectors.

        Args:
            orn (FloatArray): an [n, 3] array of each drone's orientation

        Returns:
            tuple[FloatArray, FloatArray, FloatArray, FloatArray]: the
                [n, 3, 3] rotation matrices about x, y and z, and the [n, 3]
                forward vector of each aircraft.
        """
        # some general stuff
        c, s = np.cos(orn), np.sin(orn)
        eye = np.zeros((orn.shape[0], 3, 3), dtype=np.float64)
        eye[:] = np.eye(3)

        # create the rotation matrix
        rx = eye.copy()
        rx[:, 1, 1] = c[..., 0]
        rx[:, 1, 2] = -s[..., 0]
        rx[:, 2, 1] = s[..., 0]
        rx[:, 2, 2] = c[..., 0]
        ry = eye.copy()
        ry[:, 0, 0] = c[..., 1]
        ry[:, 0, 2] = s[..., 1]
        ry[:, 2, 0] = -s[..., 1]
        ry[:, 2, 2] = c[..., 1]
        rz = eye.copy()
        rz[:, 0, 0] = c[..., 2]
        rz[:, 0, 1] = -s[..., 2]
        rz[:, 1, 0] = s[..., 2]
        rz[:, 1, 1] = c[..., 2]

        # compute forward vector
        forward_vector = np.stack(
            (c[..., 2] * c[..., 1], s[..., 2] * c[..., 1], -s[..., 1]), axis=-1
        )

        return rx, ry, rz, forward_vector
