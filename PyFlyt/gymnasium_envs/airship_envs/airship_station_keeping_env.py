"""Airship Station Keeping Environment."""

from __future__ import annotations

import math
import os

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import (
    FloatArray,
    NonNegativeFloat,
    NonNegativeVec3,
    PositiveFloat,
    StrictBool,
    Vec3,
)
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.wind import GustWindConfig
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.airship_envs.airship_base_env import (
    AirshipBaseEnv,
    AirshipEnvConfig,
)

MIN_SPAWN_HEIGHT: float = 1.0
"""Lowest allowed spawn height of the base link, m; the airship's lowest point
is 0.1 m under it."""


class AirshipStationKeepingEnvConfig(AirshipEnvConfig):
    """Config of the airship station-keeping task.

    Attributes:
        sparse_reward (StrictBool): only the on-station term, with no distance
            or heading shaping.
        station_pos (Vec3): the point to hold, m, ground frame.
        station_yaw (None | float): the heading to hold, rad; ``None`` is any
            heading. In a crosswind a fixed heading can be impossible to hold:
            the airship cannot move sideways.
        station_tolerance (PositiveFloat): radius of "on station", m; less
            than `max_station_distance`.
        heading_tolerance (PositiveFloat): heading error allowed on station,
            rad; used only with `station_yaw`.
        max_station_distance (PositiveFloat): farther than this from the
            station is a failure (`out_of_bounds`), m.
        spawn_offset (NonNegativeVec3): half-widths of the uniform spawn box
            around `start_pos`, m.
        spawn_yaw_range (NonNegativeFloat): the spawn yaw is `start_orn[2]`
            plus a uniform draw in [-`spawn_yaw_range`, `spawn_yaw_range`],
            rad.
        wind (None | AnyWindFieldConfig): the wind field of every episode,
            seeded by the env's generator; defaults to a 1.5 m/s gusty wind
            along +x.
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated.
    """

    sparse_reward: StrictBool = False
    station_pos: Vec3 = (0.0, 0.0, 5.0)
    station_yaw: None | float = None
    station_tolerance: PositiveFloat = 1.0
    heading_tolerance: PositiveFloat = 0.3
    max_station_distance: PositiveFloat = 10.0
    spawn_offset: NonNegativeVec3 = (2.0, 2.0, 0.5)
    spawn_yaw_range: NonNegativeFloat = math.pi
    wind: None | AnyWindFieldConfig = GustWindConfig(
        mean_velocity=(1.5, 0.0, 0.0), intensity=(0.4, 0.4, 0.1), time_constant=2.0
    )
    max_duration_seconds: PositiveFloat = 60.0

    @model_validator(mode="after")
    def _check_station_tolerance_inside_max_distance(self) -> Self:
        """Rejects an on-station radius that reaches the failure radius.

        Returns:
            Self: the validated config.
        """
        if self.station_tolerance >= self.max_station_distance:
            raise ValueError(
                f"`station_tolerance` ({self.station_tolerance}) must be less "
                f"than `max_station_distance` ({self.max_station_distance})."
            )
        return self

    @model_validator(mode="after")
    def _check_spawn_inside_max_distance(self) -> Self:
        """Rejects a spawn box that can start an episode as a failure.

        Returns:
            Self: the validated config.
        """
        reach = float(
            np.linalg.norm(np.subtract(self.start_pos, self.station_pos))
            + np.linalg.norm(self.spawn_offset)
        )
        if reach >= self.max_station_distance:
            raise ValueError(
                f"The spawn box (`start_pos` {self.start_pos} plus "
                f"`spawn_offset` {self.spawn_offset}) reaches {reach:.2f} m from "
                f"`station_pos` {self.station_pos}; it must stay inside "
                f"`max_station_distance` ({self.max_station_distance})."
            )
        return self

    @model_validator(mode="after")
    def _check_spawn_clear_of_ground(self) -> Self:
        """Rejects a spawn box that can put the airship into the floor.

        Returns:
            Self: the validated config.
        """
        lowest = self.start_pos[2] - self.spawn_offset[2]
        if lowest < MIN_SPAWN_HEIGHT:
            raise ValueError(
                f"`start_pos` z ({self.start_pos[2]}) minus `spawn_offset` z "
                f"({self.spawn_offset[2]}) must be at least MIN_SPAWN_HEIGHT "
                f"({MIN_SPAWN_HEIGHT} m), got {lowest}."
            )
        return self

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> AirshipStationKeepingEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            AirshipStationKeepingEnv: the env.
        """
        return AirshipStationKeepingEnv(self, render_mode)


class AirshipStationKeepingEnvInfo(AircraftEnvInfo):
    """Info of the airship station-keeping task.

    Attributes:
        out_of_bounds (StrictBool): the airship went farther than
            `max_station_distance` from the station.
        env_complete (StrictBool): never set; the task has no success event.
        collision (StrictBool): the airship touched something.
        distance_to_station (NonNegativeFloat): distance from the airship to
            the station, m.
        heading_error (float): the station yaw minus the yaw, wrapped to
            [-pi, pi), rad; ``0.0`` when the task has no `station_yaw`.
        on_station (StrictBool): the airship is within `station_tolerance`
            of the station (and within `heading_tolerance` of `station_yaw`,
            when set).
        time_on_station (NonNegativeFloat): simulated time on station in this
            episode, s.
    """

    distance_to_station: NonNegativeFloat = 0.0
    heading_error: float = 0.0
    on_station: StrictBool = False
    time_on_station: NonNegativeFloat = 0.0


class AirshipStationKeepingEnv(
    AirshipBaseEnv[
        FloatArray, AirshipStationKeepingEnvConfig, AirshipStationKeepingEnvInfo
    ]
):
    """Airship Station Keeping Environment. Unverified: no trained policy yet.

    Actions are forward, yaw and climb (flight mode 0). The target is to hold
    the airship near a fixed station point in a gusty wind for the whole
    episode, without going farther than `max_station_distance`.
    """

    def __init__(
        self,
        config: None | AirshipStationKeepingEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | AirshipStationKeepingEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, AirshipStationKeepingEnvConfig),
            render_mode=render_mode,
            info_type=AirshipStationKeepingEnvInfo,
        )
        self.station: FloatArray = np.array(self.config.station_pos, dtype=np.float64)
        self.control_period: float = 1.0 / self.config.vehicle.control_hz
        self.heading_dim: int = 0 if self.config.station_yaw is None else 2
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_space.shape[0] + 3 + self.heading_dim,),
            dtype=np.float64,
        )

        # the on-station marker, loaded only when rendering
        self.station_visual: None | int = None
        file_dir = os.path.dirname(os.path.realpath(__file__))
        self.marker_path: str = os.path.join(file_dir, "../../models/target.urdf")

    def spawn_pose(self) -> tuple[Vec3, Vec3]:
        """A random spawn pose in the spawn box, with a random yaw.

        Returns:
            tuple[Vec3, Vec3]: the position and the Euler orientation.
        """
        offset = self.np_random.uniform(-1.0, 1.0, size=(3,)) * np.array(
            self.config.spawn_offset
        )
        yaw_range = self.config.spawn_yaw_range
        yaw = self.config.start_orn[2] + float(
            self.np_random.uniform(-yaw_range, yaw_range)
        )
        x, y, z = (float(v) for v in np.array(self.config.start_pos) + offset)
        roll, pitch, _ = self.config.start_orn
        return (x, y, z), (roll, pitch, yaw)

    def reset_task(self) -> None:
        """Loads the on-station marker when rendering."""
        self.station_visual = None
        if self.render_mode is None:
            return
        self.station_visual = self.aviary.client.loadURDF(
            self.marker_path,
            basePosition=self.station.tolist(),
            useFixedBase=True,
            globalScaling=self.config.station_tolerance,
        )
        self.aviary.client.changeVisualShape(
            self.station_visual, linkIndex=-1, rgbaColor=(0, 1, 0, 0.3)
        )

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values, body frame)
        - lin_pos (vector of 3 values)
        - previous_action (vector of 3 values in flight mode 0)
        - auxiliary information (vector of 6 values)
        - station delta (vector of 3 values, body frame)
        - sin and cos of the heading error (2 values, only with `station_yaw`)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        # body -> ground rotation
        rotation = np.array(self.aviary.client.getMatrixFromQuaternion(quaternion))
        delta_world = self.station - lin_pos
        station_delta = rotation.reshape(3, 3).T @ delta_world
        distance = float(np.linalg.norm(delta_world))

        station_yaw = self.config.station_yaw
        parts = [
            self.attitude_observation(
                ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
            ),
            station_delta,
        ]
        heading_error = 0.0
        if station_yaw is not None:
            heading_error = float(
                (station_yaw - ang_pos[2] + math.pi) % (2.0 * math.pi) - math.pi
            )
            parts.append(np.array([math.sin(heading_error), math.cos(heading_error)]))
        self.state = np.concatenate(parts, axis=-1)

        self.info.distance_to_station = distance
        self.info.heading_error = heading_error
        self.info.on_station = bool(
            distance <= self.config.station_tolerance
            and (
                station_yaw is None
                or abs(heading_error) <= self.config.heading_tolerance
            )
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()

        # drifted too far from the station
        if self.info.distance_to_station > self.config.max_station_distance:
            self.info.out_of_bounds = True
            self.mark_failure()

        # on station
        if self.info.on_station:
            self.reward += 1.0
            self.info.time_on_station += self.control_period

        # distance and heading shaping if we are not sparse
        if not self.config.sparse_reward:
            self.reward -= (
                self.info.distance_to_station / self.config.max_station_distance
            )
            if self.config.station_yaw is not None:
                self.reward -= abs(self.info.heading_error) / math.pi
