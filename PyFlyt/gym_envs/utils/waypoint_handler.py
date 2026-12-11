"""Handler for Waypoints in the environments."""

from __future__ import annotations

import math
import os
from typing import NamedTuple

import numpy as np
from gymnasium import spaces

from PyFlyt.base import ClassConfig, ClassInstance
from PyFlyt.base.types import (
    FloatArray,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    Vec4,
)
from PyFlyt.core.simulation import Aviary
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo

WaypointObs = dict[str, FloatArray]
"""The observation of a waypoint env: an ``attitude`` vector and the
``target_deltas`` array, one row per waypoint left."""


class WaypointEnvInfo(AircraftEnvInfo):
    """Info of the envs whose task is to reach a list of waypoints.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): every waypoint was reached.
        collision (StrictBool): the vehicle, or something attached to it,
            collided.
        num_targets_reached (NonNegativeInt): number of waypoints reached so far.
    """

    num_targets_reached: NonNegativeInt = 0


class WaypointContext(NamedTuple):
    """What a waypoint handler takes from the env that owns it.

    Attributes:
        flight_dome_size (float): radius of the flight dome around the origin,
            m; the waypoints are sampled inside it.
        enable_render (bool): whether to spawn a visual marker per waypoint.
    """

    flight_dome_size: float
    enable_render: bool


class WaypointHandlerConfig(ClassConfig):
    """Config of the waypoints of an env.

    Attributes:
        num_targets (PositiveInt): number of waypoints in the environment.
        use_yaw_targets (StrictBool): whether to match yaw targets before a
            waypoint is considered reached.
        goal_reach_distance (PositiveFloat): distance to a waypoint for it to
            be considered reached.
        goal_reach_angle (PositiveFloat): angle in radians to a waypoint for
            it to be considered reached; only in effect if `use_yaw_targets`
            is set.
        min_height (NonNegativeFloat): lowest height a waypoint is placed at.
    """

    num_targets: PositiveInt = 4
    use_yaw_targets: StrictBool = False
    goal_reach_distance: PositiveFloat = 0.2
    goal_reach_angle: PositiveFloat = 0.1
    min_height: NonNegativeFloat = 0.1

    def instantiate(self, ctx: WaypointContext) -> WaypointHandler:
        """Instantiates the handler.

        Args:
            ctx (WaypointContext): what the owning env provides.

        Returns:
            WaypointHandler: the handler.
        """
        return WaypointHandler(self, ctx)


class WaypointHandler(ClassInstance):
    """Samples the waypoints of an episode and tracks progress through them."""

    def __init__(self, config: WaypointHandlerConfig, ctx: WaypointContext) -> None:
        """Stores the config; the waypoints are sampled in ``reset``.

        Args:
            config (WaypointHandlerConfig): the config describing the waypoints.
            ctx (WaypointContext): what the owning env provides.
        """
        self.config = config
        self.ctx = ctx

        # the target visual
        file_dir = os.path.dirname(os.path.realpath(__file__))
        self.targ_obj_dir = os.path.join(file_dir, "../../models/target.urdf")

    @property
    def delta_dim(self) -> int:
        """Size of one row of the target deltas.

        Returns:
            int: 4 with yaw targets, else 3.
        """
        return 4 if self.config.use_yaw_targets else 3

    def observation_space(self, attitude_space: spaces.Box) -> spaces.Dict:
        """Builds the observation space of a waypoint env.

        Args:
            attitude_space (spaces.Box): the space of the ``attitude`` vector.

        Returns:
            spaces.Dict: the ``attitude`` space and the ``target_deltas``
                sequence space.
        """
        return spaces.Dict(
            {
                "attitude": attitude_space,
                "target_deltas": spaces.Sequence(
                    space=spaces.Box(
                        low=-2 * self.ctx.flight_dome_size,
                        high=2 * self.ctx.flight_dome_size,
                        shape=(self.delta_dim,),
                        dtype=np.float64,
                    ),
                    stack=True,
                ),
            }
        )

    def reset(self, aviary: Aviary, np_random: np.random.Generator) -> None:
        """Samples new waypoints and, when rendering, spawns their markers.

        Args:
            aviary (Aviary): the simulation of the new episode.
            np_random (np.random.Generator): the env's random generator.
        """
        self.aviary = aviary
        num_targets = self.config.num_targets

        # reset the error
        self.new_distance: float = np.inf
        self.old_distance: float = np.inf

        # we sample from polar coordinates to generate linear targets
        self.targets: FloatArray = np.zeros(shape=(num_targets, 3))
        thetas = np_random.uniform(0.0, 2.0 * math.pi, size=(num_targets,))
        phis = np_random.uniform(0.0, 2.0 * math.pi, size=(num_targets,))
        for i, theta, phi in zip(range(num_targets), thetas, phis):
            dist = np_random.uniform(low=1.0, high=self.ctx.flight_dome_size * 0.9)
            x = dist * math.sin(phi) * math.cos(theta)
            y = dist * math.sin(phi) * math.sin(theta)
            z = abs(dist * math.cos(phi))

            # check for floor of z
            self.targets[i] = np.array(
                [x, y, z if z > self.config.min_height else self.config.min_height]
            )

        # yaw targets
        self.yaw_targets: FloatArray = np.zeros((0,))
        self.yaw_error_scalar: float = np.inf
        if self.config.use_yaw_targets:
            self.yaw_targets = np_random.uniform(
                low=-math.pi, high=math.pi, size=(num_targets,)
            )

        # if we are rendering, load in the targets
        self.target_visual: list[int] = []
        if self.ctx.enable_render:
            for target in self.targets:
                self.target_visual.append(
                    self.aviary.client.loadURDF(
                        self.targ_obj_dir,
                        basePosition=target,
                        useFixedBase=True,
                        globalScaling=self.config.goal_reach_distance / 4.0,
                    )
                )
            self._recolour_visuals()

    def _recolour_visuals(self) -> None:
        """Shades the markers of the waypoints left, the next one brightest."""
        for i, visual in enumerate(self.target_visual):
            self.aviary.client.changeVisualShape(
                visual,
                linkIndex=-1,
                rgbaColor=(0, 1 - (i / len(self.target_visual)), 0, 1),
            )

    @property
    def distance_to_next_target(self) -> float:
        """Distance to the next waypoint, as of the last observation.

        Returns:
            float: the distance.
        """
        return self.new_distance

    def distance_to_targets(
        self,
        ang_pos: FloatArray,
        lin_pos: FloatArray,
        quaternion: Vec4,
    ) -> FloatArray:
        """Computes the body-frame deltas to every waypoint left.

        Args:
            ang_pos (FloatArray): (3,) Euler angles of the vehicle.
            lin_pos (FloatArray): (3,) position of the vehicle.
            quaternion (Vec4): orientation of the vehicle as a quaternion.

        Returns:
            FloatArray: (n, 3) position deltas, or (n, 4) with the yaw error
                appended when yaw targets are used.
        """
        # rotation matrix
        rotation = np.array(
            self.aviary.client.getMatrixFromQuaternion(quaternion)
        ).reshape(3, 3)

        # drone to target
        target_deltas: FloatArray = np.matmul((self.targets - lin_pos), rotation)

        # record distance to the next target
        self.old_distance = self.new_distance
        self.new_distance = float(np.linalg.norm(target_deltas[0]))

        if self.config.use_yaw_targets:
            yaw_errors = self.yaw_targets - ang_pos[-1]

            # rollover yaw
            yaw_errors[yaw_errors > math.pi] -= 2.0 * math.pi
            yaw_errors[yaw_errors < -math.pi] += 2.0 * math.pi
            yaw_errors = yaw_errors[..., None]

            # add the yaw delta to the target deltas
            target_deltas = np.concatenate([target_deltas, yaw_errors], axis=-1)

            # compute the yaw error scalar
            self.yaw_error_scalar = float(np.abs(yaw_errors[0, 0]))

        return target_deltas

    def observation(
        self,
        attitude: FloatArray,
        ang_pos: FloatArray,
        lin_pos: FloatArray,
        quaternion: Vec4,
    ) -> WaypointObs:
        """Builds the observation of a waypoint env, and records the progress.

        Args:
            attitude (FloatArray): the ``attitude`` vector of the env.
            ang_pos (FloatArray): (3,) Euler angles of the vehicle.
            lin_pos (FloatArray): (3,) position of the vehicle.
            quaternion (Vec4): orientation of the vehicle as a quaternion.

        Returns:
            WaypointObs: the ``attitude`` vector and the ``target_deltas``.
        """
        return {
            "attitude": attitude,
            "target_deltas": self.distance_to_targets(ang_pos, lin_pos, quaternion),
        }

    @property
    def progress_to_next_target(self) -> float:
        """How much closer the next waypoint got over the last observation.

        Returns:
            float: the decrease in distance; 0.0 right after a reset or a
                reached waypoint.
        """
        if np.any(np.isinf(self.old_distance + self.new_distance)):
            return 0.0
        return self.old_distance - self.new_distance

    @property
    def target_reached(self) -> bool:
        """Whether the next waypoint is reached, as of the last observation.

        Returns:
            bool: within `goal_reach_distance` and, with yaw targets, within
                `goal_reach_angle`.
        """
        if not self.new_distance < self.config.goal_reach_distance:
            return False

        if not self.config.use_yaw_targets:
            return True

        return self.yaw_error_scalar < self.config.goal_reach_angle

    def advance_targets(self) -> None:
        """Drops the reached waypoint and moves on to the next one."""
        self.targets = self.targets[1:]
        if self.config.use_yaw_targets:
            self.yaw_targets = self.yaw_targets[1:]

        # delete the reached target and recolour the others
        if len(self.target_visual) > 0:
            self.aviary.client.removeBody(self.target_visual[0])
            self.target_visual = self.target_visual[1:]
            self._recolour_visuals()

    @property
    def num_targets_reached(self) -> int:
        """Number of waypoints reached so far.

        Returns:
            int: the count.
        """
        return self.config.num_targets - len(self.targets)

    @property
    def all_targets_reached(self) -> bool:
        """Whether no waypoint is left.

        Returns:
            bool: True once the last waypoint was reached.
        """
        return len(self.targets) == 0
