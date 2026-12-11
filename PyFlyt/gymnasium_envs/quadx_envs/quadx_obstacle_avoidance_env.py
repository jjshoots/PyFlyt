"""QuadX Obstacle Avoidance Environment.

The quadrotor flies to a goal through a random field of pillars. It observes
its attitude, a depth image from a horizon-locked onboard camera and the
body-frame vector to the goal.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import (
    FloatArray,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    StrictBool,
    StrictInt,
    Vec3,
)
from PyFlyt.core import ObstacleSpec
from PyFlyt.core.vehicles import CameraConfig
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig

# the near and far planes of the onboard camera's projection (`Camera.__init__`,
# `PyFlyt/core/vehicles/camera.py`); the depth buffer is non-linear between them
_CAMERA_NEAR = 0.1
_CAMERA_FAR = 255.0

_PILLAR_RGBA = (0.6, 0.6, 0.6, 1.0)

ObstacleAvoidanceObs = dict[str, FloatArray | npt.NDArray[np.float32]]
"""The observation: the ``attitude`` vector, the ``depth_cam`` image and the
``goal_delta`` vector."""


def depth_to_normalized(
    depth_buffer: npt.NDArray[np.float32], max_depth: float
) -> npt.NDArray[np.float32]:
    """Converts a PyBullet depth buffer to a depth in [0, 1].

    Args:
        depth_buffer (npt.NDArray[np.float32]): the non-linear z-buffer of the
            onboard camera, values in [0, 1].
        max_depth (float): the depth that maps to 1.0, m.

    Returns:
        npt.NDArray[np.float32]: a new array of the same shape: the distance
            along the camera axis divided by `max_depth`, clipped to [0, 1].
    """
    z = depth_buffer.astype(np.float64)
    metric = (
        _CAMERA_FAR * _CAMERA_NEAR / (_CAMERA_FAR - (_CAMERA_FAR - _CAMERA_NEAR) * z)
    )
    return np.clip(metric / max_depth, 0.0, 1.0).astype(np.float32)


class ObstacleAvoidanceEnvInfo(AircraftEnvInfo):
    """Info of the obstacle avoidance env.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the corridor, went above
            the ceiling, or left the flight dome.
        env_complete (StrictBool): the vehicle reached the goal.
        collision (StrictBool): the vehicle touched the floor or an obstacle.
        obstacle_collision (StrictBool): the vehicle touched an obstacle.
        distance_to_goal (NonNegativeFloat): distance from the vehicle to the
            goal, m, at the last control step.
    """

    obstacle_collision: StrictBool = False
    distance_to_goal: NonNegativeFloat = 0.0


class QuadXObstacleAvoidanceEnvConfig(QuadXEnvConfig):
    """Config of the QuadX obstacle avoidance task.

    The course is laid out relative to `start_pos`: the goal is
    `goal_distance` ahead along +x, at the start height, with a random
    lateral offset. Pillars stand from the floor to the ceiling on a jittered
    grid between the start and the goal.

    Attributes:
        sparse_reward (StrictBool): drop the dense progress and yaw-rate
            terms.
        flight_mode (StrictInt): the flight mode of the vehicle; the default 5
            commands body-frame velocities `u, v, vr, vz`.
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. It must contain the course.
        start_pos (Vec3): spawn position of the vehicle; the course is laid
            out relative to it.
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated, s.
        camera (CameraConfig): the depth camera; its `resolution` fixes the
            shape of the image observation.
        max_depth (PositiveFloat): the depth at which the image saturates at
            1.0, m.
        goal_distance (PositiveFloat): distance of the goal ahead of the
            start along +x, m.
        goal_lateral_range (NonNegativeFloat): the goal's y offset is sampled
            from U(-`goal_lateral_range`, +`goal_lateral_range`), m.
        goal_reach_distance (PositiveFloat): distance to the goal that
            completes the task, m.
        corridor_half_width (PositiveFloat): lateral limit from
            `start_pos[1]`, m.
        ceiling_height (PositiveFloat): height limit and pillar height, m.
        obstacle_clearance (PositiveFloat): pillar-free length along x after
            the start and before the goal, m.
        num_obstacles (NonNegativeInt): number of pillars.
        obstacle_radius (PositiveFloat): pillar radius, m.
        obstacle_cell_size (PositiveFloat): side of one grid cell, m; each
            pillar sits in its own cell.
        min_obstacle_gap (PositiveFloat): smallest distance between two
            pillar surfaces, m.
    """

    sparse_reward: StrictBool = False
    flight_mode: StrictInt = 5
    max_setpoint_velocity: PositiveFloat = 2.0
    flight_dome_size: PositiveFloat = 15.0
    start_pos: Vec3 = (0.0, 0.0, 1.5)
    max_duration_seconds: PositiveFloat = 20.0
    camera: CameraConfig = CameraConfig(use_gimbal=True, resolution=(48, 64))
    max_depth: PositiveFloat = 10.0
    goal_distance: PositiveFloat = 10.0
    goal_lateral_range: NonNegativeFloat = 1.5
    goal_reach_distance: PositiveFloat = 0.5
    corridor_half_width: PositiveFloat = 3.0
    ceiling_height: PositiveFloat = 3.0
    obstacle_clearance: PositiveFloat = 2.0
    num_obstacles: NonNegativeInt = 12
    obstacle_radius: PositiveFloat = 0.2
    obstacle_cell_size: PositiveFloat = 1.5
    min_obstacle_gap: PositiveFloat = 0.6

    @property
    def grid_shape(self) -> tuple[int, int]:
        """The number of pillar cells along x and along y.

        Returns:
            tuple[int, int]: cells along x in the pillar field, cells across
                the corridor.
        """
        field_length = self.goal_distance - 2.0 * self.obstacle_clearance
        return (
            max(0, math.floor(field_length / self.obstacle_cell_size)),
            math.floor(2.0 * self.corridor_half_width / self.obstacle_cell_size),
        )

    @property
    def max_jitter(self) -> float:
        """The largest offset of a pillar from its cell centre, along x and y.

        Returns:
            float: half of `obstacle_cell_size`, minus `obstacle_radius`,
                minus half of `min_obstacle_gap`, m.
        """
        return (
            self.obstacle_cell_size / 2.0
            - self.obstacle_radius
            - self.min_obstacle_gap / 2.0
        )

    @model_validator(mode="after")
    def _check_obstacle_grid_fits(self) -> Self:
        """Rejects a pillar field that cannot keep its gaps or its count.

        Returns:
            Self: the validated config.
        """
        if self.max_jitter < 0.0:
            raise ValueError(
                f"`obstacle_cell_size` ({self.obstacle_cell_size}) must be at "
                f"least `2 * obstacle_radius + min_obstacle_gap` "
                f"({2.0 * self.obstacle_radius + self.min_obstacle_gap})."
            )
        if self.goal_distance <= 2.0 * self.obstacle_clearance:
            raise ValueError(
                f"`goal_distance` ({self.goal_distance}) must exceed "
                f"`2 * obstacle_clearance` ({2.0 * self.obstacle_clearance})."
            )
        num_cells = self.grid_shape[0] * self.grid_shape[1]
        if self.num_obstacles > num_cells:
            raise ValueError(
                f"`num_obstacles` ({self.num_obstacles}) must not exceed the "
                f"{num_cells} cells of the pillar field; reduce it or "
                f"`obstacle_cell_size`."
            )
        return self

    @model_validator(mode="after")
    def _check_goal_inside_corridor(self) -> Self:
        """Rejects a goal region that reaches outside the corridor.

        Returns:
            Self: the validated config.
        """
        if (
            self.goal_lateral_range + self.goal_reach_distance
            > self.corridor_half_width
        ):
            raise ValueError(
                f"`goal_lateral_range + goal_reach_distance` "
                f"({self.goal_lateral_range + self.goal_reach_distance}) must "
                f"not exceed `corridor_half_width` ({self.corridor_half_width})."
            )
        return self

    @model_validator(mode="after")
    def _check_start_below_ceiling(self) -> Self:
        """Rejects a spawn height outside (0, `ceiling_height`).

        Returns:
            Self: the validated config.
        """
        if not 0.0 < self.start_pos[2] < self.ceiling_height:
            raise ValueError(
                f"The height of `start_pos` ({self.start_pos[2]}) must be "
                f"above 0 and below `ceiling_height` ({self.ceiling_height})."
            )
        return self

    @model_validator(mode="after")
    def _check_dome_contains_course(self) -> Self:
        """Rejects a flight dome that does not contain the whole course.

        Returns:
            Self: the validated config.
        """
        corner = math.hypot(
            self.start_pos[0] + self.goal_distance + self.goal_reach_distance,
            abs(self.start_pos[1]) + self.corridor_half_width,
            self.ceiling_height,
        )
        if self.flight_dome_size <= corner:
            raise ValueError(
                f"`flight_dome_size` ({self.flight_dome_size}) must exceed "
                f"{corner:.3f}, the distance from the origin to the far corner "
                f"of the course."
            )
        return self

    @model_validator(mode="after")
    def _check_max_depth_inside_camera_range(self) -> Self:
        """Rejects a `max_depth` at or beyond the camera's far plane.

        Returns:
            Self: the validated config.
        """
        if self.max_depth >= _CAMERA_FAR:
            raise ValueError(
                f"`max_depth` ({self.max_depth}) must be below the far plane "
                f"of the camera ({_CAMERA_FAR})."
            )
        return self

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> QuadXObstacleAvoidanceEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXObstacleAvoidanceEnv: the env.
        """
        return QuadXObstacleAvoidanceEnv(self, render_mode)


class QuadXObstacleAvoidanceEnv(
    QuadXBaseEnv[
        ObstacleAvoidanceObs, QuadXObstacleAvoidanceEnvConfig, ObstacleAvoidanceEnvInfo
    ]
):
    """QuadX Obstacle Avoidance Environment.

    Actions are u, v, vr, vz by default: body-frame velocities and yaw rate.

    The goal is one point ahead of the start; the pillars of each episode are
    in `aviary.config.obstacles`.

    Reward is -0.1 for each step, a dense progress term toward the goal and
    +100 at the goal. Touching a pillar or the floor, leaving the corridor,
    flying above the ceiling or leaving the dome ends the step at the failure
    penalty.
    """

    def __init__(
        self,
        config: None | QuadXObstacleAvoidanceEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadXObstacleAvoidanceEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadXObstacleAvoidanceEnvConfig),
            render_mode=render_mode,
            info_type=ObstacleAvoidanceEnvInfo,
        )

        height, width = self.config.camera.resolution
        bound = 2.0 * self.config.flight_dome_size
        self.observation_space = spaces.Dict(
            {
                "attitude": self.combined_space,
                "depth_cam": spaces.Box(
                    low=0.0, high=1.0, shape=(1, height, width), dtype=np.float32
                ),
                "goal_delta": spaces.Box(
                    low=-bound, high=bound, shape=(3,), dtype=np.float64
                ),
            }
        )

        # per-episode state, created in `reset`
        self.goal: FloatArray = np.zeros(3)
        self.distance_to_goal: float = 0.0
        self.previous_distance: float = 0.0

    def uses_camera(self) -> bool:
        """Whether the vehicle carries its onboard camera this episode.

        Returns:
            bool: always, the agent observes its depth image.
        """
        return True

    def scene_obstacles(self) -> tuple[ObstacleSpec, ...]:
        """Samples the pillars of the new episode.

        The draws, in a fixed order: the cells of the pillars (without
        replacement), then the jitter of each pillar. The goal is drawn later,
        in :meth:`reset_task`.

        Returns:
            tuple[ObstacleSpec, ...]: one cylinder per pillar, floor to
                ceiling.
        """
        cfg = self.config
        sx, sy, _ = cfg.start_pos
        if cfg.num_obstacles == 0:
            return ()

        nx, ny = cfg.grid_shape
        cell = cfg.obstacle_cell_size
        cells = self.np_random.choice(nx * ny, size=cfg.num_obstacles, replace=False)
        jitter = self.np_random.uniform(
            -cfg.max_jitter, cfg.max_jitter, size=(cfg.num_obstacles, 2)
        )

        # centre the grid in the pillar field and across the corridor
        field_length = cfg.goal_distance - 2.0 * cfg.obstacle_clearance
        x0 = sx + cfg.obstacle_clearance + (field_length - nx * cell) / 2.0
        y0 = sy - cfg.corridor_half_width
        y0 += (2.0 * cfg.corridor_half_width - ny * cell) / 2.0
        half_height = cfg.ceiling_height / 2.0
        return tuple(
            ObstacleSpec(
                shape="cylinder",
                position=(
                    x0 + (k // ny + 0.5) * cell + float(dx),
                    y0 + (k % ny + 0.5) * cell + float(dy),
                    half_height,
                ),
                half_extents=(cfg.obstacle_radius, cfg.obstacle_radius, half_height),
                rgba=_PILLAR_RGBA,
            )
            for k, (dx, dy) in zip(cells.tolist(), jitter)
        )

    def reset_task(self) -> None:
        """Samples the goal of the new episode: a lateral offset ahead of the start."""
        cfg = self.config
        sx, sy, sz = cfg.start_pos
        y_offset = float(
            self.np_random.uniform(-cfg.goal_lateral_range, cfg.goal_lateral_range)
        )
        self.goal = np.array([sx + cfg.goal_distance, sy + y_offset, sz])

    def end_reset(self) -> None:
        """Settles and observes the simulation, then seeds the progress term."""
        super().end_reset()
        self.previous_distance = self.distance_to_goal

    def compute_state(self) -> None:
        """Computes the observation and the distance to the goal.

        - "attitude" (Box)
            - ang_vel (vector of 3 values)
            - ang_pos (vector of 3/4 values)
            - lin_vel (vector of 3 values)
            - lin_pos (vector of 3 values)
            - previous_action (vector of 4 values)
            - auxiliary information (vector of 4 values)
        - "depth_cam" (Box)
            - (1, height, width) depth along the camera axis over `max_depth`
        - "goal_delta" (Box)
            - body-frame vector from the vehicle to the goal (vector of 3
              values)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        rotation = (
            np.array(self.aviary.client.getMatrixFromQuaternion(quaternion))
            .reshape(3, 3)
            .T
        )
        goal_vector = self.goal - lin_pos
        self.distance_to_goal = float(np.linalg.norm(goal_vector))
        self.info.distance_to_goal = self.distance_to_goal

        self.state = self.observation(
            attitude=self.attitude_observation(
                ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
            ),
            depth_cam=depth_to_normalized(
                self.aviary.drones[0].depthImg[..., 0], self.config.max_depth
            )[None, ...],
            goal_delta=rotation @ goal_vector,
        )

    @staticmethod
    def observation(
        attitude: FloatArray,
        depth_cam: npt.NDArray[np.float32],
        goal_delta: FloatArray,
    ) -> ObstacleAvoidanceObs:
        """Builds the observation of the obstacle avoidance env.

        Args:
            attitude (FloatArray): the ``attitude`` vector.
            depth_cam (npt.NDArray[np.float32]): (1, height, width) normalized
                depth image.
            goal_delta (FloatArray): (3,) body-frame vector to the goal.

        Returns:
            ObstacleAvoidanceObs: the observation.
        """
        return {
            "attitude": attitude,
            "depth_cam": depth_cam,
            "goal_delta": goal_delta,
        }

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current step."""
        self.compute_base_term_trunc_reward()

        lin_pos = self.aviary.state(0)[-1]
        obstacle_ids = self.aviary.obstacle_ids
        drone_id = self.aviary.drones[0].Id
        if obstacle_ids and np.any(self.aviary.contact_array[drone_id, obstacle_ids]):
            self.info.collision = True
            self.info.obstacle_collision = True
            self.mark_failure()

        outside_corridor = (
            abs(lin_pos[1] - self.config.start_pos[1]) > self.config.corridor_half_width
        )
        if outside_corridor or lin_pos[2] > self.config.ceiling_height:
            self.info.out_of_bounds = True
            self.mark_failure()

        # potential-based progress: sums to 3 * (start distance - end distance)
        if not self.config.sparse_reward:
            self.reward += 3.0 * (self.previous_distance - self.distance_to_goal)
            self.reward -= self.yaw_rate_penalty()
        self.previous_distance = self.distance_to_goal

        if self.distance_to_goal < self.config.goal_reach_distance:
            self.reward += 100.0
            self.info.env_complete = True
            self.termination = True
