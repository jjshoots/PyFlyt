"""QuadX moving-platform landing environment.

The agent lands a quadrotor on a platform that moves. The platform is a
kinematic box (:mod:`PyFlyt.gym_envs.utils.moving_platform_handler`) whose
pose is a sum of sinusoids about a rest pose, with phases drawn each episode.
A landing is complete when the vehicle stays on the platform, upright, over
its top face and slow relative to it for `settle_duration_seconds`. A touchdown
faster than `max_touchdown_speed` is a hard landing, which is a failure.
"""

from __future__ import annotations

import math

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import (
    FloatArray,
    NonNegativeVec3,
    PositiveFloat,
    StrictBool,
    StrictInt,
    Vec3,
)
from PyFlyt.gym_envs.env_config import RenderMode, checked_env_config
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo
from PyFlyt.gym_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig
from PyFlyt.gym_envs.utils.moving_platform_handler import (
    MovingPlatformContext,
    MovingPlatformHandler,
    MovingPlatformHandlerConfig,
)

_TASK_DIM = 10
"""Size of the task part of the observation: platform offset (3), relative
velocity (3), platform normal (3) and platform contact (1)."""


class QuadXPlatformLandingEnvConfig(QuadXEnvConfig):
    """Config of the QuadX moving-platform landing task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        flight_mode (StrictInt): the flight mode of the UAV; the default, 6,
            commands ground-frame velocities.
        flight_dome_size (PositiveFloat): radius of the allowable flying area, m.
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated.
        start_pos (Vec3): centre of the box the vehicle spawns in.
        spawn_spread (NonNegativeVec3): half widths of the spawn box along x,
            y and z, m; zero spawns at `start_pos`.
        platform (MovingPlatformHandlerConfig): the platform and its motion.
        landing_bonus (PositiveFloat): reward added on the step the landing completes.
        max_touchdown_speed (PositiveFloat): relative speed above which a
            touchdown is a hard landing (a failure), m/s.
        max_settle_speed (PositiveFloat): relative speed below which the
            vehicle counts as settled, m/s.
        max_settle_tilt (PositiveFloat): angle between the vehicle's up axis
            and the platform normal below which it counts as settled, rad.
        settle_duration_seconds (PositiveFloat): continuous settled time that
            completes the landing, s.
    """

    sparse_reward: StrictBool = False
    flight_mode: StrictInt = 6
    flight_dome_size: PositiveFloat = 3.0
    max_duration_seconds: PositiveFloat = 15.0
    start_pos: Vec3 = (0.0, 0.0, 1.75)
    spawn_spread: NonNegativeVec3 = (1.0, 1.0, 0.25)
    platform: MovingPlatformHandlerConfig = MovingPlatformHandlerConfig()
    landing_bonus: PositiveFloat = 100.0
    max_touchdown_speed: PositiveFloat = 1.0
    max_settle_speed: PositiveFloat = 0.3
    max_settle_tilt: PositiveFloat = 0.35
    settle_duration_seconds: PositiveFloat = 0.5

    @model_validator(mode="after")
    def _check_spawn_above_platform(self) -> Self:
        """Rejects a spawn box that reaches down to the platform.

        Returns:
            Self: the validated config.
        """
        lowest_spawn = self.start_pos[2] - self.spawn_spread[2]
        if lowest_spawn <= self.platform.highest_point:
            raise ValueError(
                f"The spawn box reaches the platform: `start_pos` z minus "
                f"`spawn_spread` z is {lowest_spawn:.3f} m, and the top of "
                f"`platform` can reach {self.platform.highest_point:.3f} m. "
                f"Raise `start_pos` or lower `spawn_spread`."
            )
        return self

    @model_validator(mode="after")
    def _check_task_inside_dome(self) -> Self:
        """Rejects a spawn box or a platform motion that leaves the flight dome.

        Returns:
            Self: the validated config.
        """
        corner = np.abs(np.array(self.start_pos)) + np.array(self.spawn_spread)
        spawn_reach = float(np.linalg.norm(corner))
        platform_reach = math.hypot(
            self.platform.max_horizontal_reach, self.platform.highest_point
        )
        if max(spawn_reach, platform_reach) >= self.flight_dome_size:
            raise ValueError(
                f"`flight_dome_size` ({self.flight_dome_size}) must exceed the "
                f"farthest spawn point ({spawn_reach:.3f} m, from `start_pos` "
                f"and `spawn_spread`) and the farthest platform point "
                f"({platform_reach:.3f} m, from `platform`)."
            )
        return self

    @model_validator(mode="after")
    def _check_settle_speed_below_touchdown_speed(self) -> Self:
        """Rejects a settle speed that a hard landing would already exceed.

        Returns:
            Self: the validated config.
        """
        if self.max_settle_speed >= self.max_touchdown_speed:
            raise ValueError(
                f"`max_settle_speed` ({self.max_settle_speed}) must be less "
                f"than `max_touchdown_speed` ({self.max_touchdown_speed})."
            )
        return self

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> QuadXPlatformLandingEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXPlatformLandingEnv: the env.
        """
        return QuadXPlatformLandingEnv(self, render_mode)


class PlatformLandingEnvInfo(AircraftEnvInfo):
    """Info of the moving-platform landing envs.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): the vehicle completed its landing.
        collision (StrictBool): the vehicle touched the floor.
        platform_contact (StrictBool): the vehicle touches the platform now.
        hard_landing (StrictBool): the vehicle touched the platform faster than
            `max_touchdown_speed`.
    """

    platform_contact: StrictBool = False
    hard_landing: StrictBool = False


class QuadXPlatformLandingEnv(
    QuadXBaseEnv[FloatArray, QuadXPlatformLandingEnvConfig, PlatformLandingEnvInfo]
):
    """QuadX moving-platform landing environment.

    Actions are the setpoint of `flight_mode`; the default, 6, is vx, vy, vr,
    vz in the ground frame. The observation is the shared attitude vector,
    then the platform's landing point minus the vehicle's position, the
    platform's velocity at that point minus the vehicle's velocity (both
    ground frame), the platform normal and the contact flag.
    """

    def __init__(
        self,
        config: None | QuadXPlatformLandingEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadXPlatformLandingEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadXPlatformLandingEnvConfig),
            render_mode=render_mode,
            info_type=PlatformLandingEnvInfo,
        )

        # attitude, then rel_pos (3), rel_vel (3), normal (3), contact (1)
        combined_dim = self.combined_space.shape[0]
        low = np.full(combined_dim + _TASK_DIM, -np.inf)
        high = np.full(combined_dim + _TASK_DIM, np.inf)
        low[combined_dim + 6 : combined_dim + 9] = -1.0
        high[combined_dim + 6 : combined_dim + 9] = 1.0
        low[-1] = 0.0
        high[-1] = 1.0
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float64)

        # per-episode state, created in `reset`
        self.live_platform: None | MovingPlatformHandler = None
        self.rel_pos: FloatArray = np.zeros(3)
        self.rel_vel: FloatArray = np.zeros(3)
        self.previous_rel_vel: FloatArray = np.zeros(3)
        self.distance: float = 0.0
        self.previous_distance: float = 0.0
        self.platform_contact: bool = False
        self.previous_platform_contact: bool = False
        self.tilt: float = 0.0
        self.platform_frame_pos: FloatArray = np.zeros(3)
        self.settle_time: float = 0.0

    @property
    def platform(self) -> MovingPlatformHandler:
        """The platform of the current episode.

        Returns:
            MovingPlatformHandler: the live platform.

        Raises:
            RuntimeError: if the env has not been reset yet.
        """
        if self.live_platform is None:
            raise RuntimeError("The env has no platform yet, call `reset()` first.")
        return self.live_platform

    def spawn_pose(self) -> tuple[Vec3, Vec3]:
        """A uniform draw in the spawn box, level.

        Returns:
            tuple[Vec3, Vec3]: the position and the Euler orientation.
        """
        offset = self.np_random.uniform(-1.0, 1.0, size=3) * np.array(
            self.config.spawn_spread
        )
        x, y, z = (np.array(self.config.start_pos) + offset).tolist()
        return (x, y, z), self.config.start_orn

    def reset_task(self) -> None:
        """Spawns the platform of the new episode and clears the landing state."""
        self.live_platform = self.config.platform.instantiate(
            MovingPlatformContext(aviary=self.aviary, np_random=self.np_random)
        )
        self.rel_pos = np.zeros(3)
        self.rel_vel = np.zeros(3)
        self.previous_rel_vel = np.zeros(3)
        self.distance = 0.0
        self.previous_distance = 0.0
        self.platform_contact = False
        self.previous_platform_contact = False
        self.tilt = 0.0
        self.platform_frame_pos = np.zeros(3)
        self.settle_time = 0.0

    def compute_state(self) -> None:
        """Moves the platform to the simulation time, then computes the observation.

        This is the one hook that runs after every simulation step, so the
        platform is tracked here: every observation sees the platform at the
        current simulation time.

        The observation is one vector:
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - previous_action (vector of 4 values)
        - auxiliary information (vector of 4 values)
        - rel_pos, landing point minus vehicle, ground frame (vector of 3 values)
        - rel_vel, platform minus vehicle, ground frame (vector of 3 values)
        - platform normal, ground frame (vector of 3 values)
        - platform contact (vector of 1 value)
        """
        platform = self.platform
        platform.track()

        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        # roll the previous values
        self.previous_rel_vel = self.rel_vel
        self.previous_distance = self.distance
        self.previous_platform_contact = self.platform_contact

        # relative kinematics, ground frame
        rotation = np.array(self.aviary.client.getMatrixFromQuaternion(quaternion))
        rotation = rotation.reshape(3, 3)
        ground_vel = rotation @ lin_vel
        target = platform.landing_point
        normal = np.clip(platform.normal, -1.0, 1.0)
        self.rel_pos = target - lin_pos
        self.rel_vel = platform.point_velocity(target) - ground_vel
        self.distance = float(np.linalg.norm(self.rel_pos))
        self.tilt = float(np.arccos(np.clip(rotation[:, 2] @ normal, -1.0, 1.0)))
        self.platform_frame_pos = platform.to_platform_frame(lin_pos)
        self.platform_contact = bool(
            self.aviary.contact_array[self.aviary.drones[0].Id, platform.body_id]
        )

        self.state = np.concatenate(
            [
                self.attitude_observation(
                    ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
                ),
                self.rel_pos,
                self.rel_vel,
                normal,
                [float(self.platform_contact)],
            ],
            axis=-1,
        )

    @property
    def settled(self) -> bool:
        """Whether the vehicle rests on the platform, as of the last observation.

        Returns:
            bool: in contact, slower than `max_settle_speed` relative to the
                platform, tilted less than `max_settle_tilt` from its normal,
                over its top face and above its top plane.
        """
        x, y, z = self.platform_frame_pos.tolist()
        return (
            self.platform_contact
            and float(np.linalg.norm(self.rel_vel)) < self.config.max_settle_speed
            and self.tilt < self.config.max_settle_tilt
            and abs(x) <= self.config.platform.length / 2.0
            and abs(y) <= self.config.platform.width / 2.0
            and z > 0.0
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()
        self.info.platform_contact = self.platform_contact

        if not self.config.sparse_reward:
            # potential-based approach, relative-speed damping, yaw rate
            self.reward += 10.0 * (self.previous_distance - self.distance)
            self.reward -= 0.02 * float(np.linalg.norm(self.rel_vel))
            self.reward -= self.yaw_rate_penalty()

        # a touchdown that is too fast is a failure
        touchdown = self.platform_contact and not self.previous_platform_contact
        if touchdown and (
            float(np.linalg.norm(self.previous_rel_vel))
            > self.config.max_touchdown_speed
        ):
            self.info.hard_landing = True
            self.mark_failure()
            return

        # the landing completes after a continuous settled time
        if self.settled:
            self.settle_time += float(self.aviary.step_period)
        else:
            self.settle_time = 0.0
        if not self.failure and (
            self.settle_time >= self.config.settle_duration_seconds - 1e-9
        ):
            self.termination |= True
            self.info.env_complete = True
            self.reward += self.config.landing_bonus
