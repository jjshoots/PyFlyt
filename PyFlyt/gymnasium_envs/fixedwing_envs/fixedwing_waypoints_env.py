"""Fixedwing Waypoints Environment."""

from __future__ import annotations

from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import PositiveFloat, StrictBool, Vec3
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.utils.waypoint_handler import (
    WaypointContext,
    WaypointEnvInfo,
    WaypointHandlerConfig,
    WaypointObs,
)
from PyFlyt.gymnasium_envs.fixedwing_envs.fixedwing_base_env import (
    FixedwingBaseEnv,
    FixedwingEnvConfig,
)
from PyFlyt.gymnasium_envs.utils.waypoint_space import waypoint_observation_space


class FixedwingWaypointsEnvConfig(FixedwingEnvConfig):
    """Config of the Fixedwing waypoints task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        waypoints (WaypointHandlerConfig): the waypoints to reach; yaw targets
            are not supported.
        start_pos (Vec3): spawn position of the vehicle.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. The waypoints are sampled inside it.
        max_duration_seconds (PositiveFloat): maximum simulation time of the
            environment.
    """

    sparse_reward: StrictBool = False
    waypoints: WaypointHandlerConfig = WaypointHandlerConfig(
        goal_reach_distance=2.0, min_height=0.5
    )
    start_pos: Vec3 = (0.0, 0.0, 10.0)
    flight_dome_size: PositiveFloat = 100.0
    max_duration_seconds: PositiveFloat = 120.0

    @model_validator(mode="after")
    def _check_no_yaw_targets(self) -> Self:
        """Rejects yaw targets, which this task does not observe.

        Returns:
            Self: the validated config.
        """
        if self.waypoints.use_yaw_targets:
            raise ValueError(
                "`waypoints.use_yaw_targets` is not supported by the fixedwing "
                "waypoints task, leave it False."
            )
        return self

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> FixedwingWaypointsEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            FixedwingWaypointsEnv: the env.
        """
        return FixedwingWaypointsEnv(self, render_mode)


class FixedwingWaypointsEnv(
    FixedwingBaseEnv[WaypointObs, FixedwingWaypointsEnvConfig, WaypointEnvInfo]
):
    """Fixedwing Waypoints Environment.

    Actions are roll, pitch, yaw, thrust commands.
    The target is a set of `[x, y, z]` targets in space
    """

    def __init__(
        self,
        config: None | FixedwingWaypointsEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | FixedwingWaypointsEnvConfig): the config describing
                this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, FixedwingWaypointsEnvConfig),
            render_mode=render_mode,
            info_type=WaypointEnvInfo,
        )

        # define waypoints
        self.waypoints = self.config.waypoints.instantiate(
            WaypointContext(
                flight_dome_size=self.config.flight_dome_size,
                enable_render=self.render_mode is not None,
            )
        )
        self.observation_space = waypoint_observation_space(
            self.combined_space, self.waypoints
        )

    def reset_task(self) -> None:
        """Samples the waypoints of the new episode."""
        self.waypoints.reset(self.aviary, self.np_random)

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation as well as the distances to target.
        - "attitude" (Box)
        ----- ang_vel (vector of 3 values)
        ----- ang_pos (vector of 3/4 values)
        ----- lin_vel (vector of 3 values)
        ----- lin_pos (vector of 3 values)
        ----- previous_action (vector of 4 values)
        ----- auxiliary information (vector of 6 values)
        - "target_deltas" (Sequence)
        ----- list of body_frame distances to target (vector of 3 values)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        self.state = self.waypoints.observation(
            attitude=self.attitude_observation(
                ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
            ),
            ang_pos=ang_pos,
            lin_pos=lin_pos,
            quaternion=quaternion,
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()

        # bonus reward if we are not sparse
        if not self.config.sparse_reward:
            self.reward += max(3.0 * self.waypoints.progress_to_next_target, 0.0)
            self.reward += 1.0 / self.waypoints.distance_to_next_target

        # target reached
        if self.waypoints.target_reached:
            self.reward = 100.0

            # advance the targets
            self.waypoints.advance_targets()

            # update infos and dones
            self.truncation |= self.waypoints.all_targets_reached
            self.info.env_complete = self.waypoints.all_targets_reached
            self.info.num_targets_reached = self.waypoints.num_targets_reached
