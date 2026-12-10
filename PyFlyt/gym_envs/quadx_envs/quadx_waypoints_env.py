"""QuadX Waypoints Environment."""

from __future__ import annotations

from PyFlyt.base.types import PositiveFloat, StrictBool
from PyFlyt.gym_envs.env_config import RenderMode, checked_env_config
from PyFlyt.gym_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig
from PyFlyt.gym_envs.utils.waypoint_handler import (
    WaypointContext,
    WaypointEnvInfo,
    WaypointHandlerConfig,
    WaypointObs,
)


class QuadXWaypointsEnvConfig(QuadXEnvConfig):
    """Config of the QuadX waypoints task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        waypoints (WaypointHandlerConfig): the waypoints to reach: how many,
            how close, and whether a yaw target must be matched too.
        flight_dome_size (PositiveFloat): size of the allowable flying area.
    """

    sparse_reward: StrictBool = False
    waypoints: WaypointHandlerConfig = WaypointHandlerConfig()
    flight_dome_size: PositiveFloat = 5.0

    def instantiate(self, render_mode: None | RenderMode = None) -> QuadXWaypointsEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXWaypointsEnv: the env.
        """
        return QuadXWaypointsEnv(self, render_mode)


class QuadXWaypointsEnv(
    QuadXBaseEnv[WaypointObs, QuadXWaypointsEnvConfig, WaypointEnvInfo]
):
    """QuadX Waypoints Environment.

    Actions are vp, vq, vr, T, ie: angular rates and thrust.
    The target is a set of `[x, y, z, (optional) yaw]` waypoints in space.
    """

    def __init__(
        self,
        config: None | QuadXWaypointsEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadXWaypointsEnvConfig): the config describing
                this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadXWaypointsEnvConfig),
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
        self.observation_space = self.waypoints.observation_space(self.combined_space)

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
        ----- auxiliary information (vector of 4 values)
        - "target_deltas" (Sequence)
        ----- list of body_frame distances to target (vector of 3/4 values)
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
            self.reward += 0.1 / self.waypoints.distance_to_next_target
            # negative reward for high yaw rate, to prevent high yaw while training
            self.reward -= self.yaw_rate_penalty()

        # target reached
        if self.waypoints.target_reached:
            self.reward = 100.0

            # advance the targets
            self.waypoints.advance_targets()

            # update infos and dones
            self.truncation |= self.waypoints.all_targets_reached
            self.info.env_complete = self.waypoints.all_targets_reached
            self.info.num_targets_reached = self.waypoints.num_targets_reached
