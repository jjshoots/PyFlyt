"""QuadX Waypoints Environment."""

from __future__ import annotations

from PyFlyt.base.types import PositiveFloat, StrictBool
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.utils.waypoint_handler import (
    WaypointEnvInfo,
    WaypointHandlerConfig,
)
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXEnvConfig
from PyFlyt.gymnasium_envs.quadx_envs.quadx_waypoints_base_env import (
    QuadXWaypointsTaskEnv,
)


class QuadXWaypointsEnvConfig(QuadXEnvConfig):
    """Config of the QuadX waypoints task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        waypoints (WaypointHandlerConfig): the waypoints to reach: how many,
            how close, and whether a yaw target must be matched too.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. The waypoints are sampled inside it.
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
    QuadXWaypointsTaskEnv[QuadXWaypointsEnvConfig, WaypointEnvInfo]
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
        config = checked_env_config(config, QuadXWaypointsEnvConfig)
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=WaypointEnvInfo,
            waypoints=config.waypoints,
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
