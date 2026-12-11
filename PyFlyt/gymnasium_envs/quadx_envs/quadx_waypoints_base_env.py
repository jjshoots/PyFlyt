"""The task base of the QuadX waypoints envs.

``QuadXWaypointsEnv`` and ``MultirotorWaypointsEnv`` fly the same waypoint
task with different configs. The shared part lives here, in a module that is
not a task env, so that neither task env depends on the other.
"""

from __future__ import annotations

from PyFlyt.env_base.env_config import RenderMode
from PyFlyt.env_base.utils.waypoint_handler import (
    WaypointContext,
    WaypointHandlerConfig,
    WaypointObs,
)
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import (
    QuadXBaseEnv,
    QuadXConfigT,
    QuadXInfoT,
)
from PyFlyt.gymnasium_envs.utils.waypoint_space import waypoint_observation_space


class QuadXWaypointsTaskEnv(QuadXBaseEnv[WaypointObs, QuadXConfigT, QuadXInfoT]):
    """The task base of the QuadX waypoints envs, for any multirotor.

    It builds the waypoints, samples them on reset and observes them.
    ``QuadXWaypointsEnv`` and ``MultirotorWaypointsEnv`` subclass it; each
    keeps its own config, info model and reward.
    """

    def __init__(
        self,
        config: QuadXConfigT,
        render_mode: None | RenderMode,
        info_type: type[QuadXInfoT],
        waypoints: WaypointHandlerConfig,
    ) -> None:
        """Builds the QuadX env and its waypoints.

        Args:
            config (QuadXConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[QuadXInfoT]): the info model this env reports.
            waypoints (WaypointHandlerConfig): the waypoints to reach.
        """
        super().__init__(config=config, render_mode=render_mode, info_type=info_type)

        # define waypoints
        self.waypoints = waypoints.instantiate(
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
        ----- auxiliary information (vector of `auxiliary_dim` values)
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
