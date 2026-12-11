"""QuadX Pole Waypoints Environment."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import PositiveFloat, PositiveInt, StrictBool, StrictInt
from PyFlyt.core.vehicles import CameraConfig
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.utils.waypoint_handler import (
    WaypointContext,
    WaypointEnvInfo,
    WaypointHandlerConfig,
    WaypointObs,
)
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig
from PyFlyt.gymnasium_envs.utils.pole_handler import PoleHandler
from PyFlyt.gymnasium_envs.utils.waypoint_space import waypoint_observation_space


class QuadXPoleWaypointsEnvConfig(QuadXEnvConfig):
    """Config of the QuadX pole waypoints task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        waypoints (WaypointHandlerConfig): the waypoints to reach; yaw targets
            are not supported, and the default keeps the waypoints above the
            height of the pole.
        flight_mode (StrictInt): the flight mode of the vehicle; direct motor
            commands by default, because any underlying controller introduces
            too much control latency.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. The waypoints are sampled inside it.
        max_duration_seconds (PositiveFloat): maximum simulation time of the
            environment.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
        camera (CameraConfig): the render camera, set back from the vehicle
            so that the pole is in view.
    """

    sparse_reward: StrictBool = False
    waypoints: WaypointHandlerConfig = WaypointHandlerConfig(min_height=1.3)
    flight_mode: StrictInt = -1
    flight_dome_size: PositiveFloat = 10.0
    max_duration_seconds: PositiveFloat = 20.0
    agent_hz: PositiveInt = 40
    camera: CameraConfig = CameraConfig(position_offset=(-3.0, 0.0, 1.0))

    @model_validator(mode="after")
    def _check_no_yaw_targets(self) -> Self:
        """Rejects yaw targets, which this task does not observe.

        Returns:
            Self: the validated config.
        """
        if self.waypoints.use_yaw_targets:
            raise ValueError(
                "`waypoints.use_yaw_targets` is not supported by the pole "
                "waypoints task, leave it False."
            )
        return self

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> QuadXPoleWaypointsEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXPoleWaypointsEnv: the env.
        """
        return QuadXPoleWaypointsEnv(self, render_mode)


class QuadXPoleWaypointsEnv(
    QuadXBaseEnv[WaypointObs, QuadXPoleWaypointsEnvConfig, WaypointEnvInfo]
):
    """QuadX Pole Waypoints Environment.

    Actions are direct motor PWM commands because any underlying controller introduces too much control latency.
    The target is to get to a set of `[x, y, z]` waypoints in space without dropping the pole.
    """

    def __init__(
        self,
        config: None | QuadXPoleWaypointsEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadXPoleWaypointsEnvConfig): the config describing
                this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadXPoleWaypointsEnvConfig),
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

        # init the pole
        self.pole = PoleHandler()

        # Define observation space
        self.observation_space = waypoint_observation_space(
            spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.combined_space.shape[0] + self.pole.observation_dim,),
                dtype=np.float64,
            ),
            self.waypoints,
        )

    def reset_task(self) -> None:
        """Spawns the pole on top of the vehicle and samples the waypoints."""
        self.pole.reset(self.aviary, start_location=(0.0, 0.0, 1.55))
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
        ----- 12 values for the pole's positions relative to self:
        ---------- top position XYZ
        ---------- bottom position XYZ
        ---------- top velocity XYZ
        ---------- bottom velocity XYZ
        - "target_deltas" (Sequence)
        ----- list of body_frame distances to target (vector of 3 values)
        """
        # compute attitude of self
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()
        rotation = (
            np.array(self.aviary.client.getMatrixFromQuaternion(quaternion))
            .reshape(3, 3)
            .T
        )

        # combine everything
        attitude = np.concatenate(
            [
                self.attitude_observation(
                    ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
                ),
                self.pole.compute_state(
                    rotation=rotation, uav_lin_pos=lin_pos, uav_lin_vel=lin_vel
                ),
            ],
            axis=-1,
        )
        self.state = self.waypoints.observation(
            attitude=attitude, ang_pos=ang_pos, lin_pos=lin_pos, quaternion=quaternion
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()
        # bonus reward if we are not sparse
        if not self.config.sparse_reward:
            self.reward += max(15.0 * self.waypoints.progress_to_next_target, 0.0)
            self.reward += 0.5 / self.waypoints.distance_to_next_target
            self.reward += 0.5 - self.pole.leaningness
            # negative reward for high yaw rate, to prevent high yaw while training
            self.reward -= self.yaw_rate_penalty()

        # target reached
        if self.waypoints.target_reached:
            self.reward = 300.0

            # advance the targets
            self.waypoints.advance_targets()

            # update infos and dones
            self.truncation |= self.waypoints.all_targets_reached
            self.info.env_complete = self.waypoints.all_targets_reached
            self.info.num_targets_reached = self.waypoints.num_targets_reached
