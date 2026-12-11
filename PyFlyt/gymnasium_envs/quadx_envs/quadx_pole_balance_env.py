"""QuadX Pole Balance Environment."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from PyFlyt.base.types import (
    FloatArray,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    StrictInt,
)
from PyFlyt.core.vehicles import CameraConfig
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig
from PyFlyt.gymnasium_envs.utils.pole_handler import PoleHandler


class QuadXPoleBalanceEnvConfig(QuadXEnvConfig):
    """Config of the QuadX pole balance task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        flight_mode (StrictInt): the flight mode of the vehicle; direct motor
            commands by default, because any underlying controller introduces
            too much control latency.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin.
        max_duration_seconds (PositiveFloat): maximum simulation time of the
            environment.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
        camera (CameraConfig): the render camera, set back from the vehicle
            so that the pole is in view.
    """

    sparse_reward: StrictBool = False
    flight_mode: StrictInt = -1
    flight_dome_size: PositiveFloat = 3.0
    max_duration_seconds: PositiveFloat = 20.0
    agent_hz: PositiveInt = 40
    camera: CameraConfig = CameraConfig(position_offset=(-3.0, 0.0, 1.0))

    def instantiate(self, render_mode: None | RenderMode = None) -> QuadXPoleBalanceEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXPoleBalanceEnv: the env.
        """
        return QuadXPoleBalanceEnv(self, render_mode)


class QuadXPoleBalanceEnv(
    QuadXBaseEnv[FloatArray, QuadXPoleBalanceEnvConfig, AircraftEnvInfo]
):
    """Simple Hover Environment with the additional goal of keeping a pole upright.

    Actions are direct motor PWM commands because any underlying controller introduces too much control latency.
    The target is to not crash and not let the pole hit the ground for the longest time possible.
    """

    def __init__(
        self,
        config: None | QuadXPoleBalanceEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadXPoleBalanceEnvConfig): the config describing
                this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadXPoleBalanceEnvConfig),
            render_mode=render_mode,
            info_type=AircraftEnvInfo,
        )

        # init the pole
        self.pole = PoleHandler()

        # Define observation space
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_space.shape[0] + self.pole.observation_dim,),
            dtype=np.float64,
        )

    def reset_task(self) -> None:
        """Spawns the pole on top of the vehicle."""
        self.pole.reset(self.aviary, start_location=(0.0, 0.0, 1.55))

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - previous_action (vector of 4 values)
        - auxiliary information (vector of 4 values)
        - 12 values for the pole's positions relative to self:
        ------ top position XYZ
        ------ bottom position XYZ
        ------ top velocity XYZ
        ------ bottom velocity XYZ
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
        self.state = np.concatenate(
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

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()

        if not self.config.sparse_reward:
            # distance from 0, 0, 1 hover point
            linear_distance = float(
                np.linalg.norm(self.aviary.state(0)[-1] - np.array([0.0, 0.0, 1.0]))
            )

            # how far are we from 0 roll pitch
            angular_distance = float(np.linalg.norm(self.aviary.state(0)[1][:2]))
            self.reward -= linear_distance + angular_distance
            self.reward -= self.pole.leaningness
            self.reward += 1.0

            # negative reward for high yaw rate, to prevent high yaw while training
            self.reward -= self.yaw_rate_penalty()
