"""QuadX Hover Environment."""

from __future__ import annotations

import numpy as np

from PyFlyt.base.types import FloatArray, PositiveFloat, PositiveInt, StrictBool
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig


class QuadXHoverEnvConfig(QuadXEnvConfig):
    """Config of the QuadX hover task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
    """

    sparse_reward: StrictBool = False
    flight_dome_size: PositiveFloat = 3.0
    agent_hz: PositiveInt = 40

    def instantiate(self, render_mode: None | RenderMode = None) -> QuadXHoverEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXHoverEnv: the env.
        """
        return QuadXHoverEnv(self, render_mode)


class QuadXHoverEnv(QuadXBaseEnv[FloatArray, QuadXHoverEnvConfig, AircraftEnvInfo]):
    """Simple Hover Environment.

    Actions are vp, vq, vr, T, ie: angular rates and thrust.
    The target is to not crash for the longest time possible.
    """

    def __init__(
        self,
        config: None | QuadXHoverEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadXHoverEnvConfig): the config describing this
                env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadXHoverEnvConfig),
            render_mode=render_mode,
            info_type=AircraftEnvInfo,
        )
        self.observation_space = self.combined_space

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - previous_action (vector of 4 values)
        - auxiliary information (vector of 4 values)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        self.state = self.attitude_observation(
            ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()
        if not self.config.sparse_reward:
            # distance from 0, 0, 1 hover point
            linear_distance = float(
                np.linalg.norm(self.aviary.state(0)[-1] - np.array([0.0, 0.0, 1.0]))
            )
            # negative reward for high yaw rate, to prevent high yaw while training
            self.reward -= self.yaw_rate_penalty()

            # how far are we from 0 roll pitch
            angular_distance = float(np.linalg.norm(self.aviary.state(0)[1][:2]))

            self.reward -= linear_distance + angular_distance
            self.reward += 1.0
