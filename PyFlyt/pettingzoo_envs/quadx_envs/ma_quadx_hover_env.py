"""Multiagent QuadX Hover Environment."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from PyFlyt.base.types import FloatArray, PositiveFloat, StrictBool
from PyFlyt.env_base.env_config import (
    AngleRepresentation,
    checked_env_config,
)
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.pettingzoo_envs.ma_base_env import MARenderMode
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_base_env import (
    MAQuadXBaseEnv,
    MAQuadXEnvConfig,
)


class MAQuadXHoverEnvConfig(MAQuadXEnvConfig):
    """Config of the multi-agent QuadX hover task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        max_duration_seconds (PositiveFloat): maximum simulation time of the
            environment.
        angle_representation (AngleRepresentation): can be "euler" or
            "quaternion".
    """

    sparse_reward: StrictBool = False
    max_duration_seconds: PositiveFloat = 30.0
    angle_representation: AngleRepresentation = "quaternion"

    def instantiate(self, render_mode: None | MARenderMode = None) -> MAQuadXHoverEnv:
        """Instantiates the env.

        Args:
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.

        Returns:
            MAQuadXHoverEnv: the env.
        """
        return MAQuadXHoverEnv(self, render_mode)


class MAQuadXHoverEnv(
    MAQuadXBaseEnv[FloatArray, MAQuadXHoverEnvConfig, AircraftEnvInfo]
):
    """Simple Multiagent Hover Environment.

    Actions are vp, vq, vr, T, ie: angular rates and thrust.
    The target is for each agent to not crash for the longest time possible.
    """

    metadata = {"render_modes": ["human"], "name": "ma_quadx_hover_v3"}

    def __init__(
        self,
        config: None | MAQuadXHoverEnvConfig = None,
        render_mode: None | MARenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | MAQuadXHoverEnvConfig): the config describing this
                env; ``None`` is the default config.
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.
        """
        super().__init__(
            config=checked_env_config(config, MAQuadXHoverEnvConfig),
            render_mode=render_mode,
            info_type=AircraftEnvInfo,
        )

        # observation space: the combined state and the agent's hover point
        self.agent_observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_spaces[0].shape[0] + 3,),
            dtype=np.float64,
        )

    def observation_space(self, agent: str) -> spaces.Box:
        """The observation space of an agent; every agent has the same.

        Args:
            agent (str): the agent name.

        Returns:
            spaces.Box: the observation space.
        """
        return self.agent_observation_space

    def compute_observation_by_id(self, agent_id: int) -> FloatArray:
        """Computes the observation of one agent.

        This returns the observation.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - auxiliary information (one value per rotor)
        - previous_action (vector of 4 values, or one per rotor in mode -1)
        - the agent's start position, its hover point (vector of 3 values)

        Args:
            agent_id (int): the agent id.

        Returns:
            FloatArray: the observation.
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude_by_id(
            agent_id
        )
        aux_state = self.aviary.aux_state(agent_id)

        return np.concatenate(
            [
                ang_vel,
                quaternion if self.observe_quaternion else ang_pos,
                lin_vel,
                lin_pos,
                aux_state,
                self.past_action_by_id(agent_id),
                self.start_pos[agent_id],
            ],
            axis=-1,
        )

    def compute_term_trunc_reward_by_id(
        self, agent_id: int
    ) -> tuple[bool, bool, float]:
        """Computes the termination, truncation and reward of one agent.

        Args:
            agent_id (int): the agent id.

        Returns:
            tuple[bool, bool, float]: termination, truncation, reward.
        """
        # initialize; a failure terminates through `mark_failure`
        reward = 0.0
        trunc = self.step_limit_reached()
        info = self.infos[agent_id]

        # collision
        if np.any(self.aviary.contact_array[self.aviary.drones[agent_id].Id]):
            info.collision = True
            self.mark_failure(agent_id)

        # exceed flight dome
        if (
            np.linalg.norm(self.aviary.state(agent_id)[-1])
            > self.config.flight_dome_size
        ):
            info.out_of_bounds = True
            self.mark_failure(agent_id)

        # reward
        if not self.config.sparse_reward:
            # distance from the agent's hover point
            linear_distance = np.linalg.norm(
                self.aviary.state(agent_id)[-1] - self.start_pos[agent_id]
            )

            # how far are we from 0 roll pitch
            angular_distance = np.linalg.norm(self.aviary.state(agent_id)[1][:2])

            reward -= float(linear_distance + angular_distance * 0.1)
            reward += 1.0

        return False, trunc, reward
