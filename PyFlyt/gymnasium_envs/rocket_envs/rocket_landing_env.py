"""Rocket Landing Environment."""

from __future__ import annotations

import os

import numpy as np
from gymnasium.spaces import Box
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import (
    FloatArray,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    Vec3,
)
from PyFlyt.core.vehicles import DroneConfig
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.gymnasium_envs.rocket_envs.rocket_base_env import (
    RocketBaseEnv,
    RocketEnvConfig,
    RocketEnvInfo,
    RocketResetOptions,
)


class RocketLandingEnvConfig(RocketEnvConfig):
    """Config of the Rocket landing task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        starting_fuel_ratio (NonNegativeFloat): fraction of full fuel the
            rocket starts every episode with; it overrides the vehicle's own
            `starting_fuel_ratio`.
        start_pos (Vec3): spawn position of the vehicle when the drop is not
            randomized; must not be above `ceiling`.
        ceiling (PositiveFloat): the absolute ceiling of the flying area.
        max_displacement (PositiveFloat): the maximum horizontal distance the
            rocket can go.
        max_duration_seconds (PositiveFloat): maximum simulation time of the
            environment.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
    """

    sparse_reward: StrictBool = False
    starting_fuel_ratio: NonNegativeFloat = 0.05
    start_pos: Vec3 = (0.0, 0.0, 450.0)
    ceiling: PositiveFloat = 500.0
    max_displacement: PositiveFloat = 200.0
    max_duration_seconds: PositiveFloat = 30.0
    agent_hz: PositiveInt = 40

    @model_validator(mode="after")
    def _check_start_below_ceiling(self) -> Self:
        """Rejects a spawn position that is out of bounds from the first step.

        Returns:
            Self: the validated config.
        """
        if self.start_pos[2] > self.ceiling:
            raise ValueError(
                f"`start_pos` height ({self.start_pos[2]}) must not be above "
                f"`ceiling` ({self.ceiling}); set both together."
            )
        return self

    def instantiate(self, render_mode: None | RenderMode = None) -> RocketLandingEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            RocketLandingEnv: the env.
        """
        return RocketLandingEnv(self, render_mode)


class RocketLandingEnv(
    RocketBaseEnv[FloatArray, RocketLandingEnvConfig, RocketEnvInfo]
):
    """Rocket Landing Environment.

    Actions are finlet_x, finlet_y, finlet_roll, booster ignition, throttle, booster gimbal x, booster gimbal y
    The goal is to land the rocket on the landing pad.

    A ``reset`` that is given no options randomizes and accelerates the drop;
    pass ``options={}`` to drop from the configured pose, at rest.
    """

    default_reset_options = RocketResetOptions(
        randomize_drop=True, accelerate_drop=True
    )

    def __init__(
        self,
        config: None | RocketLandingEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | RocketLandingEnvConfig): the config describing this
                env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, RocketLandingEnvConfig),
            render_mode=render_mode,
            info_type=RocketEnvInfo,
        )

        # the space is the standard space + pad touch indicator
        self.observation_space = Box(
            low=np.array([*self.combined_space.low, 0.0]),
            high=np.array([*self.combined_space.high, 1.0]),
            dtype=np.float64,
        )

        # the landing pad
        file_dir = os.path.dirname(os.path.realpath(__file__))
        self.targ_obj_dir = os.path.join(file_dir, "../../models/landing_pad.urdf")

        # per-episode state, created in `reset`
        self.landing_pad_id: int = -1
        self.landing_pad_contact: float = 0.0
        self.ang_vel: FloatArray = np.zeros((3,))
        self.ang_pos: FloatArray = np.zeros((3,))
        self.lin_vel: FloatArray = np.zeros((3,))
        self.lin_pos: FloatArray = np.zeros((3,))
        self.ground_lin_vel: FloatArray = np.zeros((3,))
        self.previous_ang_vel: FloatArray = np.zeros((3,))
        self.previous_lin_vel: FloatArray = np.zeros((3,))
        self.previous_lin_pos: FloatArray = np.zeros((3,))
        self.previous_ground_lin_vel: FloatArray = np.zeros((3,))

    def sample_drone_config(self) -> DroneConfig:
        """The vehicle of this episode, with the task's starting fuel.

        Returns:
            DroneConfig: the vehicle config, before it is posed.
        """
        return (
            super()
            .sample_drone_config()
            .replace({"starting_fuel_ratio": self.config.starting_fuel_ratio})
        )

    def reset_task(self) -> None:
        """Resets the tracked values and spawns the landing pad."""
        # reset the tracked parameters
        self.landing_pad_contact = 0.0
        self.ang_vel = np.zeros((3,))
        self.lin_vel = np.zeros((3,))
        self.lin_pos = np.zeros((3,))
        self.ground_lin_vel = np.zeros((3,))

        self.previous_ang_vel = np.zeros((3,))
        self.previous_lin_vel = np.zeros((3,))
        self.previous_lin_pos = np.zeros((3,))
        self.previous_ground_lin_vel = np.zeros((3,))

        # the target landing location
        self.landing_pad_id = self.aviary.client.loadURDF(
            self.targ_obj_dir,
            basePosition=np.array([0.0, 0.0, 0.1]),
            useFixedBase=True,
        )

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - previous_action (vector of 7 values)
        - auxiliary information (vector of 9 values)
        - landing pad contact (1 value)
        """
        # update the previous values to current values
        self.previous_ang_vel = self.ang_vel.copy()
        self.previous_lin_vel = self.lin_vel.copy()
        self.previous_lin_pos = self.lin_pos.copy()
        self.previous_ground_lin_vel = self.ground_lin_vel.copy()

        # update current values
        (
            self.ang_vel,
            self.ang_pos,
            self.lin_vel,
            self.lin_pos,
            quaternion,
        ) = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        # compute rotation matrices for converting things
        rotation = np.array(
            self.aviary.client.getMatrixFromQuaternion(quaternion)
        ).reshape(3, 3)

        # compute ground velocity for reward computation later
        self.ground_lin_vel = np.matmul(self.lin_vel, rotation.T)

        # combine everything
        self.state = np.concatenate(
            [
                self.attitude_observation(
                    self.ang_vel,
                    self.ang_pos,
                    self.lin_vel,
                    self.lin_pos,
                    quaternion,
                    aux_state,
                ),
                np.array([self.landing_pad_contact]),
            ],
            axis=-1,
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        drone_id = self.aviary.drones[0].Id
        self.compute_base_term_trunc_reward(
            collision_ignore_mask=[drone_id, self.landing_pad_id]
        )

        # compute reward
        if not self.config.sparse_reward:
            # progress to the pad
            lateral_progress = float(
                np.linalg.norm(self.previous_lin_pos[:2])
                - np.linalg.norm(self.lin_pos[:2])
            )
            vertical_progress = float(self.previous_lin_pos[-1] - self.lin_pos[-1])

            # absolute distances to the pad
            lateral_distance = float(np.linalg.norm(self.lin_pos[:2]) + 0.1)

            # deceleration as long as we're still falling
            # (x+1)/(e^x)
            deceleration_progress = (
                (self.ground_lin_vel[-1] - self.previous_ground_lin_vel[-1] + 1.0)
                # scale reward to height, lower height more deceleration is better
                / np.exp(self.lin_pos[-1])
                # bonus if still descending, penalty if started to ascend
                * (1.0 if (self.ground_lin_vel[-1] < 0.0) else -1.0)
            )

            # composite reward together
            self.reward += float(
                -0.3  # negative offset to discourage staying in the air
                + (0.3 / lateral_distance)  # reward for staying over landing pad
                + (10.0 * lateral_progress)  # reward for making progress to landing pad
                + (0.2 * vertical_progress)  # reward for descending
                + (4.0 * deceleration_progress)  # reward for decelerating
                - (1.0 * abs(self.ang_vel[-1]))  # minimize spinning
                - (1.0 * np.linalg.norm(self.ang_pos[:2]))  # minimize aggressive angles
            )

        # check if we touched the landing pad
        if self.aviary.contact_array[drone_id, self.landing_pad_id]:
            self.landing_pad_contact = 1.0

            # the reward minus collision speed
            self.reward += 5.0 - (0.3 * abs(self.ground_lin_vel[-1]))
        else:
            self.landing_pad_contact = 0.0
            return

        # if collision has more than 0.35 rad/s angular velocity, we dead
        # truthfully, if collision has more than 0.55 m/s linear acceleration, we dead
        # number taken from here:
        # https://cosmosmagazine.com/space/launch-land-repeat-reusable-rockets-explained/
        # but doing so is kinda impossible for RL, so I've lessened the requirement to 1.0
        if (
            np.linalg.norm(self.previous_ang_vel) > 0.35
            or np.linalg.norm(self.previous_lin_vel) > 1.0
        ):
            self.info.fatal_collision = True
            self.mark_failure()
            return

        # if our both velocities are less than 0.02 m/s and we upright, we LANDED!
        if (
            np.linalg.norm(self.previous_ang_vel) < 0.02
            and np.linalg.norm(self.previous_lin_vel) < 0.02
            and np.linalg.norm(self.ang_pos[:2]) < 0.1
        ):
            self.truncation |= True
            self.info.env_complete = True
            self.reward += 3.0
            return
