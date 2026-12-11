"""QuadX Ball-in-Cup Environment."""

from __future__ import annotations

import os

import numpy as np
from gymnasium import spaces

from PyFlyt.base.types import FloatArray, PositiveFloat, StrictBool, Vec3
from PyFlyt.core.vehicles import CameraConfig
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig


class BallInCupEnvInfo(AircraftEnvInfo):
    """Info of the ball-in-cup task.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): the ball was caught and brought back to
            the goal.
        collision (StrictBool): the vehicle, or something attached to it,
            hit the floor.
        self_collision (StrictBool): the ball hit the vehicle from below.
    """

    self_collision: StrictBool = False


class QuadXBallInCupEnvConfig(QuadXEnvConfig):
    """Config of the QuadX ball-in-cup task.

    Attributes:
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        goal_reach_distance (PositiveFloat): minimum distance from the ending
            position that the vehicle must reach for success.
        goal_reach_velocity (PositiveFloat): maximum velocity that the vehicle
            must maintain at the ending position for success.
        start_pos (Vec3): spawn position of the vehicle.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin.
        camera (CameraConfig): the onboard camera, looking down at the ball
            with a wide lens.
    """

    sparse_reward: StrictBool = False
    goal_reach_distance: PositiveFloat = 1.0
    goal_reach_velocity: PositiveFloat = 1.0
    start_pos: Vec3 = (0.0, 0.0, 4.0)
    flight_dome_size: PositiveFloat = 30.0
    camera: CameraConfig = CameraConfig(angle_degrees=-90.0, FOV_degrees=140.0)

    def instantiate(self, render_mode: None | RenderMode = None) -> QuadXBallInCupEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXBallInCupEnv: the env.
        """
        return QuadXBallInCupEnv(self, render_mode)


class QuadXBallInCupEnv(
    QuadXBaseEnv[FloatArray, QuadXBallInCupEnvConfig, BallInCupEnvInfo]
):
    """QuadX Ball-in-Cup Environment.

    Actions are vp, vq, vr, T, ie: angular rates and thrust.
    The goal is to swing up a suspended ball onto the drone, and then bring it to the starting position.
    """

    def __init__(
        self,
        config: None | QuadXBallInCupEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadXBallInCupEnvConfig): the config describing
                this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadXBallInCupEnvConfig),
            render_mode=render_mode,
            info_type=BallInCupEnvInfo,
        )

        # Define observation space
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_space.shape[0] + 6,),
            dtype=np.float64,
        )

        file_dir = os.path.dirname(os.path.realpath(__file__))
        self.pendulum_filepath = os.path.join(
            file_dir, "./../../models/ball_and_string.urdf"
        )
        self.cup_filepath = os.path.join(file_dir, "./../../models/cup.urdf")

        # per-episode state, created in `reset`
        self.cup_id: int = -1
        self.pendulum_id: int = -1
        self.ball_lin_pos: Vec3 = (0.0, 0.0, 0.0)
        self.ball_lin_vel: Vec3 = (0.0, 0.0, 0.0)
        self.drone_state_error: FloatArray = np.zeros((4,))
        self.drone_state_prev_error: FloatArray = np.zeros((4,))

    def add_ball_and_string_and_cup(self) -> None:
        """Spawns in the ball and string and cup."""
        client = self.aviary.client
        drone_id = self.aviary.drones[0].Id

        # spawn in the cup
        self.cup_id = client.loadURDF(
            self.cup_filepath,
            basePosition=self.aviary.state(0)[-1] + np.array([0.0, 0.0, 0.035]),
            baseOrientation=np.array([0.0, 0.0, 0.0, 1.0]),
            useFixedBase=False,
            globalScaling=1.0,
        )
        # spawn in the pendulum
        self.pendulum_id = client.loadURDF(
            self.pendulum_filepath,
            # permanently attach the ball to the drone
            basePosition=self.aviary.state(0)[-1] - np.array([0, 0, 0.5]),
            # randomly angle the ball
            baseOrientation=np.array(
                [
                    (self.np_random.random() * 2.0) - 1.0,
                    (self.np_random.random() * 2.0) - 1.0,
                    (self.np_random.random() * 2.0) - 1.0,
                    1.0,
                ]
            ),
            useFixedBase=False,
            globalScaling=1.0,
        )

        # register all new bodies with Aviary
        self.aviary.register_all_new_bodies()

        # create a constraint between the base of the cup object and the drone
        _zeros = np.zeros((3,), dtype=np.float32)
        client.createConstraint(
            parentBodyUniqueId=drone_id,
            parentLinkIndex=-1,
            childBodyUniqueId=self.cup_id,
            childLinkIndex=-1,
            jointType=client.JOINT_FIXED,
            jointAxis=_zeros,
            parentFramePosition=_zeros,
            childFramePosition=np.array([0.0, 0.0, -0.035]),
        )
        # create a constraint between the base of the pendulum object and the drone
        client.createConstraint(
            parentBodyUniqueId=drone_id,
            parentLinkIndex=-1,
            childBodyUniqueId=self.pendulum_id,
            childLinkIndex=0,
            jointType=client.JOINT_POINT2POINT,
            jointAxis=_zeros,
            parentFramePosition=_zeros,
            childFramePosition=_zeros,
        )

        # disable motor on the prismatic joint
        client.setJointMotorControl2(
            self.pendulum_id,
            0,
            client.VELOCITY_CONTROL,
            force=0,
        )

    def reset_task(self) -> None:
        """Spawns the ball, the string and the cup, and resets their history."""
        # add the ball
        self.add_ball_and_string_and_cup()

        # stateful params with history for the ball
        self.drone_state_error = np.zeros((4,))
        self.drone_state_prev_error = np.zeros((4,))

    def end_reset(self) -> None:
        """Settles the simulation, then observes it once more.

        The second observation rolls the error history over, so that the
        first step's progress reward compares two real measurements.
        """
        super().end_reset()
        self.compute_state()

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the current vehicle attitude as well as the state of the ball.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - previous_action (vector of 4 values)
        - auxiliary information (vector of 4 values)
        - ball position relative to the vehicle (vector of 3 values)
        - ball velocity in the vehicle's frame (vector of 3 values)
        """
        client = self.aviary.client
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        rotation = np.array(client.getMatrixFromQuaternion(quaternion)).reshape(3, 3).T
        aux_state = self.compute_auxiliary()

        # compute ball state
        self.ball_lin_pos, _ = client.getBasePositionAndOrientation(self.pendulum_id)
        self.ball_lin_vel, _ = client.getBaseVelocity(self.pendulum_id)

        # compute ball state relative to self
        ball_rel_lin_pos = np.matmul(rotation, self.ball_lin_pos - lin_pos)
        ball_rel_lin_vel = np.matmul(rotation, self.ball_lin_vel)

        # drone_state: [4, 3]
        # drone_state_error: [4,], the norm of each row of the error
        self.drone_state_prev_error = self.drone_state_error.copy()
        drone_state = self.aviary.state(0).copy()
        drone_state[-1] -= np.array([0.0, 0.0, 1.0])
        self.drone_state_error = np.linalg.norm(drone_state, axis=-1)

        # concat the attitude and ball state
        self.state = np.concatenate(
            [
                self.attitude_observation(
                    ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
                ),
                ball_rel_lin_pos,
                ball_rel_lin_vel,
            ],
            axis=0,
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()
        # compute some parameters of the ball
        # lin_pos: [3,], height: [1,], abs_dist: [1,]
        ball_rel_lin_pos = self.ball_lin_pos - self.aviary.state(0)[-1]
        ball_rel_height = ball_rel_lin_pos[2]
        ball_rel_abs_dist = np.linalg.norm(ball_rel_lin_pos)

        # bonus reward if we are not sparse
        if not self.config.sparse_reward:
            # negative reward for high yaw rate, to prevent high yaw while training
            self.reward -= self.yaw_rate_penalty()

            # reward for staying alive
            self.reward += 0.4

            # penalty for aggressive maneuvres, and try to stay close to origin
            self.reward -= 0.01 * float(np.sum(self.drone_state_error**2))

            if ball_rel_height > 0.0:
                # reward for bringing the ball close to self
                self.reward -= 4.0 * float(np.log(0.45 * ball_rel_abs_dist + 1e-2))
            else:
                # penalty when ball below drone
                self.reward += ball_rel_height

        # when the ball hit the drone, either success or failure
        if self.aviary.contact_array[self.pendulum_id, self.aviary.drones[0].Id]:
            # hitting self is bad
            if ball_rel_height < 0.0:
                self.info.self_collision = True
                self.mark_failure()
                return

            # if the ball is above us, we need to check the success criteria
            if (
                self.drone_state_error[-1] < self.config.goal_reach_distance
                and self.drone_state_error[-2] < self.config.goal_reach_velocity
            ):
                # hack: use truncation here, otherwise we need a HUGE reward to end
                self.reward += 1000.0
                self.truncation = True
                self.info.env_complete = True
                return

            # if it's up, but we're not at the winning criteria yet,
            # reward for approaching goal position
            if not self.config.sparse_reward:
                self.reward += 50.0 * (
                    self.drone_state_prev_error[-1] ** 2
                    - self.drone_state_error[-1] ** 2
                )
                self.reward += 10.0 / (self.drone_state_error[-1] ** 2 + 0.1)
