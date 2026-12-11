"""QuadX Gates Environment."""

from __future__ import annotations

import math
import os

import numpy as np
import numpy.typing as npt
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import FloatArray, PositiveFloat, PositiveInt, Vec3
from PyFlyt.core.vehicles import CameraConfig
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig

GatesObs = dict[str, FloatArray | npt.NDArray[np.uint8]]
"""The observation of the gates env: the ``attitude`` vector, the ``rgba_cam``
image of the onboard camera and the ``target_deltas`` array, one row per gate
left."""


class QuadXGatesEnvConfig(QuadXEnvConfig):
    """Config of the QuadX gates task.

    Attributes:
        num_targets (PositiveInt): number of gates to fly through.
        goal_reach_distance (PositiveFloat): distance to the centre of a gate
            for it to be considered passed.
        min_gate_height (PositiveFloat): lowest height a gate is placed at.
        max_gate_angles (Vec3): largest roll, pitch and yaw offset between two
            consecutive gates, in radians.
        min_gate_distance (PositiveFloat): smallest distance between two
            consecutive gates.
        max_gate_distance (PositiveFloat): largest distance between two
            consecutive gates.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
        camera (CameraConfig): the onboard camera that the agent observes
            through; its `resolution` fixes the shape of the image
            observation.
    """

    num_targets: PositiveInt = 5
    goal_reach_distance: PositiveFloat = 0.21
    min_gate_height: PositiveFloat = 1.0
    max_gate_angles: Vec3 = (0.0, 0.3, 1.0)
    min_gate_distance: PositiveFloat = 1.0
    max_gate_distance: PositiveFloat = 4.0
    agent_hz: PositiveInt = 40
    camera: CameraConfig = CameraConfig(angle_degrees=15.0)

    @model_validator(mode="after")
    def _check_gate_distances_ordered(self) -> Self:
        """Rejects an inverted gate distance interval.

        Returns:
            Self: the validated config.
        """
        if self.min_gate_distance > self.max_gate_distance:
            raise ValueError(
                f"`min_gate_distance` ({self.min_gate_distance}) must not exceed "
                f"`max_gate_distance` ({self.max_gate_distance})."
            )
        return self

    def instantiate(self, render_mode: None | RenderMode = None) -> QuadXGatesEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadXGatesEnv: the env.
        """
        return QuadXGatesEnv(self, render_mode)


class QuadXGatesEnv(QuadXBaseEnv[GatesObs, QuadXGatesEnvConfig, AircraftEnvInfo]):
    """QuadX Gates Environment.

    Actions are vp, vq, vr, T, ie: angular rates and thrust

    The target is a set of `[x, y, z, yaw]` targets in space

    Reward is -0.1 for each step and +100 for each gate reached. A crash, leaving
    the dome or losing the next gate ends the step at the failure penalty.
    """

    def __init__(
        self,
        config: None | QuadXGatesEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadXGatesEnvConfig): the config describing this
                env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadXGatesEnvConfig),
            render_mode=render_mode,
            info_type=AircraftEnvInfo,
        )

        self.observation_space = spaces.Dict(
            {
                "attitude": self.combined_space,
                "rgba_cam": spaces.Box(
                    low=0.0,
                    high=255.0,
                    shape=(4, *self.config.camera.resolution),
                    dtype=np.uint8,
                ),
                "target_deltas": spaces.Sequence(
                    space=spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(3,),
                        dtype=np.float64,
                    ),
                    stack=True,
                ),
            }
        )

        file_dir = os.path.dirname(os.path.realpath(__file__))
        self.gate_obj_dir = os.path.join(file_dir, "../../models/race_gate.urdf")
        self.max_gate_angles: FloatArray = np.array([self.config.max_gate_angles])

        # per-episode state, created in `reset`
        self.gates: list[int] = []
        self.targets: list[FloatArray] = []
        self.dis_error_scalar: float = np.inf

    def uses_camera(self) -> bool:
        """Whether the vehicle carries its onboard camera this episode.

        Returns:
            bool: always, the agent observes through it.
        """
        return True

    def reset_task(self) -> None:
        """Generates the gates of the new episode."""
        self.gates = []
        self.targets = []
        self.generate_gates()

    def generate_gates(self) -> None:
        """Generates the gates."""
        client = self.aviary.client
        max_gate_distance = self.config.max_gate_distance

        # sample a bunch of distances for gate distances
        distances = self.np_random.uniform(
            self.config.min_gate_distance,
            max_gate_distance,
            size=(self.config.num_targets,),
        )
        angles = self.np_random.uniform(-1.0, 1.0, size=(self.config.num_targets, 3))
        angles *= self.max_gate_angles

        # starting position and angle
        gate_pos = np.array([0.0, 0.0, 1.0])
        gate_ang = np.array([0.0, 0.0, 0.0])

        for new_distance, new_angle in zip(distances, angles):
            # check that the gate we're about to make doesn't go below the minimum height
            vertical_offset = 0.0
            if (
                gate_pos[2] + max_gate_distance * math.cos(self.max_gate_angles[0, 1])
                < self.config.min_gate_height
            ):
                vertical_offset = gate_pos[2] + max_gate_distance * math.cos(
                    self.max_gate_angles[0, 1]
                )

            # old rotation matrix and quat
            old_quat = client.getQuaternionFromEuler(gate_ang)
            old_mat = np.array(client.getMatrixFromQuaternion(old_quat)).reshape(3, 3)

            # new rotation matrix and quat
            new_quat = client.getQuaternionFromEuler(new_angle)
            new_mat = np.array(client.getMatrixFromQuaternion(new_quat)).reshape(3, 3)

            # rotate new distance by old angle and then new angle
            new_offset = np.array([0.0, new_distance, vertical_offset])
            new_offset = new_mat @ old_mat @ new_offset

            # new position
            gate_pos += new_offset
            gate_ang += new_angle

            # get new gate quaternion
            gate_quat = client.getQuaternionFromEuler(gate_ang)

            # store the new target and gates
            self.targets.append(gate_pos.copy())
            self.gates.append(
                client.loadURDF(
                    self.gate_obj_dir,
                    basePosition=gate_pos,
                    baseOrientation=gate_quat,
                    useFixedBase=True,
                )
            )

        # colour the first gate
        self.colour_first_gate()
        self.colour_other_gate()

    def colour_gate(self, gate: int, rgba: tuple[int, int, int, int]) -> None:
        """Colours every link of one gate.

        Args:
            gate (int): body ID of the gate.
            rgba (tuple[int, int, int, int]): the colour.
        """
        client = self.aviary.client
        for i in range(client.getNumJoints(gate)):
            client.changeVisualShape(gate, linkIndex=i, rgbaColor=rgba)

    def colour_dead_gate(self, gate: int) -> None:
        """Colours the gates that are done.

        Args:
            gate (int): body ID of the gate

        """
        # colour the dead gates red
        self.colour_gate(gate, (1, 0, 0, 1))

    def colour_first_gate(self) -> None:
        """Colours the immediate target gate."""
        # colour the first gate green
        self.colour_gate(self.gates[0], (0, 1, 0, 1))

    def colour_other_gate(self) -> None:
        """Colours gates that are neither targets nor dead."""
        # colour all other gates yellow
        for gate in self.gates[1:]:
            self.colour_gate(gate, (1, 1, 0, 1))

    def compute_state(self) -> None:
        """This returns the observation as well as the distances to target.

        - "attitude" (Box)
            - ang_vel (vector of 3 values)
            - ang_pos (vector of 3/4 values)
            - lin_vel (vector of 3 values)
            - lin_pos (vector of 3 values)
            - previous_action (vector of 4 values)
            - auxiliary information (vector of 4 values)
        - "rgba_cam" (Box)
            - the image of the onboard camera, channels first
        - "target_deltas" (Sequence)
            - list of body_frame distances to target (vector of 3 values)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        # rotation matrix
        rotation = (
            np.array(self.aviary.client.getMatrixFromQuaternion(quaternion))
            .reshape(3, 3)
            .T
        )

        # drone to target
        target_deltas: FloatArray = np.matmul(rotation, (self.targets - lin_pos).T).T
        self.dis_error_scalar = float(np.linalg.norm(target_deltas[0]))

        self.state = self.observation(
            attitude=self.attitude_observation(
                ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
            ),
            # grab the image
            rgba_cam=np.moveaxis(self.aviary.drones[0].rgbaImg.astype(np.uint8), -1, 0),
            # distances to targets
            target_deltas=target_deltas,
        )

    @staticmethod
    def observation(
        attitude: FloatArray,
        rgba_cam: npt.NDArray[np.uint8],
        target_deltas: FloatArray,
    ) -> GatesObs:
        """Builds the observation of the gates env.

        Args:
            attitude (FloatArray): the ``attitude`` vector.
            rgba_cam (npt.NDArray[np.uint8]): (4, height, width) image of the
                onboard camera.
            target_deltas (FloatArray): (n, 3) body-frame deltas to the gates
                left.

        Returns:
            GatesObs: the observation.
        """
        return {
            "attitude": attitude,
            "rgba_cam": rgba_cam,
            "target_deltas": target_deltas,
        }

    @property
    def target_reached(self) -> bool:
        """Checks if the immediate target has been reached."""
        return self.dis_error_scalar < self.config.goal_reach_distance

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current step."""
        self.compute_base_term_trunc_reward()

        # out of range of next gate
        if self.dis_error_scalar > 2 * self.config.max_gate_distance:
            self.info.out_of_bounds = True
            self.mark_failure()

        # target reached
        if self.target_reached:
            self.reward += 100.0
            if len(self.targets) > 1:
                # still have targets to go
                self.targets = self.targets[1:]
            else:
                self.info.env_complete = True
                self.termination = True

            # shift the gates and recolour the reached one
            self.colour_dead_gate(self.gates[0])
            self.gates = self.gates[1:]

            # colour the new target, if a gate is left
            if self.gates:
                self.colour_first_gate()
