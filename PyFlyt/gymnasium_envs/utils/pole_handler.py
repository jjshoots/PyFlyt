"""Handler for the pole."""

from __future__ import annotations

import os

import numpy as np
from gymnasium import spaces

from PyFlyt.base.types import FloatArray, VectorLike
from PyFlyt.core.simulation import Aviary


class PoleHandler:
    """Spawns a free pole and measures it relative to the vehicle."""

    def __init__(self) -> None:
        """Locates the pole model and builds the pole's observation space."""
        # the pole urdf
        file_dir = os.path.dirname(os.path.realpath(__file__))
        self.pole_obj_dir = os.path.join(file_dir, "../../models/pole.urdf")

        # modify the state to take into account the pole's state
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(12,),
            dtype=np.float64,
        )
        self.observation_dim: int = 12

    def reset(self, aviary: Aviary, start_location: VectorLike) -> None:
        """Spawns a new pole in the simulation.

        Args:
            aviary (Aviary): the simulation of the new episode.
            start_location (VectorLike): (3,) position of the pole's base.
        """
        self.aviary = aviary

        # spawn in a pole and make it have enough friction
        self.Id: int = self.aviary.client.loadURDF(
            self.pole_obj_dir,
            basePosition=start_location,
            useFixedBase=False,
        )
        self.aviary.client.changeDynamics(
            self.Id,
            linkIndex=1,
            lateralFriction=1.0e5,
            restitution=0.01,
        )

        self._leaningness: float = 0.0

    @property
    def leaningness(self) -> float:
        """The lean of the pole, minimum of 0.0 and maximum of 1.0.

        Returns:
            float: horizontal distance between the pole's ends, or 1.0 once
                the pole is upside down.
        """
        return self._leaningness

    def compute_state(
        self, rotation: FloatArray, uav_lin_pos: FloatArray, uav_lin_vel: FloatArray
    ) -> FloatArray:
        """Measures the pole relative to the vehicle.

        Args:
            rotation (FloatArray): (3, 3) world to body rotation of the vehicle.
            uav_lin_pos (FloatArray): (3,) position of the vehicle.
            uav_lin_vel (FloatArray): (3,) body-frame velocity of the vehicle.

        Returns:
            FloatArray: (12,) top position, bottom position, top velocity and
                bottom velocity of the pole, each relative to the vehicle;
                matches ``observation_space``.
        """
        # we measure the top and bottom linear position and velocity of the pole
        # compute the attitude of the pole in global coords
        top_state = self.aviary.client.getLinkState(
            self.Id, linkIndex=0, computeLinkVelocity=True
        )
        bot_state = self.aviary.client.getLinkState(
            self.Id, linkIndex=1, computeLinkVelocity=True
        )

        # convert to np_array
        pole_top_pos = np.array(top_state[0])
        pole_top_vel = np.array(top_state[-2])
        pole_bot_pos = np.array(bot_state[0])
        pole_bot_vel = np.array(bot_state[-2])

        # compute the uprightness of the pole BEFORE we do axis transforms
        if pole_top_pos[-1] > pole_bot_pos[-1]:
            self._leaningness = float(
                np.linalg.norm(pole_top_pos[:2] - pole_bot_pos[:2])
            )
        else:
            self._leaningness = 1.0

        # get everything relative to the drone's position
        return np.concatenate(
            [
                np.matmul(rotation, (pole_top_pos - uav_lin_pos)),
                np.matmul(rotation, (pole_bot_pos - uav_lin_pos)),
                np.matmul(rotation, pole_top_vel) - uav_lin_vel,
                np.matmul(rotation, pole_bot_vel) - uav_lin_vel,
            ],
            axis=-1,
        )
