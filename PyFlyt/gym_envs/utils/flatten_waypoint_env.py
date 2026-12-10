"""Wrapper class for flattening the waypoint envs to use homogeneous observation spaces."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from gymnasium.core import Env, ObservationWrapper
from pydantic import TypeAdapter

from PyFlyt.base.types import FloatArray, PositiveInt
from PyFlyt.gym_envs.utils.waypoint_handler import WaypointObs

_CONTEXT_LENGTH: TypeAdapter[int] = TypeAdapter(PositiveInt)
"""Validates `context_length` against its declared constraint."""


class FlattenWaypointEnv(ObservationWrapper[FloatArray, FloatArray, WaypointObs]):
    """Flattens a waypoint env's observation to the attitude and the next waypoints."""

    def __init__(
        self, env: Env[WaypointObs, FloatArray], context_length: PositiveInt = 2
    ) -> None:
        """Wraps a waypoint env.

        Args:
            env (Env[WaypointObs, FloatArray]): a PyFlyt Waypoints environment.
            context_length (PositiveInt): how many waypoints should be
                included in the flattened observation space.

        Raises:
            pydantic.ValidationError: if `context_length` is not a positive
                integer.
            ValueError: if `env` does not have the observation space of a
                waypoint env.
        """
        context_length = _CONTEXT_LENGTH.validate_python(context_length)
        super().__init__(env=env)
        attitude_space, delta_space = self._waypoint_spaces(env.observation_space)
        self.context_length = context_length
        self.attitude_shape: int = attitude_space.shape[0]
        self.target_shape: int = delta_space.shape[0]
        # the dtype is the `Box` default and is narrower than the float64
        # observation; it is kept as is to not change the space
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.attitude_shape + self.target_shape * self.context_length,),
            dtype=np.float32,
        )

    @staticmethod
    def _waypoint_spaces(
        space: spaces.Space[WaypointObs],
    ) -> tuple[spaces.Box, spaces.Box]:
        """Picks the attitude and the per-waypoint spaces out of a waypoint env's.

        Args:
            space (spaces.Space[WaypointObs]): the observation space of the
                wrapped env.

        Returns:
            tuple[spaces.Box, spaces.Box]: the ``attitude`` space and the
                space of one row of ``target_deltas``.

        Raises:
            ValueError: if `space` is not the observation space of a waypoint
                env.
        """
        if isinstance(space, spaces.Dict) and set(space.spaces) == {
            "attitude",
            "target_deltas",
        }:
            attitude_space = space.spaces["attitude"]
            target_space = space.spaces["target_deltas"]
            if (
                isinstance(attitude_space, spaces.Box)
                and isinstance(target_space, spaces.Sequence)
                and isinstance(target_space.feature_space, spaces.Box)
            ):
                return attitude_space, target_space.feature_space
        raise ValueError(
            "Only a waypoints environment can be used with the `FlattenWaypointEnv` wrapper."
        )

    def observation(self, observation: WaypointObs) -> FloatArray:
        """Flattens an observation from the super env.

        Args:
            observation (WaypointObs): a dictionary observation with an
                "attitude" and "target_deltas" keys.

        Returns:
            FloatArray: the attitude followed by the deltas to the next
                `context_length` waypoints, zero-padded when fewer are left.
        """
        target_deltas = observation["target_deltas"]
        num_targets = min(self.context_length, target_deltas.shape[0])

        targets = np.zeros((self.context_length, self.target_shape))
        targets[:num_targets] = target_deltas[:num_targets]

        return np.concatenate([observation["attitude"], *targets])
