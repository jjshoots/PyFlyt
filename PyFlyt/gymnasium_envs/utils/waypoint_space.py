"""The Gymnasium observation space of a waypoint env."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from PyFlyt.env_base.utils.waypoint_handler import WaypointHandler


def waypoint_observation_space(
    attitude_space: spaces.Box, waypoints: WaypointHandler
) -> spaces.Dict:
    """Builds the observation space of a waypoint env.

    Args:
        attitude_space (spaces.Box): the space of the ``attitude`` vector.
        waypoints (WaypointHandler): the waypoint handler of the env; it
            gives the flight dome size and the size of one target delta.

    Returns:
        spaces.Dict: the ``attitude`` space and the ``target_deltas``
            sequence space.
    """
    return spaces.Dict(
        {
            "attitude": attitude_space,
            "target_deltas": spaces.Sequence(
                space=spaces.Box(
                    low=-2 * waypoints.ctx.flight_dome_size,
                    high=2 * waypoints.ctx.flight_dome_size,
                    shape=(waypoints.delta_dim,),
                    dtype=np.float64,
                ),
                stack=True,
            ),
        }
    )
