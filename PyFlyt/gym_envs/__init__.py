"""Registers PyFlyt environments into Gymnasium.

Every env is built from one config and a render mode::

    env = gymnasium.make(
        "PyFlyt/QuadX-Hover-v5",
        config=QuadXHoverEnvConfig(sparse_reward=True),
        render_mode="rgb_array",
    )

which is the same as ``QuadXHoverEnvConfig(sparse_reward=True).instantiate(
render_mode="rgb_array")`` without the Gymnasium wrappers.
"""

from gymnasium.envs.registration import register

from PyFlyt.gym_envs.env_config import (
    FAILURE_PENALTY,
    AngleRepresentation,
    BaseEnvConfig,
    EnvConfig,
    RenderMode,
)
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo, EnvInfo, ResetOptions
from PyFlyt.gym_envs.fixedwing_envs.fixedwing_base_env import FixedwingEnvConfig
from PyFlyt.gym_envs.fixedwing_envs.fixedwing_waypoints_env import (
    FixedwingWaypointsEnv,
    FixedwingWaypointsEnvConfig,
)
from PyFlyt.gym_envs.quadx_envs.quadx_ball_in_cup_env import (
    BallInCupEnvInfo,
    QuadXBallInCupEnv,
    QuadXBallInCupEnvConfig,
)
from PyFlyt.gym_envs.quadx_envs.quadx_base_env import QuadXEnvConfig
from PyFlyt.gym_envs.quadx_envs.quadx_gates_env import (
    QuadXGatesEnv,
    QuadXGatesEnvConfig,
)
from PyFlyt.gym_envs.quadx_envs.quadx_hover_env import (
    QuadXHoverEnv,
    QuadXHoverEnvConfig,
)
from PyFlyt.gym_envs.quadx_envs.quadx_pole_balance_env import (
    QuadXPoleBalanceEnv,
    QuadXPoleBalanceEnvConfig,
)
from PyFlyt.gym_envs.quadx_envs.quadx_pole_waypoints_env import (
    QuadXPoleWaypointsEnv,
    QuadXPoleWaypointsEnvConfig,
)
from PyFlyt.gym_envs.quadx_envs.quadx_waypoints_env import (
    QuadXWaypointsEnv,
    QuadXWaypointsEnvConfig,
)
from PyFlyt.gym_envs.rocket_envs.rocket_base_env import (
    RocketEnvConfig,
    RocketEnvInfo,
    RocketResetOptions,
)
from PyFlyt.gym_envs.rocket_envs.rocket_landing_env import (
    RocketLandingEnv,
    RocketLandingEnvConfig,
)
from PyFlyt.gym_envs.utils.flatten_waypoint_env import FlattenWaypointEnv
from PyFlyt.gym_envs.utils.waypoint_handler import (
    WaypointEnvInfo,
    WaypointHandlerConfig,
)

__all__ = [
    "FAILURE_PENALTY",
    "AircraftEnvInfo",
    "AngleRepresentation",
    "BallInCupEnvInfo",
    "BaseEnvConfig",
    "EnvConfig",
    "EnvInfo",
    "FixedwingEnvConfig",
    "FixedwingWaypointsEnv",
    "FixedwingWaypointsEnvConfig",
    "FlattenWaypointEnv",
    "QuadXBallInCupEnv",
    "QuadXBallInCupEnvConfig",
    "QuadXEnvConfig",
    "QuadXGatesEnv",
    "QuadXGatesEnvConfig",
    "QuadXHoverEnv",
    "QuadXHoverEnvConfig",
    "QuadXPoleBalanceEnv",
    "QuadXPoleBalanceEnvConfig",
    "QuadXPoleWaypointsEnv",
    "QuadXPoleWaypointsEnvConfig",
    "QuadXWaypointsEnv",
    "QuadXWaypointsEnvConfig",
    "RenderMode",
    "ResetOptions",
    "RocketEnvConfig",
    "RocketEnvInfo",
    "RocketLandingEnv",
    "RocketLandingEnvConfig",
    "RocketResetOptions",
    "WaypointEnvInfo",
    "WaypointHandlerConfig",
]

# QuadX Envs
register(
    id="PyFlyt/QuadX-Hover-v5",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_hover_env:QuadXHoverEnv",
)
register(
    id="PyFlyt/QuadX-Waypoints-v5",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_waypoints_env:QuadXWaypointsEnv",
)
register(
    id="PyFlyt/QuadX-Gates-v4",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_gates_env:QuadXGatesEnv",
)
register(
    id="PyFlyt/QuadX-Pole-Balance-v5",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_pole_balance_env:QuadXPoleBalanceEnv",
)
register(
    id="PyFlyt/QuadX-Pole-Waypoints-v5",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_pole_waypoints_env:QuadXPoleWaypointsEnv",
)
register(
    id="PyFlyt/QuadX-Ball-In-Cup-v5",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_ball_in_cup_env:QuadXBallInCupEnv",
)

# Fixedwing Envs
register(
    id="PyFlyt/Fixedwing-Waypoints-v5",
    entry_point="PyFlyt.gym_envs.fixedwing_envs.fixedwing_waypoints_env:FixedwingWaypointsEnv",
)

# Rocket Envs
register(
    id="PyFlyt/Rocket-Landing-v5",
    entry_point="PyFlyt.gym_envs.rocket_envs.rocket_landing_env:RocketLandingEnv",
)
