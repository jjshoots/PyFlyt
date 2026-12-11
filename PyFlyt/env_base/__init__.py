"""What the Gymnasium and the PettingZoo envs of PyFlyt both build on.

This package imports neither Gymnasium nor PettingZoo. It holds the root env
config (:class:`BaseEnvConfig`) and the Gymnasium root (:class:`EnvConfig`),
the typed info models and reset options, the action bounds of the QuadX and
airship flight modes, and the task handlers that envs of both layers use
(waypoints, a moving platform, a tether, rotor faults). Import the envs from
:mod:`PyFlyt.gymnasium_envs` and :mod:`PyFlyt.pettingzoo_envs`.
"""

from PyFlyt.env_base.action_bounds import (
    QUADX_SETPOINT_KINDS,
    airship_action_bounds,
    quadx_action_bounds,
)
from PyFlyt.env_base.env_config import (
    FAILURE_PENALTY,
    AngleRepresentation,
    BaseEnvConfig,
    EnvConfig,
    RenderMode,
    checked_env_config,
)
from PyFlyt.env_base.env_payloads import (
    AircraftEnvInfo,
    EnvInfo,
    ResetOptions,
    parse_reset_options,
)
from PyFlyt.env_base.utils.moving_platform_handler import (
    MovingPlatformHandlerConfig,
    PlatformOscillationSpec,
)
from PyFlyt.env_base.utils.rotor_fault_sampler import RotorFaultSampler
from PyFlyt.env_base.utils.tether_handler import TetherHandlerConfig
from PyFlyt.env_base.utils.waypoint_handler import (
    WaypointEnvInfo,
    WaypointHandlerConfig,
)

__all__ = [
    "FAILURE_PENALTY",
    "QUADX_SETPOINT_KINDS",
    "AircraftEnvInfo",
    "AngleRepresentation",
    "BaseEnvConfig",
    "EnvConfig",
    "EnvInfo",
    "MovingPlatformHandlerConfig",
    "PlatformOscillationSpec",
    "RenderMode",
    "ResetOptions",
    "RotorFaultSampler",
    "TetherHandlerConfig",
    "WaypointEnvInfo",
    "WaypointHandlerConfig",
    "airship_action_bounds",
    "checked_env_config",
    "parse_reset_options",
    "quadx_action_bounds",
]
