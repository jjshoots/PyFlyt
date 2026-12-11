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

from PyFlyt.base.randomize import Randomizer, UniformConfig
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.vehicles.presets import MORPHOLOGY_FRAMES
from PyFlyt.core.wind.models import PowerLawWindConfig
from PyFlyt.gym_envs.airship_envs.airship_base_env import AirshipEnvConfig
from PyFlyt.gym_envs.airship_envs.airship_station_keeping_env import (
    AirshipStationKeepingEnv,
    AirshipStationKeepingEnvConfig,
    AirshipStationKeepingEnvInfo,
)
from PyFlyt.gym_envs.env_config import (
    FAILURE_PENALTY,
    AngleRepresentation,
    BaseEnvConfig,
    EnvConfig,
    RenderMode,
)
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo, EnvInfo, ResetOptions
from PyFlyt.gym_envs.fixedwing_envs.fixedwing_base_env import FixedwingEnvConfig
from PyFlyt.gym_envs.fixedwing_envs.fixedwing_thermal_soaring_env import (
    FixedwingThermalSoaringEnv,
    FixedwingThermalSoaringEnvConfig,
    ThermalSoaringEnvInfo,
)
from PyFlyt.gym_envs.fixedwing_envs.fixedwing_waypoints_env import (
    FixedwingWaypointsEnv,
    FixedwingWaypointsEnvConfig,
)
from PyFlyt.gym_envs.quadplane_envs.quadplane_base_env import QuadplaneEnvConfig
from PyFlyt.gym_envs.quadplane_envs.quadplane_transition_env import (
    QuadplaneTransitionEnv,
    QuadplaneTransitionEnvConfig,
    QuadplaneTransitionEnvInfo,
)
from PyFlyt.gym_envs.quadx_envs.multirotor_rotor_fault_env import (
    MultirotorRotorFaultEnv,
    MultirotorRotorFaultEnvConfig,
    RotorFaultEnvInfo,
)
from PyFlyt.gym_envs.quadx_envs.multirotor_waypoints_env import (
    MultirotorWaypointsEnv,
    MultirotorWaypointsEnvConfig,
    MultirotorWaypointsEnvInfo,
    MultirotorWaypointsResetOptions,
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
from PyFlyt.gym_envs.quadx_envs.quadx_obstacle_avoidance_env import (
    ObstacleAvoidanceEnvInfo,
    QuadXObstacleAvoidanceEnv,
    QuadXObstacleAvoidanceEnvConfig,
)
from PyFlyt.gym_envs.quadx_envs.quadx_platform_landing_env import (
    PlatformLandingEnvInfo,
    QuadXPlatformLandingEnv,
    QuadXPlatformLandingEnvConfig,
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
from PyFlyt.gym_envs.utils.moving_platform_handler import (
    MovingPlatformHandlerConfig,
    PlatformOscillationSpec,
)
from PyFlyt.gym_envs.utils.rotor_fault_sampler import RotorFaultSampler
from PyFlyt.gym_envs.utils.tether_handler import TetherHandlerConfig
from PyFlyt.gym_envs.utils.waypoint_handler import (
    WaypointEnvInfo,
    WaypointHandlerConfig,
)

__all__ = [
    "FAILURE_PENALTY",
    "MORPHOLOGY_FRAMES",
    "UNVERIFIED_ENV_IDS",
    "AircraftEnvInfo",
    "AirshipEnvConfig",
    "AirshipStationKeepingEnv",
    "AirshipStationKeepingEnvConfig",
    "AirshipStationKeepingEnvInfo",
    "AngleRepresentation",
    "BallInCupEnvInfo",
    "BaseEnvConfig",
    "EnvConfig",
    "EnvInfo",
    "FixedwingEnvConfig",
    "FixedwingThermalSoaringEnv",
    "FixedwingThermalSoaringEnvConfig",
    "FixedwingWaypointsEnv",
    "FixedwingWaypointsEnvConfig",
    "FlattenWaypointEnv",
    "MovingPlatformHandlerConfig",
    "MultirotorRotorFaultEnv",
    "MultirotorRotorFaultEnvConfig",
    "MultirotorWaypointsEnv",
    "MultirotorWaypointsEnvConfig",
    "MultirotorWaypointsEnvInfo",
    "MultirotorWaypointsResetOptions",
    "ObstacleAvoidanceEnvInfo",
    "PlatformLandingEnvInfo",
    "PlatformOscillationSpec",
    "QuadXBallInCupEnv",
    "QuadXBallInCupEnvConfig",
    "QuadXEnvConfig",
    "QuadXGatesEnv",
    "QuadXGatesEnvConfig",
    "QuadXHoverEnv",
    "QuadXHoverEnvConfig",
    "QuadXObstacleAvoidanceEnv",
    "QuadXObstacleAvoidanceEnvConfig",
    "QuadXPlatformLandingEnv",
    "QuadXPlatformLandingEnvConfig",
    "QuadXPoleBalanceEnv",
    "QuadXPoleBalanceEnvConfig",
    "QuadXPoleWaypointsEnv",
    "QuadXPoleWaypointsEnvConfig",
    "QuadXWaypointsEnv",
    "QuadXWaypointsEnvConfig",
    "QuadplaneEnvConfig",
    "QuadplaneTransitionEnv",
    "QuadplaneTransitionEnvConfig",
    "QuadplaneTransitionEnvInfo",
    "RenderMode",
    "ResetOptions",
    "RocketEnvConfig",
    "RocketEnvInfo",
    "RocketLandingEnv",
    "RocketLandingEnvConfig",
    "RocketResetOptions",
    "RotorFaultEnvInfo",
    "RotorFaultSampler",
    "TetherHandlerConfig",
    "ThermalSoaringEnvInfo",
    "WaypointEnvInfo",
    "WaypointHandlerConfig",
]

# The ids of the unverified envs: no trained policy confirms that an agent can
# learn the task, so the task can still change. Each id here must have a docs
# page that carries the `pyflyt-unverified` directive directly below its title
# (`tools/docs_unverified_check.py`, run by `tests/test_docs_unverified.py`).
UNVERIFIED_ENV_IDS: tuple[str, ...] = (
    "PyFlyt/QuadX-Obstacle-Avoidance-v0",
    "PyFlyt/QuadX-Platform-Landing-v0",
    "PyFlyt/Multirotor-Waypoints-v0",
    "PyFlyt/Multirotor-Rotor-Fault-v0",
    "PyFlyt/Fixedwing-Thermal-Soaring-v0",
    "PyFlyt/Quadplane-Transition-v0",
    "PyFlyt/Rocket-Landing-Wind-v0",
    "PyFlyt/Airship-Station-Keeping-v0",
)


def _rocket_landing_wind_config() -> RocketLandingEnvConfig:
    """Builds the default config of `PyFlyt/Rocket-Landing-Wind-v0`.

    It is the default `RocketLandingEnvConfig` with a new wind for each
    episode: a power-law shear (reference height 10 m, exponent 1/7) whose x
    and y velocity at 10 m are each uniform in [-3, 3] m/s. That is at most
    4.24 m/s at 10 m and at most 7.3 m/s at 450 m. The config lives here, with
    the registration, so that no task env depends on another.

    Returns:
        RocketLandingEnvConfig: the rocket landing config with the wind
            randomizer set.
    """
    return RocketLandingEnvConfig(
        wind_randomizer=Randomizer[AnyWindFieldConfig](
            base=PowerLawWindConfig(
                reference_velocity=(0.0, 0.0, 0.0),
                reference_height=10.0,
                exponent=1.0 / 7.0,
            ),
            rules={
                "reference_velocity.0": UniformConfig(low=-3.0, high=3.0),
                "reference_velocity.1": UniformConfig(low=-3.0, high=3.0),
            },
        )
    )


class _RocketLandingWindEntryPoint:
    """The Gymnasium entry point of `PyFlyt/Rocket-Landing-Wind-v0`.

    It builds the plain :class:`RocketLandingEnv`. A ``config`` of ``None``,
    or no ``config``, gives the default config of this id,
    :func:`_rocket_landing_wind_config`; any other config replaces it. The
    registration holds no config, so the spec stays plain data
    (``spec.to_json()`` works). It is an object and not a function so that it
    can carry the env's ``metadata``: ``gymnasium.make`` reads the render
    modes there and wraps the env for ``"rgb_array_list"``, as it does for the
    env class.

    Attributes:
        metadata (dict[str, object]): the render metadata of the env class.
    """

    metadata = RocketLandingEnv.metadata

    def __call__(
        self,
        config: None | RocketLandingEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> RocketLandingEnv:
        """Builds the env.

        Args:
            config (None | RocketLandingEnvConfig): the env config; ``None`` is
                the default config of this id.
            render_mode (None | RenderMode): how to render, or ``None`` to not
                render.

        Returns:
            RocketLandingEnv: the env.
        """
        if config is None:
            config = _rocket_landing_wind_config()
        return RocketLandingEnv(config=config, render_mode=render_mode)


_rocket_landing_wind_env = _RocketLandingWindEntryPoint()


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
register(
    id="PyFlyt/QuadX-Obstacle-Avoidance-v0",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_obstacle_avoidance_env:QuadXObstacleAvoidanceEnv",
)
register(
    id="PyFlyt/QuadX-Platform-Landing-v0",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_platform_landing_env:QuadXPlatformLandingEnv",
)

# Multirotor Envs
register(
    id="PyFlyt/Multirotor-Waypoints-v0",
    entry_point="PyFlyt.gym_envs.quadx_envs.multirotor_waypoints_env:MultirotorWaypointsEnv",
)
register(
    id="PyFlyt/Multirotor-Rotor-Fault-v0",
    entry_point="PyFlyt.gym_envs.quadx_envs.multirotor_rotor_fault_env:MultirotorRotorFaultEnv",
)

# Fixedwing Envs
register(
    id="PyFlyt/Fixedwing-Waypoints-v5",
    entry_point="PyFlyt.gym_envs.fixedwing_envs.fixedwing_waypoints_env:FixedwingWaypointsEnv",
)
register(
    id="PyFlyt/Fixedwing-Thermal-Soaring-v0",
    entry_point="PyFlyt.gym_envs.fixedwing_envs.fixedwing_thermal_soaring_env:FixedwingThermalSoaringEnv",
)

# Quadplane Envs
register(
    id="PyFlyt/Quadplane-Transition-v0",
    entry_point="PyFlyt.gym_envs.quadplane_envs.quadplane_transition_env:QuadplaneTransitionEnv",
)

# Rocket Envs
register(
    id="PyFlyt/Rocket-Landing-v5",
    entry_point="PyFlyt.gym_envs.rocket_envs.rocket_landing_env:RocketLandingEnv",
)
# the rocket landing env with a default config that draws a new wind each
# episode; `config=None` or no config gives that default, and any other
# `config=` given to `gymnasium.make` replaces it
register(
    id="PyFlyt/Rocket-Landing-Wind-v0",
    entry_point="PyFlyt.gym_envs:_rocket_landing_wind_env",
)

# Airship Envs
register(
    id="PyFlyt/Airship-Station-Keeping-v0",
    entry_point="PyFlyt.gym_envs.airship_envs.airship_station_keeping_env:AirshipStationKeepingEnv",
)
