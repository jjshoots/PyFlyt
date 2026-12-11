"""Multirotor Waypoints Environment: a different multirotor in each episode.

Each episode flies one vehicle of a pool of multirotors (`vehicle_pool`):
the env draws one entry of the pool, then samples its `Randomizer`. The
action is the 4-value QuadX setpoint for every vehicle of the pool, and the
auxiliary state is padded with zeros to the largest rotor count of the pool,
so the spaces do not change from one episode to the next.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import Field

from PyFlyt.base import Randomizer
from PyFlyt.base.types import (
    FrozenSequence,
    NonNegativeInt,
    PositiveFloat,
    StrictBool,
    StrictInt,
)
from PyFlyt.core.vehicles import MultirotorConfig
from PyFlyt.core.vehicles.presets import MORPHOLOGY_FRAMES
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.env_payloads import ResetOptions, parse_reset_options
from PyFlyt.env_base.utils.waypoint_handler import (
    WaypointEnvInfo,
    WaypointHandlerConfig,
)
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXEnvConfig
from PyFlyt.gymnasium_envs.quadx_envs.quadx_waypoints_base_env import (
    QuadXWaypointsTaskEnv,
)


class MultirotorWaypointsEnvInfo(WaypointEnvInfo):
    """Info of the multirotor waypoints task.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): every waypoint was reached.
        collision (StrictBool): the vehicle collided.
        num_targets_reached (NonNegativeInt): number of waypoints reached so far.
        frame_index (NonNegativeInt): index into `vehicle_pool` of the
            vehicle of this episode.
    """

    frame_index: NonNegativeInt = 0


class MultirotorWaypointsResetOptions(ResetOptions):
    """The options the multirotor waypoints env's ``reset`` accepts.

    Attributes:
        frame_index (None | StrictInt): fly this entry of `vehicle_pool` in
            place of a random draw; ``None`` draws one. It must be an index of
            `vehicle_pool`.
    """

    frame_index: None | StrictInt = None


class MultirotorWaypointsEnvConfig(QuadXEnvConfig):
    """Config of the multirotor waypoints task.

    Attributes:
        vehicle_pool (FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]]):
            the pool of vehicles; defaults to `MORPHOLOGY_FRAMES`, five
            multirotors with 4 to 8 rotors. Each reset draws one entry
            uniformly, then samples it. Repeat an entry to weight it. Every
            entry must share one `control_hz`, fly `flight_mode` with the
            same action bounds, and keep its default pose.
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        waypoints (WaypointHandlerConfig): the waypoints to reach: how many,
            how close, and whether a yaw target must be matched too.
        flight_mode (StrictInt): the flight mode of every vehicle; it fixes
            the meaning and the bounds of the action. Mode -1 has one value
            per rotor, so it needs one rotor count over the pool.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. It bounds the position actions, and the waypoints are
            sampled inside it.
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s.
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated.
        angle_representation (AngleRepresentation): whether the observation
            carries the orientation as Euler angles (3 values) or as a
            quaternion (4 values).
        agent_hz (PositiveInt): rate of the agent to environment interaction;
            must roundly divide the `control_hz` of the vehicles.
        world_scale (PositiveFloat): size factor of the ground plane only:
            at 1.0 a flat floor 200 m x 200 m centred on the origin, top face
            at z = 0. It scales nothing else (vehicles, distances, gravity).
        camera (CameraConfig): the onboard camera, mounted when the env
            renders. Its `fps` must be left unset.
        wind (None | AnyWindFieldConfig): the wind field of every episode;
            ``None`` is still air.
        wind_randomizer (None | Randomizer[AnyWindFieldConfig]): when set, a
            new wind is sampled from it on every reset. Set at most one of
            `wind` and `wind_randomizer`.
        start_pos (Vec3): spawn position of the vehicle.
        start_orn (Vec3): spawn orientation of the vehicle, in Euler angles
            (radians).
        render_resolution (tuple[PositiveInt, PositiveInt]): [height, width]
            of the frames returned by ``render()``.
    """

    vehicle_pool: FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]] = (
        Field(default=MORPHOLOGY_FRAMES, min_length=1, validate_default=True)
    )
    sparse_reward: StrictBool = False
    waypoints: WaypointHandlerConfig = WaypointHandlerConfig()
    flight_dome_size: PositiveFloat = 5.0
    max_duration_seconds: PositiveFloat = 20.0

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> MultirotorWaypointsEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            MultirotorWaypointsEnv: the env.
        """
        return MultirotorWaypointsEnv(self, render_mode)


class MultirotorWaypointsEnv(
    QuadXWaypointsTaskEnv[MultirotorWaypointsEnvConfig, MultirotorWaypointsEnvInfo]
):
    """Multirotor Waypoints Environment.

    Each episode flies one vehicle of `vehicle_pool`, drawn uniformly unless
    the reset option `frame_index` names one. The action is the QuadX setpoint of
    `flight_mode` (by default vp, vq, vr, T). The target is a set of
    `[x, y, z, (optional) yaw]` waypoints in space; reaching the last one
    ends the episode by termination.
    """

    default_reset_options = MultirotorWaypointsResetOptions()
    """The options of a ``reset`` that is given none (``options=None``)."""

    def __init__(
        self,
        config: None | MultirotorWaypointsEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | MultirotorWaypointsEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        config = checked_env_config(config, MultirotorWaypointsEnvConfig)
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=MultirotorWaypointsEnvInfo,
            waypoints=config.waypoints,
        )
        self.reset_options: MultirotorWaypointsResetOptions = self.default_reset_options

    def parse_reset_options(self, options: None | Mapping[str, object]) -> None:
        """Parses the options given to ``reset``.

        Args:
            options (None | Mapping[str, object]): `frame_index`, see
                :class:`MultirotorWaypointsResetOptions`; ``None`` selects the
                env's `default_reset_options`.

        Raises:
            ValueError: if `frame_index` is not an index of `vehicle_pool`.
        """
        parsed = parse_reset_options(MultirotorWaypointsResetOptions, options)
        self.reset_options = (
            parsed if parsed is not None else self.default_reset_options
        )
        index = self.reset_options.frame_index
        num_frames = len(self.config.vehicle_pool)
        if index is not None and not 0 <= index < num_frames:
            raise ValueError(
                f"`frame_index` ({index}) must be in [0, {num_frames}), the "
                f"indices of `vehicle_pool`."
            )

    def draw_pool_index(self) -> int:
        """The entry of `vehicle_pool` of this episode: the forced one, or a draw.

        Returns:
            int: the reset option `frame_index` when set, else the base draw.
        """
        forced = self.reset_options.frame_index
        return super().draw_pool_index() if forced is None else forced

    def reset_task(self) -> None:
        """Resets the waypoints and reports the vehicle of the episode."""
        super().reset_task()
        self.info.frame_index = self.pool_index

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()

        # bonus reward if we are not sparse
        if not self.config.sparse_reward:
            self.reward += max(3.0 * self.waypoints.progress_to_next_target, 0.0)
            self.reward += 0.1 / self.waypoints.distance_to_next_target
            # negative reward for high yaw rate, to prevent high yaw while training
            self.reward -= self.yaw_rate_penalty()

        # target reached
        if self.waypoints.target_reached:
            self.reward = 100.0

            # advance the targets
            self.waypoints.advance_targets()

            # the last waypoint ends the episode as a success
            self.termination |= self.waypoints.all_targets_reached
            self.info.env_complete = self.waypoints.all_targets_reached
            self.info.num_targets_reached = self.waypoints.num_targets_reached
