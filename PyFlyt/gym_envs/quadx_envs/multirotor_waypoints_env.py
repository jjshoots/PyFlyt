"""Multirotor Waypoints Environment: a different multirotor in each episode.

Each episode flies one vehicle of a pool of multirotors (`frames`): the env
draws one entry of the pool, then samples its `Randomizer`. The action is the
4-value QuadX setpoint for every vehicle of the pool, and the auxiliary state
is padded with zeros to the largest rotor count of the pool, so the spaces do
not change from one episode to the next.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer, ScaledConfig
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    NonNegativeInt,
    PositiveFloat,
    StrictBool,
    StrictInt,
)
from PyFlyt.core.vehicles import MultirotorConfig
from PyFlyt.core.vehicles.presets import COAX_X8, HEX_X, OCT_X, QUADX_CF2X, Y6
from PyFlyt.gym_envs.env_config import RenderMode, checked_env_config
from PyFlyt.gym_envs.env_payloads import ResetOptions, parse_reset_options
from PyFlyt.gym_envs.quadx_envs.quadx_base_env import (
    QUADX_SETPOINT_KINDS,
    QuadXBaseEnv,
    QuadXEnvConfig,
)
from PyFlyt.gym_envs.utils.waypoint_handler import (
    WaypointContext,
    WaypointEnvInfo,
    WaypointHandlerConfig,
    WaypointObs,
)


def morphology_frames() -> tuple[Randomizer[MultirotorConfig], ...]:
    """Builds the default pool of vehicles: five multirotor presets, one rule set.

    Each preset is randomized by the same rules: the thrust coefficient of
    each rotor (x0.9 to x1.1), the motor time constant of each rotor (x0.8 to
    x1.2) and the rotational drag (x0.5 to x1.5).

    Returns:
        tuple[Randomizer[MultirotorConfig], ...]: in this order, which fixes
            `frame_index`: `QUADX_CF2X`, `HEX_X`, `OCT_X`, `COAX_X8`, `Y6`.
    """
    return tuple(
        Randomizer[MultirotorConfig](
            base=frame,
            rules={
                "rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1),
                "rotors.rotors.*.tau": ScaledConfig(low=0.8, high=1.2),
                "rotational_drag_coef": ScaledConfig(low=0.5, high=1.5),
            },
        )
        for frame in (QUADX_CF2X, HEX_X, OCT_X, COAX_X8, Y6)
    )


MORPHOLOGY_FRAMES: tuple[Randomizer[MultirotorConfig], ...] = morphology_frames()
"""The default `frames` of :class:`MultirotorWaypointsEnvConfig`."""


class MultirotorWaypointsEnvInfo(WaypointEnvInfo):
    """Info of the multirotor waypoints task.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): every waypoint was reached.
        collision (StrictBool): the vehicle collided.
        num_targets_reached (NonNegativeInt): number of waypoints reached so far.
        frame_index (NonNegativeInt): index into `frames` of the vehicle of
            this episode.
    """

    frame_index: NonNegativeInt = 0


class MultirotorWaypointsResetOptions(ResetOptions):
    """The options the multirotor waypoints env's ``reset`` accepts.

    Attributes:
        frame_index (None | StrictInt): fly this entry of `frames` in place
            of a random draw; ``None`` draws one. It must be an index of
            `frames`.
    """

    frame_index: None | StrictInt = None


class MultirotorWaypointsEnvConfig(QuadXEnvConfig):
    """Config of the multirotor waypoints task.

    `drone_config` and `randomizer` are not used: the vehicles and their
    randomization are the entries of `frames`, and both fields must be left
    at their defaults.

    Attributes:
        drone_config (MultirotorConfig): not used; must be left at its default.
        randomizer (None | Randomizer[MultirotorConfig]): not used; must be
            left ``None``.
        frames (FrozenSequence[Randomizer[MultirotorConfig]]): the pool of
            vehicles. Each reset draws one entry uniformly, then samples it.
            Repeat an entry to weight it. Every entry must share one
            `control_hz`, fly `flight_mode`, and keep its default pose.
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        waypoints (WaypointHandlerConfig): the waypoints to reach: how many,
            how close, and whether a yaw target must be matched too.
        flight_mode (StrictInt): the flight mode of every vehicle, a built-in
            QuadX mode from 0 to 7; it fixes the meaning and the bounds of the
            action.
        flight_dome_size (PositiveFloat): radius of the allowable flying area
            around the origin, m; it bounds the position actions.
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s.
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated.
        angle_representation (AngleRepresentation): whether the observation
            carries the orientation as Euler angles (3 values) or as a
            quaternion (4 values).
        agent_hz (PositiveInt): rate of the agent to environment interaction;
            must roundly divide the `control_hz` of the vehicles.
        world_scale (PositiveFloat): scaling factor for the ground plane.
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

    frames: FrozenSequence[Randomizer[MultirotorConfig]] = Field(
        default=MORPHOLOGY_FRAMES, min_length=1, validate_default=True
    )
    sparse_reward: StrictBool = False
    waypoints: WaypointHandlerConfig = WaypointHandlerConfig()
    flight_dome_size: PositiveFloat = 5.0
    max_duration_seconds: PositiveFloat = 20.0

    @model_validator(mode="after")
    def _check_frames_replace_the_vehicle(self) -> Self:
        """Rejects a `drone_config` or a `randomizer`, which this env does not use.

        Returns:
            Self: the validated config.
        """
        default = type(self).model_fields["drone_config"].default
        if self.randomizer is not None or self.drone_config != default:
            raise ValueError(
                "`drone_config` / `randomizer` are not used by this env: put the "
                "vehicles and their rules in `frames`."
            )
        return self

    @model_validator(mode="after")
    def _check_frames_share_control_hz(self) -> Self:
        """Rejects a pool whose vehicles run at different control rates.

        Returns:
            Self: the validated config.
        """
        rates = sorted({frame.base.control_hz for frame in self.frames})
        if len(rates) > 1:
            raise ValueError(
                f"Every entry of `frames` must share one `control_hz`, found {rates}."
            )
        return self

    @model_validator(mode="after")
    def _check_frames_fly_the_flight_mode(self) -> Self:
        """Rejects a `flight_mode` that is not a built-in QuadX mode of every vehicle.

        Mode -1 (raw pwm) has one value per rotor, and a custom mode belongs to
        one vehicle, so neither gives one action for the whole pool.

        Returns:
            Self: the validated config.
        """
        if self.flight_mode < 0 or self.flight_mode not in QUADX_SETPOINT_KINDS:
            raise ValueError(
                f"`flight_mode` ({self.flight_mode}) must be a built-in QuadX "
                f"flight mode from 0 to 7: mode -1 and custom modes are not "
                f"accepted by this env."
            )
        for index, frame in enumerate(self.frames):
            modes = sorted(frame.base.flight_modes())
            if self.flight_mode not in modes:
                raise ValueError(
                    f"`flight_mode` ({self.flight_mode}) is not a flight mode of "
                    f"`frames[{index}].base` ({modes})."
                )
        return self

    @model_validator(mode="after")
    def _check_frame_poses_unset(self) -> Self:
        """Rejects a spawn pose on a vehicle of the pool, which the env overrides.

        Returns:
            Self: the validated config.
        """
        for index, frame in enumerate(self.frames):
            fields = type(frame.base).model_fields
            for pose in ("start_pos", "start_orn_euler"):
                if getattr(frame.base, pose) != fields[pose].default:
                    raise ValueError(
                        f"`frames[{index}].base.{pose}` must be left at its "
                        f"default: the env sets the spawn pose. Set the env "
                        f"config's `start_pos` / `start_orn` instead."
                    )
        return self

    @property
    def vehicle(self) -> MultirotorConfig:
        """The vehicle that fixes the rates and the action bounds.

        Every entry of `frames` shares its `control_hz`
        (`_check_frames_share_control_hz`).

        Returns:
            MultirotorConfig: the base of the first entry of `frames`.
        """
        return self.frames[0].base

    @property
    def auxiliary_dim(self) -> int:
        """Size of the auxiliary state: one slot per rotor of the largest vehicle.

        Returns:
            int: the largest rotor count of the pool; a vehicle with fewer
                rotors fills the remaining slots with zeros.
        """
        return max(len(frame.base.rotors.rotors) for frame in self.frames)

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
    QuadXBaseEnv[WaypointObs, MultirotorWaypointsEnvConfig, MultirotorWaypointsEnvInfo]
):
    """Multirotor Waypoints Environment.

    Each episode flies one vehicle of `frames`, drawn uniformly unless the
    reset option `frame_index` names one. The action is the QuadX setpoint of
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
        super().__init__(
            config=checked_env_config(config, MultirotorWaypointsEnvConfig),
            render_mode=render_mode,
            info_type=MultirotorWaypointsEnvInfo,
        )
        self.auxiliary_dim: int = self.config.auxiliary_dim
        self.reset_options: MultirotorWaypointsResetOptions = self.default_reset_options

        # define waypoints
        self.waypoints = self.config.waypoints.instantiate(
            WaypointContext(
                flight_dome_size=self.config.flight_dome_size,
                enable_render=self.render_mode is not None,
            )
        )
        self.observation_space = self.waypoints.observation_space(self.combined_space)

    def parse_reset_options(self, options: None | Mapping[str, object]) -> None:
        """Parses the options given to ``reset``.

        Args:
            options (None | Mapping[str, object]): `frame_index`, see
                :class:`MultirotorWaypointsResetOptions`; ``None`` selects the
                env's `default_reset_options`.

        Raises:
            ValueError: if `frame_index` is not an index of `frames`.
        """
        parsed = parse_reset_options(MultirotorWaypointsResetOptions, options)
        self.reset_options = (
            parsed if parsed is not None else self.default_reset_options
        )
        index = self.reset_options.frame_index
        num_frames = len(self.config.frames)
        if index is not None and not 0 <= index < num_frames:
            raise ValueError(
                f"`frame_index` ({index}) must be in [0, {num_frames}), the "
                f"indices of `frames`."
            )

    def sample_drone_config(self) -> MultirotorConfig:
        """The vehicle of this episode: one entry of `frames`, then sampled.

        Returns:
            MultirotorConfig: the sampled vehicle config, before it is posed.
        """
        forced = self.reset_options.frame_index
        index = (
            int(self.np_random.integers(len(self.config.frames)))
            if forced is None
            else forced
        )
        self.info.frame_index = index
        return self.config.frames[index].sample(self.np_random)

    def compute_auxiliary(self) -> FloatArray:
        """Returns the rotor throttles, padded with zeros to `auxiliary_dim`.

        Returns:
            FloatArray: (auxiliary_dim,) throttles, zeros after the last rotor.
        """
        aux_state = self.aviary.aux_state(0)
        padded = np.zeros((self.auxiliary_dim,))
        padded[: aux_state.shape[0]] = aux_state
        return padded

    def reset_task(self) -> None:
        """Samples the waypoints of the new episode."""
        self.waypoints.reset(self.aviary, self.np_random)

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation as well as the distances to target.
        - "attitude" (Box)
        ----- ang_vel (vector of 3 values)
        ----- ang_pos (vector of 3/4 values)
        ----- lin_vel (vector of 3 values)
        ----- lin_pos (vector of 3 values)
        ----- previous_action (vector of 4 values)
        ----- rotor throttles, zero-padded (vector of `auxiliary_dim` values)
        - "target_deltas" (Sequence)
        ----- list of body_frame distances to target (vector of 3/4 values)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()

        self.state = self.waypoints.observation(
            attitude=self.attitude_observation(
                ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
            ),
            ang_pos=ang_pos,
            lin_pos=lin_pos,
            quaternion=quaternion,
        )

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
