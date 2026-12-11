"""Quadplane Transition Environment: take off, transition, fly waypoints, transition back, land."""

from __future__ import annotations

import math
import os

import numpy as np
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import PositiveFloat, StrictBool, UnitInterval, Vec3
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.utils.waypoint_handler import (
    WaypointContext,
    WaypointEnvInfo,
    WaypointHandlerConfig,
    WaypointObs,
)
from PyFlyt.gymnasium_envs.quadplane_envs.quadplane_base_env import (
    QuadplaneBaseEnv,
    QuadplaneEnvConfig,
)
from PyFlyt.gymnasium_envs.utils.waypoint_space import waypoint_observation_space

_FLOOR_HALF_WIDTH = 100.0
"""Half the side of the floor's collision box at `world_scale=1`, m
(`plane.urdf` of pybullet_data: a 200 m x 200 m box)."""

_PAD_BASE_HEIGHT = -0.045
"""Height of the landing pad's base: the 0.1 m thick pad sits almost flush
with the floor (its top at 0.005 m), so leaving the pad is not a drop."""

_PAD_RADIUS = 2.0
"""Radius of the landing pad (`landing_pad.urdf`), m."""

_PAD_POINT: Vec3 = (0.0, 0.0, 0.0)
"""The point that the distance of the last leg (back to the pad) is measured to."""


class QuadplaneTransitionEnvInfo(WaypointEnvInfo):
    """Info of the Quadplane transition task.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): the vehicle reached every waypoint and then
            touched down softly on the landing pad.
        collision (StrictBool): the vehicle touched the floor or the pad too
            fast or too tilted (a hard contact).
        num_targets_reached (NonNegativeInt): waypoints reached so far.
        wing_borne (StrictBool): at the last control step, the forward speed
            was at least `cruise_speed` and every lift-rotor command at most
            `cruise_lift_limit`.
        transitioned (StrictBool): the vehicle was wing-borne at least once in
            this episode.
    """

    wing_borne: StrictBool = False
    transitioned: StrictBool = False


class QuadplaneTransitionEnvConfig(QuadplaneEnvConfig):
    """Config of the Quadplane transition task.

    Attributes:
        sparse_reward (StrictBool): whether to drop the dense reward terms.
        waypoints (WaypointHandlerConfig): the waypoints to pass while
            wing-borne; yaw targets are not supported.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. The waypoints are sampled within 0.9 of it.
        world_scale (PositiveFloat): scaling factor for the floor; at 2.0 the
            floor is 400 m x 400 m, so it covers the default dome.
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated, s.
        start_pos (Vec3): spawn position of the vehicle, at rest on the pad.
        cruise_speed (PositiveFloat): forward speed at or above which the
            vehicle can count as wing-borne, m/s.
        cruise_lift_limit (UnitInterval): the largest lift-rotor command at
            which the vehicle can count as wing-borne.
        max_touchdown_speed (PositiveFloat): contact speed above which a
            contact with the floor or the pad is a crash, m/s.
        max_touchdown_tilt (PositiveFloat): tilt of the body z axis from the
            ground-frame z axis above which a contact is a crash, rad.
    """

    sparse_reward: StrictBool = False
    waypoints: WaypointHandlerConfig = WaypointHandlerConfig(
        num_targets=2, goal_reach_distance=4.0, min_height=10.0
    )
    flight_dome_size: PositiveFloat = 150.0
    world_scale: PositiveFloat = 2.0
    max_duration_seconds: PositiveFloat = 150.0
    start_pos: Vec3 = (0.0, 0.0, 0.11)
    cruise_speed: PositiveFloat = 12.0
    cruise_lift_limit: UnitInterval = 0.25
    max_touchdown_speed: PositiveFloat = 1.0
    max_touchdown_tilt: PositiveFloat = 0.35

    @model_validator(mode="after")
    def _check_no_yaw_targets(self) -> Self:
        """Rejects yaw targets, which this task does not observe.

        Returns:
            Self: the validated config.
        """
        if self.waypoints.use_yaw_targets:
            raise ValueError(
                "`waypoints.use_yaw_targets` is not supported by the quadplane "
                "transition task, leave it False."
            )
        return self

    @model_validator(mode="after")
    def _check_flight_dome_finite(self) -> Self:
        """Rejects an infinite dome: the waypoints are sampled inside it.

        Returns:
            Self: the validated config.
        """
        if not math.isfinite(self.flight_dome_size):
            raise ValueError(
                f"`flight_dome_size` ({self.flight_dome_size}) must be finite: "
                "the waypoints are sampled inside the dome."
            )
        return self

    @model_validator(mode="after")
    def _check_floor_covers_dome(self) -> Self:
        """Rejects a dome that reaches past the edge of the floor.

        Returns:
            Self: the validated config.
        """
        if self.flight_dome_size > _FLOOR_HALF_WIDTH * self.world_scale:
            smallest = self.flight_dome_size / _FLOOR_HALF_WIDTH
            raise ValueError(
                f"`flight_dome_size` ({self.flight_dome_size}) must not exceed "
                f"the half width of the floor, {_FLOOR_HALF_WIDTH} m times "
                f"`world_scale` ({self.world_scale}): set `world_scale` to at "
                f"least {smallest}."
            )
        return self

    @model_validator(mode="after")
    def _check_waypoints_inside_dome(self) -> Self:
        """Rejects a lowest waypoint height that the sampled waypoints cannot respect.

        Returns:
            Self: the validated config.
        """
        if self.waypoints.min_height >= 0.9 * self.flight_dome_size:
            raise ValueError(
                f"`waypoints.min_height` ({self.waypoints.min_height}) must be "
                f"below 0.9 times `flight_dome_size` ({self.flight_dome_size}): "
                "the waypoints are sampled within 0.9 of the dome."
            )
        return self

    @model_validator(mode="after")
    def _check_start_on_pad(self) -> Self:
        """Rejects a spawn position off the landing pad or out of the dome.

        Returns:
            Self: the validated config.
        """
        horizontal = math.hypot(self.start_pos[0], self.start_pos[1])
        if horizontal >= _PAD_RADIUS or self.start_pos[2] >= self.flight_dome_size:
            raise ValueError(
                f"`start_pos` ({self.start_pos}) must be within {_PAD_RADIUS} m "
                "of the origin horizontally and below `flight_dome_size` "
                f"({self.flight_dome_size}): the episode starts at rest on the "
                "landing pad."
            )
        return self

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> QuadplaneTransitionEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            QuadplaneTransitionEnv: the env.
        """
        return QuadplaneTransitionEnv(self, render_mode)


class QuadplaneTransitionEnv(
    QuadplaneBaseEnv[
        WaypointObs, QuadplaneTransitionEnvConfig, QuadplaneTransitionEnvInfo
    ]
):
    """Quadplane Transition Environment.

    The vehicle starts at rest on a landing pad. It must take off on its lift
    rotors, transition to wing-borne flight, pass every waypoint while
    wing-borne, then return and touch down softly on the pad.

    Actions are one command per actuator (flight mode -1): the pwm of each
    lift rotor in [0, 1], the pwm of each cruise rotor in [0, 1], then each
    surface command in [-1, 1].
    """

    step_reward: float = -0.01
    """The reward every agent step starts from. The base value (-0.1) over a
    full episode of 4500 agent steps would make an early crash (-100) the
    better return."""

    def __init__(
        self,
        config: None | QuadplaneTransitionEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | QuadplaneTransitionEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, QuadplaneTransitionEnvConfig),
            render_mode=render_mode,
            info_type=QuadplaneTransitionEnvInfo,
        )

        # define waypoints
        self.waypoints = self.config.waypoints.instantiate(
            WaypointContext(
                flight_dome_size=self.config.flight_dome_size,
                enable_render=self.render_mode is not None,
            )
        )
        self.observation_space = waypoint_observation_space(
            self.combined_space, self.waypoints
        )

        # the landing pad
        file_dir = os.path.dirname(os.path.realpath(__file__))
        self.pad_urdf = os.path.join(file_dir, "../../models/landing_pad.urdf")

        # per-episode state, created in `reset_task`
        self.landing_pad_id: int = -1
        self.speed: float = 0.0
        self.previous_speed: float = 0.0
        self.tilt: float = 0.0
        self.forward_speed_now: float = 0.0
        self.previous_goal_distance: None | float = None
        self.goal_progress: float = 0.0
        self.previous_speed_potential: None | float = None
        self.speed_progress: float = 0.0

    def reset_task(self) -> None:
        """Resets the tracked values, spawns the landing pad and samples the waypoints."""
        self.speed = 0.0
        self.previous_speed = 0.0
        self.tilt = 0.0
        self.forward_speed_now = 0.0
        self.previous_goal_distance = None
        self.goal_progress = 0.0
        self.previous_speed_potential = None
        self.speed_progress = 0.0

        # the pad sits almost flush with the floor, under the spawn position
        self.landing_pad_id = self.aviary.client.loadURDF(
            self.pad_urdf,
            basePosition=[0.0, 0.0, _PAD_BASE_HEIGHT],
            useFixedBase=True,
        )

        self.waypoints.reset(self.aviary, self.np_random)

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation and records the values the reward reads.
        - "attitude" (Box)
        ----- ang_vel (vector of 3 values)
        ----- ang_pos (vector of 3/4 values)
        ----- lin_vel (vector of 3 values)
        ----- lin_pos (vector of 3 values)
        ----- previous_action (vector of 10 values)
        ----- auxiliary information (vector of 10 values)
        - "target_deltas" (Sequence)
        ----- list of body_frame distances to target (vector of 3 values);
        no row once every waypoint is reached
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()
        attitude = self.attitude_observation(
            ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
        )

        # speeds and tilt; the previous speed is the contact speed of a touchdown
        self.previous_speed = self.speed
        self.speed = float(np.linalg.norm(lin_vel))
        self.forward_speed_now = self.forward_speed(lin_vel)
        rotation = np.array(
            self.aviary.client.getMatrixFromQuaternion(quaternion)
        ).reshape(3, 3)
        self.tilt = float(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0)))

        # the handler has no target to measure once all are reached
        if self.waypoints.all_targets_reached:
            self.state = {
                "attitude": attitude,
                "target_deltas": np.zeros((0, self.waypoints.delta_dim)),
            }
            goal_distance = float(np.linalg.norm(lin_pos - np.array(_PAD_POINT)))
        else:
            self.state = self.waypoints.observation(
                attitude=attitude,
                ang_pos=ang_pos,
                lin_pos=lin_pos,
                quaternion=quaternion,
            )
            goal_distance = self.waypoints.distance_to_next_target

        # distance potential to the current goal
        if self.previous_goal_distance is None:
            self.goal_progress = 0.0
        else:
            self.goal_progress = self.previous_goal_distance - goal_distance
        self.previous_goal_distance = goal_distance

        # cruise-speed potential, only while a waypoint is left
        if self.waypoints.all_targets_reached:
            self.speed_progress = 0.0
            return
        potential = min(
            max(self.forward_speed_now, 0.0) / self.config.cruise_speed, 1.0
        )
        if self.previous_speed_potential is None:
            self.speed_progress = 0.0
        else:
            self.speed_progress = potential - self.previous_speed_potential
        self.previous_speed_potential = potential

    def _is_wing_borne(self) -> bool:
        """Whether the vehicle flies on its wing at this control step.

        Returns:
            bool: the forward speed is at least `cruise_speed` and every
                lift-rotor command is at most `cruise_lift_limit`.
        """
        lift_commands = self.action[: self.config.num_lift_rotors]
        return self.forward_speed_now >= self.config.cruise_speed and bool(
            np.all(lift_commands <= self.config.cruise_lift_limit)
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()
        if self.failure:
            return

        # contact with the floor or the pad; a hard contact is a crash
        contacts = self.aviary.contact_array[self.aviary.drones[0].Id]
        on_pad = bool(contacts[self.landing_pad_id])
        touching = on_pad or bool(contacts[self.aviary.planeId])
        # the speed before this control step: the contact impulse already
        # slowed the vehicle at this one
        soft = (
            self.previous_speed <= self.config.max_touchdown_speed
            and self.tilt <= self.config.max_touchdown_tilt
        )
        if touching and not soft:
            self.info.collision = True
            self.mark_failure()
            return

        wing_borne = self._is_wing_borne()
        self.info.wing_borne = wing_borne
        self.info.transitioned = self.info.transitioned or wing_borne

        # dense shaping: m closer to the current goal, and the cruise
        # potential (0 to `cruise_speed` is worth +10 once)
        if not self.config.sparse_reward:
            self.reward += self.goal_progress
            self.reward += 10.0 * self.speed_progress

        # a waypoint counts only when passed wing-borne
        if not self.waypoints.all_targets_reached:
            if self.waypoints.target_reached and wing_borne:
                self.reward = 100.0
                self.waypoints.advance_targets()
                # a new leg: no progress across the switch
                self.previous_goal_distance = None
                self.info.num_targets_reached = self.waypoints.num_targets_reached
            return

        # every waypoint reached: a soft touchdown on the pad completes the mission
        if on_pad:
            self.reward = 100.0
            self.termination |= True
            self.info.env_complete = True
