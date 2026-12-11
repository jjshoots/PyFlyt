"""Multi-agent QuadX slung-load environment: a team carries one payload on tethers."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    NonNegativeFloat,
    PositiveFloat,
    StrictBool,
    StrictInt,
    Vec3,
)
from PyFlyt.env_base.env_config import checked_env_config
from PyFlyt.env_base.env_payloads import AircraftEnvInfo, ResetOptions
from PyFlyt.env_base.utils.tether_handler import TetherHandlerConfig
from PyFlyt.pettingzoo_envs.ma_base_env import MARenderMode, parse_known_reset_options
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_base_env import (
    MAQuadXBaseEnv,
    MAQuadXEnvConfig,
)

_PAYLOAD_RGBA = (0.9, 0.1, 0.1, 1.0)
"""Colour of the payload."""

_GOAL_RGBA = (0.1, 0.9, 0.1, 0.4)
"""Colour of the goal marker."""


class SlungLoadEnvInfo(AircraftEnvInfo):
    """Info of the slung-load task. Every agent reports the same values.

    Attributes:
        out_of_bounds (StrictBool): a vehicle of the team left the flight dome.
        env_complete (StrictBool): the payload reached the goal slowly enough.
        collision (StrictBool): a vehicle of the team touched a body (the
            floor, another vehicle, the payload).
        payload_collision (StrictBool): the payload touched the floor.
        distance_to_goal (NonNegativeFloat): distance from the payload to the
            goal after the step, m.
    """

    payload_collision: StrictBool = False
    distance_to_goal: NonNegativeFloat = 0.0


class SlungLoadResetOptions(ResetOptions):
    """The options a reset of the slung-load task accepts.

    Attributes:
        goal (None | Vec3): pins the goal of the payload for this episode,
            ground frame, m; ``None`` samples it.
    """

    goal: None | Vec3 = None


class MAQuadXSlungLoadEnvConfig(MAQuadXEnvConfig):
    """Config of the multi-agent QuadX slung-load task.

    Attributes:
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated, s.
        start_pos (FrozenSequence[Vec3]): spawn position of each vehicle; its
            length is the number of agents. The payload hangs below their
            centroid.
        start_orn (FrozenSequence[Vec3]): spawn orientation of each vehicle,
            in Euler angles (radians); one per entry of `start_pos`.
        flight_mode (StrictInt): the flight mode of all vehicles; the default
            6 commands a ground-frame velocity and a yaw rate.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. An agent farther than this from the
            origin is out (`out_of_bounds`) and its episode ends as a failure.
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s.
        sparse_reward (StrictBool): whether to drop the dense progress term.
        tether (TetherHandlerConfig): the rope that joins each vehicle to the
            payload.
        payload_mass (PositiveFloat): mass of the payload, kg. It must be
            positive: a massless body is static.
        payload_radius (PositiveFloat): radius of the spherical payload, m.
        goal_min_distance (NonNegativeFloat): least horizontal distance of the
            goal from the payload spawn position, m.
        goal_max_distance (NonNegativeFloat): largest horizontal distance of
            the goal from the payload spawn position, m.
        goal_min_height (PositiveFloat): lowest height of the goal, m.
        goal_max_height (PositiveFloat): highest height of the goal, m.
        goal_reach_distance (PositiveFloat): the payload reaches the goal
            when it is closer than this, m.
        goal_reach_speed (PositiveFloat): a reach counts only when the
            payload is slower than this, m/s.
    """

    max_duration_seconds: PositiveFloat = 20.0
    start_pos: FrozenSequence[Vec3] = Field(
        default=((-0.3, 0.0, 1.5), (0.3, 0.0, 1.5)),
        min_length=1,
        validate_default=True,
    )
    start_orn: FrozenSequence[Vec3] = Field(
        default=((0.0, 0.0, 0.0),) * 2, validate_default=True
    )
    flight_mode: StrictInt = 6
    flight_dome_size: PositiveFloat = 5.0
    max_setpoint_velocity: PositiveFloat = 1.0
    sparse_reward: StrictBool = False
    tether: TetherHandlerConfig = TetherHandlerConfig()
    payload_mass: PositiveFloat = 0.01
    payload_radius: PositiveFloat = 0.02
    goal_min_distance: NonNegativeFloat = 1.0
    goal_max_distance: NonNegativeFloat = 2.0
    goal_min_height: PositiveFloat = 0.5
    goal_max_height: PositiveFloat = 1.5
    goal_reach_distance: PositiveFloat = 0.25
    goal_reach_speed: PositiveFloat = 0.5

    def _horizontal_offsets(self) -> list[float]:
        """The horizontal distance of each vehicle from the centroid of `start_pos`.

        Returns:
            list[float]: one distance per entry of `start_pos`, m.
        """
        starts = np.array(self.start_pos, dtype=np.float64)
        centroid = starts.mean(axis=0)
        return [float(np.hypot(*(start[:2] - centroid[:2]))) for start in starts]

    @property
    def payload_start_pos(self) -> Vec3:
        """Where the payload spawns.

        Below the centroid of `start_pos`, at the lowest point every tether
        reaches: z = max_i(z_i - sqrt(length**2 - r_i**2)), r_i the
        horizontal distance of vehicle i from the centroid.

        Returns:
            Vec3: the spawn position of the payload, ground frame, m.
        """
        starts = np.array(self.start_pos, dtype=np.float64)
        centroid = starts.mean(axis=0)
        length = self.tether.length
        z = max(
            float(start[2]) - math.sqrt(max(length**2 - r**2, 0.0))
            for start, r in zip(starts, self._horizontal_offsets())
        )
        return (float(centroid[0]), float(centroid[1]), z)

    @model_validator(mode="after")
    def _check_tethers_reach_payload(self) -> Self:
        """Rejects a vehicle too far from the centroid for its tether to reach.

        Returns:
            Self: the validated config.
        """
        for index, r in enumerate(self._horizontal_offsets()):
            if r >= self.tether.length:
                raise ValueError(
                    f"`start_pos[{index}]` is {r:.4f} m from the centroid of "
                    f"`start_pos`; it must be less than `tether.length` "
                    f"({self.tether.length} m) for the tether to reach the payload."
                )
        return self

    @model_validator(mode="after")
    def _check_payload_spawns_above_floor(self) -> Self:
        """Rejects a payload spawn position at or below the floor.

        Returns:
            Self: the validated config.
        """
        z = self.payload_start_pos[2]
        if z <= self.payload_radius:
            raise ValueError(
                f"The payload spawns at height {z:.4f} m, which must be more "
                f"than `payload_radius` ({self.payload_radius} m); raise "
                f"`start_pos` or shorten `tether.length`."
            )
        return self

    @model_validator(mode="after")
    def _check_goal_region(self) -> Self:
        """Rejects a goal region that is empty, below the floor or out of the dome.

        Returns:
            Self: the validated config.
        """
        if self.goal_min_distance > self.goal_max_distance:
            raise ValueError(
                f"`goal_min_distance` ({self.goal_min_distance}) must not be "
                f"more than `goal_max_distance` ({self.goal_max_distance})."
            )
        if self.goal_min_height > self.goal_max_height:
            raise ValueError(
                f"`goal_min_height` ({self.goal_min_height}) must not be more "
                f"than `goal_max_height` ({self.goal_max_height})."
            )
        if self.goal_min_height <= self.payload_radius:
            raise ValueError(
                f"`goal_min_height` ({self.goal_min_height}) must be more than "
                f"`payload_radius` ({self.payload_radius})."
            )
        payload_x, payload_y, _ = self.payload_start_pos
        reach = (
            math.hypot(payload_x, payload_y)
            + self.goal_max_distance
            + max(self._horizontal_offsets())
        )
        if reach >= self.flight_dome_size:
            raise ValueError(
                f"A vehicle above the farthest goal is {reach:.4f} m from the "
                f"origin; `flight_dome_size` ({self.flight_dome_size}) must be "
                f"more. Reduce `goal_max_distance` or raise `flight_dome_size`."
            )
        if self.goal_max_height + self.tether.length >= self.flight_dome_size:
            raise ValueError(
                f"`goal_max_height` + `tether.length` "
                f"({self.goal_max_height + self.tether.length}) must be less "
                f"than `flight_dome_size` ({self.flight_dome_size})."
            )
        return self

    def instantiate(
        self, render_mode: None | MARenderMode = None
    ) -> MAQuadXSlungLoadEnv:
        """Instantiates the env.

        Args:
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.

        Returns:
            MAQuadXSlungLoadEnv: the env.
        """
        return MAQuadXSlungLoadEnv(self, render_mode)


class MAQuadXSlungLoadEnv(
    MAQuadXBaseEnv[FloatArray, MAQuadXSlungLoadEnvConfig, SlungLoadEnvInfo]
):
    """A team of quadrotors carries one payload on tethers to a goal.

    Each vehicle hangs the payload on its own rope tether. The team succeeds
    when the payload is near the goal and slow; it fails when any vehicle
    touches a body, the payload touches the floor, or a vehicle leaves the
    flight dome. Every agent has the same reward, end flags and info.
    """

    metadata = {"render_modes": ["human"], "name": "ma_quadx_slung_load_v0"}

    # results once per agent step (R9); the QuadX base sets True (Open 2)
    results_per_substep = False

    def __init__(
        self,
        config: None | MAQuadXSlungLoadEnvConfig = None,
        render_mode: None | MARenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | MAQuadXSlungLoadEnvConfig): the config describing
                this env; ``None`` is the default config.
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.
        """
        super().__init__(
            config=checked_env_config(config, MAQuadXSlungLoadEnvConfig),
            render_mode=render_mode,
            info_type=SlungLoadEnvInfo,
        )
        self.tethers = self.config.tether.instantiate()

        # observation space: the combined state, the payload, the goal and the team
        num_agents = self.num_possible_agents
        self.agent_observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_spaces[0].shape[0] + 9 + 6 * (num_agents - 1),),
            dtype=np.float64,
        )

        # per-episode state, created in `reset_task`
        self.payload_id: int = -1
        self.goal_marker_id: int = -1
        self.goal: FloatArray = np.zeros((3,))
        self.payload_pos: FloatArray = np.zeros((3,))
        self.payload_vel: FloatArray = np.zeros((3,))
        self.distance: float = 0.0
        self.previous_distance: float = 0.0
        self.vehicle_contact: bool = False
        self.payload_contact: bool = False
        self.left_dome: bool = False
        self.reset_options: None | SlungLoadResetOptions = None

    def observation_space(self, agent: str) -> spaces.Box:
        """The observation space of an agent; every agent has the same.

        Args:
            agent (str): the agent name.

        Returns:
            spaces.Box: the observation space.
        """
        return self.agent_observation_space

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #

    def parse_reset_options(self, options: None | Mapping[str, object]) -> None:
        """Keeps the reset options of this episode; unknown keys are ignored.

        Args:
            options (None | Mapping[str, object]): the options given to
                ``reset``; see :class:`SlungLoadResetOptions`.
        """
        self.reset_options = parse_known_reset_options(SlungLoadResetOptions, options)

    def reset_task(self) -> None:
        """Spawns the payload, the tethers and the goal marker; resets the task."""
        client = self.aviary.client
        config = self.config

        # the payload
        self.payload_id = client.createMultiBody(
            baseMass=config.payload_mass,
            baseCollisionShapeIndex=client.createCollisionShape(
                client.GEOM_SPHERE, radius=config.payload_radius
            ),
            baseVisualShapeIndex=client.createVisualShape(
                client.GEOM_SPHERE,
                radius=config.payload_radius,
                rgbaColor=_PAYLOAD_RGBA,
            ),
            basePosition=config.payload_start_pos,
        )

        # one tether from each vehicle to the payload
        self.tethers.reset(self.aviary)
        for drone in self.aviary.drones:
            self.tethers.attach(drone.Id, self.payload_id)

        # the goal, pinned or sampled, and its visual-only marker
        if self.reset_options is not None and self.reset_options.goal is not None:
            self.goal = np.array(self.reset_options.goal, dtype=np.float64)
        else:
            self.goal = self.sample_goal()
        self.goal_marker_id = client.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=client.createVisualShape(
                client.GEOM_SPHERE,
                radius=config.goal_reach_distance,
                rgbaColor=_GOAL_RGBA,
            ),
            basePosition=self.goal,
        )

        self.clear_latches()

    def sample_goal(self) -> FloatArray:
        """Samples the goal of the payload from the env's generator.

        Returns:
            FloatArray: (3,) goal, ground frame, m: a horizontal distance in
                [`goal_min_distance`, `goal_max_distance`] from the payload
                spawn position in a uniform direction, at a height in
                [`goal_min_height`, `goal_max_height`].
        """
        config = self.config
        distance = self.np_random.uniform(
            config.goal_min_distance, config.goal_max_distance
        )
        heading = self.np_random.uniform(0.0, 2.0 * math.pi)
        height = self.np_random.uniform(config.goal_min_height, config.goal_max_height)
        payload_x, payload_y, _ = config.payload_start_pos
        return np.array(
            [
                payload_x + distance * math.cos(heading),
                payload_y + distance * math.sin(heading),
                height,
            ],
            dtype=np.float64,
        )

    def end_reset(self) -> None:
        """Settles the simulation, then starts the progress measure from here."""
        super().end_reset()
        self.previous_distance = self.distance
        self.clear_latches()
        for info in self.infos:
            info.distance_to_goal = self.distance

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #

    def clear_latches(self) -> None:
        """Clears the failure events latched over the last agent step."""
        self.vehicle_contact = False
        self.payload_contact = False
        self.left_dome = False

    def update_states(self) -> None:
        """Reads the payload and latches the failure events of this control step.

        ``Aviary.step`` clears its contact array at the start of each control
        step, and the results are computed once per agent step, so a contact
        in an early control step is latched here.
        """
        aviary = self.aviary
        client = aviary.client
        position, _ = client.getBasePositionAndOrientation(self.payload_id)
        velocity, _ = client.getBaseVelocity(self.payload_id)
        self.payload_pos = np.array(position, dtype=np.float64)
        self.payload_vel = np.array(velocity, dtype=np.float64)
        self.distance = float(np.linalg.norm(self.payload_pos - self.goal))

        contacts = aviary.contact_array
        self.vehicle_contact |= any(
            bool(contacts[drone.Id].any()) for drone in aviary.drones
        )
        self.payload_contact |= bool(contacts[self.payload_id, aviary.planeId])
        self.left_dome |= any(
            float(np.linalg.norm(aviary.state(i)[3])) > self.config.flight_dome_size
            for i in range(self.num_possible_agents)
        )

    def compute_observation_by_id(self, agent_id: int) -> FloatArray:
        """Computes the observation of one agent.

        - ang_vel (3 values), body frame
        - ang_pos (3 values, or 4 for a quaternion)
        - lin_vel (3 values), body frame
        - lin_pos (3 values), ground frame
        - auxiliary information (one value per rotor)
        - previous action (4 values, or one per rotor in mode -1)
        - payload position relative to the vehicle (3 values), ground frame
        - payload velocity (3 values), ground frame
        - goal relative to the payload (3 values), ground frame
        - for each other vehicle ``j = (agent_id + k) % n``, ``k = 1 .. n-1``:
          its position relative to this vehicle and its velocity (6 values),
          ground frame

        Args:
            agent_id (int): the agent id.

        Returns:
            FloatArray: the observation.
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude_by_id(
            agent_id
        )
        parts: list[FloatArray] = [
            ang_vel,
            np.array(quaternion) if self.observe_quaternion else ang_pos,
            lin_vel,
            lin_pos,
            self.aviary.aux_state(agent_id),
            self.past_action_by_id(agent_id),
            self.payload_pos - lin_pos,
            self.payload_vel,
            self.goal - self.payload_pos,
        ]
        num_agents = self.num_possible_agents
        for k in range(1, num_agents):
            other = (agent_id + k) % num_agents
            other_velocity, _ = self.aviary.client.getBaseVelocity(
                self.aviary.drones[other].Id
            )
            parts.append(self.aviary.state(other)[3] - lin_pos)
            parts.append(np.array(other_velocity, dtype=np.float64))
        return np.concatenate(parts, axis=-1)

    def compute_term_trunc_reward_by_id(
        self, agent_id: int
    ) -> tuple[bool, bool, float]:
        """Computes the termination, truncation and reward of one agent.

        Every agent gets the same values: a failure of any vehicle, or of the
        payload, is a failure of the team. Failure wins over success.

        Args:
            agent_id (int): the agent id.

        Returns:
            tuple[bool, bool, float]: termination, truncation, reward.
        """
        info = self.infos[agent_id]
        info.distance_to_goal = self.distance
        trunc = self.step_limit_reached()
        info.collision = self.vehicle_contact
        info.payload_collision = self.payload_contact
        info.out_of_bounds = self.left_dome
        if self.vehicle_contact or self.payload_contact or self.left_dome:
            self.mark_failure(agent_id)
            return False, trunc, 0.0

        reward = 0.0
        if not self.config.sparse_reward:
            reward += 10.0 * (self.previous_distance - self.distance)

        speed = float(np.linalg.norm(self.payload_vel))
        if (
            self.distance < self.config.goal_reach_distance
            and speed < self.config.goal_reach_speed
        ):
            info.env_complete = True
            return True, trunc, reward + 100.0
        return False, trunc, reward

    def post_step(self) -> None:
        """Starts the progress measure and the failure latches of the next step."""
        self.previous_distance = self.distance
        self.clear_latches()
