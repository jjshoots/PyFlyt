"""Multiagent QuadX Formation Flight Environment.

N quadrotors keep the shape they spawn in while the centre of that shape, the
formation centre, flies through a sequence of seeded waypoints.
"""

from __future__ import annotations

import math

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import (
    BoolArray,
    FloatArray,
    NonNegativeFloat,
    PositiveFloat,
    StrictBool,
    Vec3,
)
from PyFlyt.env_base.env_config import AngleRepresentation, checked_env_config
from PyFlyt.env_base.utils.waypoint_handler import (
    WaypointContext,
    WaypointEnvInfo,
    WaypointHandlerConfig,
)
from PyFlyt.pettingzoo_envs.ma_base_env import MARenderMode
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_base_env import (
    MAQuadXBaseEnv,
    MAQuadXEnvConfig,
)

MIN_SLOT_HEIGHT: float = 0.5
"""Lowest height, m, that the lowest formation slot may have at the lowest
waypoint: `waypoints.min_height` plus the lowest slot offset in z."""


class FormationEnvInfo(WaypointEnvInfo):
    """Info of one agent of the formation flight task.

    Attributes:
        out_of_bounds (StrictBool): this agent left the flight dome.
        env_complete (StrictBool): the formation centre reached the last
            waypoint in this step.
        collision (StrictBool): this agent's vehicle touched a body.
        num_targets_reached (NonNegativeInt): waypoints the formation centre
            has reached, this step included.
        slot_error (NonNegativeFloat): this agent's distance from its slot,
            m.
        centre_distance (NonNegativeFloat): distance from the formation
            centre to the next waypoint, m.
    """

    slot_error: NonNegativeFloat = 0.0
    centre_distance: NonNegativeFloat = 0.0


class MAQuadXFormationEnvConfig(MAQuadXEnvConfig):
    """Config of the multi-agent QuadX formation flight task.

    The formation is the spawn layout: the slot of agent ``i`` is
    ``start_pos[i]`` minus the mean of `start_pos`.

    Attributes:
        max_duration_seconds (PositiveFloat): maximum simulation time of the
            environment.
        angle_representation (AngleRepresentation): can be "euler" or
            "quaternion".
        sparse_reward (StrictBool): if set, the reward is only the waypoint
            bonus (and the failure penalty).
        waypoints (WaypointHandlerConfig): the waypoints of the formation
            centre: how many, how close counts as reached, the lowest height.
            Yaw targets are not allowed.
        waypoint_dome_size (PositiveFloat): radius around the origin that the
            waypoints are sampled in, m.
        progress_weight (NonNegativeFloat): reward per metre that the
            formation centre comes closer to the next waypoint.
        slot_error_weight (NonNegativeFloat): penalty per metre of slot
            error, per agent step.
        waypoint_bonus (NonNegativeFloat): reward to each live agent on the
            agent step where the formation centre reaches a waypoint.
    """

    max_duration_seconds: PositiveFloat = 30.0
    angle_representation: AngleRepresentation = "quaternion"
    sparse_reward: StrictBool = False
    waypoints: WaypointHandlerConfig = WaypointHandlerConfig(
        num_targets=4, goal_reach_distance=0.5, min_height=1.0
    )
    waypoint_dome_size: PositiveFloat = 5.0
    progress_weight: NonNegativeFloat = 3.0
    slot_error_weight: NonNegativeFloat = 0.2
    waypoint_bonus: NonNegativeFloat = 10.0

    @model_validator(mode="after")
    def _check_at_least_two_agents(self) -> Self:
        """Rejects a fleet too small to make a formation.

        Returns:
            Self: the validated config.
        """
        if len(self.start_pos) < 2:
            raise ValueError(
                "`start_pos` must give at least 2 agents for a formation, "
                f"got {len(self.start_pos)}."
            )
        return self

    @model_validator(mode="after")
    def _check_no_yaw_targets(self) -> Self:
        """Rejects yaw targets: the formation centre has no heading.

        Returns:
            Self: the validated config.
        """
        if self.waypoints.use_yaw_targets:
            raise ValueError(
                "`waypoints.use_yaw_targets` must be False: the formation "
                "centre has no heading."
            )
        return self

    @model_validator(mode="after")
    def _check_waypoints_inside_dome(self) -> Self:
        """Rejects waypoints that could put a slot outside the flight dome.

        A sampled waypoint is within ``0.9 * waypoint_dome_size`` of the
        origin before its height is raised to `waypoints.min_height`, so its
        norm is below ``waypoint_dome_size + waypoints.min_height``.

        Returns:
            Self: the validated config.
        """
        bound = (
            self.waypoint_dome_size + self.waypoints.min_height + self.formation_radius
        )
        if bound >= self.flight_dome_size:
            raise ValueError(
                f"`waypoint_dome_size` ({self.waypoint_dome_size}) + "
                f"`waypoints.min_height` ({self.waypoints.min_height}) + the "
                f"formation radius ({self.formation_radius:.3f}) = {bound:.3f} "
                f"must be less than `flight_dome_size` ({self.flight_dome_size})."
            )
        return self

    @model_validator(mode="after")
    def _check_slots_above_floor(self) -> Self:
        """Rejects a formation whose lowest slot could be too near the floor.

        Returns:
            Self: the validated config.
        """
        lowest = self.waypoints.min_height + min(o[2] for o in self.slot_offsets)
        if lowest < MIN_SLOT_HEIGHT:
            raise ValueError(
                f"`waypoints.min_height` ({self.waypoints.min_height}) plus the "
                f"lowest slot offset of `start_pos` gives a lowest slot height of "
                f"{lowest:.3f} m, below {MIN_SLOT_HEIGHT} m."
            )
        return self

    @property
    def slot_offsets(self) -> tuple[Vec3, ...]:
        """The slot of each agent relative to the formation centre.

        Returns:
            tuple[Vec3, ...]: `start_pos` minus its mean, one per agent.
        """
        n = len(self.start_pos)
        mean = tuple(sum(p[k] for p in self.start_pos) / n for k in range(3))
        return tuple(
            (p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]) for p in self.start_pos
        )

    @property
    def formation_radius(self) -> float:
        """The largest distance from the formation centre to a slot.

        Returns:
            float: the radius, m.
        """
        return max(
            math.sqrt(o[0] ** 2 + o[1] ** 2 + o[2] ** 2) for o in self.slot_offsets
        )

    def instantiate(
        self, render_mode: None | MARenderMode = None
    ) -> MAQuadXFormationEnv:
        """Instantiates the env.

        Args:
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.

        Returns:
            MAQuadXFormationEnv: the env.
        """
        return MAQuadXFormationEnv(self, render_mode)


class MAQuadXFormationEnv(
    MAQuadXBaseEnv[FloatArray, MAQuadXFormationEnvConfig, FormationEnvInfo]
):
    """Multiagent QuadX Formation Flight Environment.

    The agents keep the shape of their spawn positions while the formation
    centre, the mean over live agents of position minus slot offset, flies
    through a sequence of waypoints. The progress term and the waypoint bonus
    are shared by all agents; the slot-error term is per agent.
    """

    metadata = {"render_modes": ["human"], "name": "ma_quadx_formation_v0"}

    # R9: compute results once per agent step; MAQuadXBaseEnv sets True (Open 2)
    results_per_substep = False

    def __init__(
        self,
        config: None | MAQuadXFormationEnvConfig = None,
        render_mode: None | MARenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | MAQuadXFormationEnvConfig): the config describing
                this env; ``None`` is the default config.
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.
        """
        super().__init__(
            config=checked_env_config(config, MAQuadXFormationEnvConfig),
            render_mode=render_mode,
            info_type=FormationEnvInfo,
        )

        # the slot of each agent relative to the formation centre, (N, 3)
        self.slot_offsets: FloatArray = np.array(
            self.config.slot_offsets, dtype=np.float64
        )

        # the waypoints of the formation centre
        self.waypoints = self.config.waypoints.instantiate(
            WaypointContext(
                flight_dome_size=self.config.waypoint_dome_size,
                enable_render=self.render_mode is not None,
            )
        )

        # observation space: combined state, slot and waypoint deltas, teammates
        n = self.num_possible_agents
        self.agent_observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_spaces[0].shape[0] + 6 + 6 * (n - 1),),
            dtype=np.float64,
        )

        # fleet state, filled by `_measure_fleet`
        self.positions: FloatArray = np.zeros((n, 3))
        self.velocities: FloatArray = np.zeros((n, 3))
        self.centre: FloatArray = np.zeros(3)
        self.slot_errors: FloatArray = np.zeros(n)
        self.centre_distance: float = 0.0
        self.previous_centre_distance: float = 0.0
        self.target_reached: bool = False
        self.collided: BoolArray = np.zeros((n,), dtype=bool)

    def observation_space(self, agent: str) -> spaces.Box:
        """The observation space of an agent; every agent has the same.

        Args:
            agent (str): the agent name.

        Returns:
            spaces.Box: the observation space.
        """
        return self.agent_observation_space

    def reset_task(self) -> None:
        """Samples the waypoints of the new episode (markers only when rendering)."""
        self.waypoints.reset(self.aviary, self.np_random)

    def update_states(self) -> None:
        """Measures the fleet after each control step.

        `Aviary.step` clears `contact_array` on every control step, so the
        collisions are latched here: one in an early control step of the
        agent step is not lost.
        """
        self._measure_fleet()
        self.collided |= self.aviary.contact_array[
            [drone.Id for drone in self.aviary.drones]
        ].any(axis=-1)

    def end_reset(self) -> None:
        """Settles the simulation, anchors the progress term and reports the measures."""
        super().end_reset()
        self.previous_centre_distance = self.centre_distance
        self.collided[:] = False
        for agent_id in range(self.num_possible_agents):
            self._report_measures(agent_id)

    def _report_measures(self, agent_id: int) -> None:
        """Writes the slot error and the centre distance of the last measure to the info.

        Args:
            agent_id (int): the agent id.
        """
        info = self.infos[agent_id]
        info.slot_error = float(self.slot_errors[agent_id])
        info.centre_distance = self.centre_distance

    def _measure_fleet(self) -> None:
        """Positions, velocities, centre, slot errors and next-waypoint distance.

        Assumes at least one live agent and at least one waypoint left; the
        callers guard both.
        """
        n = self.num_possible_agents
        self.positions = np.array([self.aviary.state(i)[3] for i in range(n)])
        self.velocities = np.array(
            [
                self.aviary.client.getBaseVelocity(self.aviary.drones[i].Id)[0]
                for i in range(n)
            ],
            dtype=np.float64,
        )
        live = [self.agent_name_mapping[agent] for agent in self.agents]
        self.centre = np.mean(self.positions[live] - self.slot_offsets[live], axis=0)
        self.slot_errors = np.linalg.norm(
            self.positions - (self.centre + self.slot_offsets), axis=1
        )
        self.centre_distance = float(
            np.linalg.norm(self.waypoints.targets[0] - self.centre)
        )
        self.target_reached = (
            self.centre_distance < self.config.waypoints.goal_reach_distance
        )

    def compute_observation_by_id(self, agent_id: int) -> FloatArray:
        """Computes the observation of one agent.

        This returns the observation.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - auxiliary information (one value per rotor)
        - previous_action (vector of 4 values)
        - slot delta, from the agent to its slot, body frame (3 values)
        - waypoint delta, from the centre to the next waypoint, body frame
        (3 values)
        - per teammate, in id order: relative position and relative
        velocity, body frame (6 values each)

        Args:
            agent_id (int): the agent id.

        Returns:
            FloatArray: the observation.
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude_by_id(
            agent_id
        )
        aux_state = self.aviary.aux_state(agent_id)

        # `delta @ rotation` expresses a ground-frame delta in the body frame
        rotation = np.array(
            self.aviary.client.getMatrixFromQuaternion(quaternion)
        ).reshape(3, 3)
        position = self.positions[agent_id]
        slot_delta = (self.centre + self.slot_offsets[agent_id] - position) @ rotation
        waypoint_delta = (self.waypoints.targets[0] - self.centre) @ rotation
        teammates = [
            np.concatenate(
                [
                    (self.positions[k] - position) @ rotation,
                    (self.velocities[k] - self.velocities[agent_id]) @ rotation,
                ]
            )
            for k in range(self.num_possible_agents)
            if k != agent_id
        ]

        return np.concatenate(
            [
                ang_vel,
                quaternion if self.observe_quaternion else ang_pos,
                lin_vel,
                lin_pos,
                aux_state,
                self.past_action_by_id(agent_id),
                slot_delta,
                waypoint_delta,
                *teammates,
            ],
            axis=-1,
        )

    def compute_term_trunc_reward_by_id(
        self, agent_id: int
    ) -> tuple[bool, bool, float]:
        """Computes the termination, truncation and reward of one agent.

        Args:
            agent_id (int): the agent id.

        Returns:
            tuple[bool, bool, float]: termination, truncation, reward.
        """
        # initialize; a failure terminates through `mark_failure`
        term = False
        trunc = self.step_limit_reached()
        reward = 0.0
        info = self.infos[agent_id]

        # collision
        if self.collided[agent_id]:
            info.collision = True
            self.mark_failure(agent_id)

        # exceed flight dome
        if np.linalg.norm(self.positions[agent_id]) > self.config.flight_dome_size:
            info.out_of_bounds = True
            self.mark_failure(agent_id)

        # dense shaping: shared progress of the centre, per-agent slot error
        if not self.config.sparse_reward:
            reward += self.config.progress_weight * (
                self.previous_centre_distance - self.centre_distance
            )
            reward -= self.config.slot_error_weight * float(self.slot_errors[agent_id])

        # the centre reached the next waypoint
        if self.target_reached:
            reward += self.config.waypoint_bonus
            # the last waypoint ends the episode of every live agent
            if len(self.waypoints.targets) == 1:
                term = True
                info.env_complete = True

        info.num_targets_reached = self.waypoints.num_targets_reached + int(
            self.target_reached
        )
        self._report_measures(agent_id)

        return term, trunc, reward

    def post_step(self) -> None:
        """Advances the shared waypoint once per agent step, after the results.

        Then re-measures the fleet over the agents still live and re-anchors
        the progress term, so neither a reached waypoint nor a culled agent
        gives a spurious progress reward on the next step. Clears the
        collision latch of the step.
        """
        self.collided[:] = False
        if self.target_reached:
            self.waypoints.advance_targets()
        if self.agents and not self.waypoints.all_targets_reached:
            self._measure_fleet()
            self.previous_centre_distance = self.centre_distance
