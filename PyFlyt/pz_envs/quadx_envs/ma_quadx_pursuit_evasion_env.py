"""Multi-agent QuadX pursuit-evasion environment.

Agent `uav_0` flies the evader; agents `uav_1` and up fly the pursuers. A
pursuer that comes within `capture_radius` of the evader ends the game for
every agent. The fleet-wide game state (positions, ground-frame velocities,
the collision and dome latches, the capture) is computed in
:meth:`MAQuadXPursuitEvasionEnv.update_states` after every control step; the
per-agent hooks only read it.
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
    IntArray,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    StrictInt,
)
from PyFlyt.gym_envs.env_config import checked_env_config
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo
from PyFlyt.pz_envs.ma_base_env import MARenderMode
from PyFlyt.pz_envs.quadx_envs.ma_quadx_base_env import (
    MAQuadXBaseEnv,
    MAQuadXEnvConfig,
)

EVADER_ID = 0
"""The agent id of the evader: agent `uav_0`. Agents `uav_1` and up are the pursuers."""

OTHER_AGENT_DIM = 7
"""Size of the observation of one other agent: relative position (3), relative
velocity (3), and a flag that is 1.0 while that agent is in the game (1)."""


class PursuitEvasionEnvInfo(AircraftEnvInfo):
    """Info of one agent of the pursuit-evasion game.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the flight dome.
        env_complete (StrictBool): never set by this env.
        collision (StrictBool): the vehicle touched a body.
        captured (StrictBool): a pursuer came within `capture_radius` of the
            evader in this agent step; the game ends.
        opponents_down (StrictBool): every opponent of the agent is out of the
            game by a failure (for a pursuer: the evader; for the evader: every
            pursuer); the game ends.
        evader_distance (NonNegativeFloat): for a pursuer, its distance to the
            evader; for the evader, the distance to the nearest pursuer that is
            in the game; m. 0.0 in the info of `reset`.
    """

    captured: StrictBool = False
    opponents_down: StrictBool = False
    evader_distance: NonNegativeFloat = 0.0


class MAQuadXPursuitEvasionEnvConfig(MAQuadXEnvConfig):
    """Config of the multi-agent QuadX pursuit-evasion game.

    Attributes:
        num_pursuers (PositiveInt): number of pursuers; the env has
            `num_pursuers + 1` agents.
        capture_radius (PositiveFloat): a pursuer within this distance of the
            evader (centre to centre) captures it, m.
        pursuer_spawn_radius (PositiveFloat): the pursuers spawn equally spaced
            on a horizontal circle of this radius around the origin, m.
        evader_spawn_radius (NonNegativeFloat): the evader spawns uniformly in
            a horizontal disc of this radius around the origin, m.
        spawn_min_height (PositiveFloat): lowest spawn height of any agent, m.
        spawn_max_height (PositiveFloat): highest spawn height of any agent, m.
        capture_reward (NonNegativeFloat): reward to each pursuer at a
            capture; the evader gets its negative.
        distance_reward_weight (NonNegativeFloat): weight of the dense
            distance term.
        sparse_reward (StrictBool): if ``True``, no dense term.
        flight_mode (StrictInt): the flight mode of every vehicle; 6 is
            `vx, vy, vr, vz` in the ground frame.
        flight_dome_size (PositiveFloat): radius of the dome around the
            origin, m.
        max_setpoint_velocity (PositiveFloat): bound of each linear-velocity
            action, m/s.
        max_duration_seconds (PositiveFloat): simulated time after which every
            live agent is truncated.
        start_pos (FrozenSequence[Vec3]): inherited and unused: must stay at
            its default, the env samples the spawn poses.
        start_orn (FrozenSequence[Vec3]): inherited and unused: must stay at
            its default, the env samples the spawn poses.
    """

    num_pursuers: PositiveInt = 2
    capture_radius: PositiveFloat = 0.5
    pursuer_spawn_radius: PositiveFloat = 4.0
    evader_spawn_radius: NonNegativeFloat = 1.0
    spawn_min_height: PositiveFloat = 1.0
    spawn_max_height: PositiveFloat = 3.0
    capture_reward: NonNegativeFloat = 100.0
    distance_reward_weight: NonNegativeFloat = 0.1
    sparse_reward: StrictBool = False
    flight_mode: StrictInt = 6
    flight_dome_size: PositiveFloat = 6.0
    max_setpoint_velocity: PositiveFloat = 2.0
    max_duration_seconds: PositiveFloat = 20.0

    @model_validator(mode="after")
    def _check_spawn_heights_ordered(self) -> Self:
        """Rejects a spawn height range whose bounds are swapped.

        Returns:
            Self: the validated config.
        """
        if self.spawn_min_height > self.spawn_max_height:
            raise ValueError(
                f"`spawn_min_height` ({self.spawn_min_height}) must not be more "
                f"than `spawn_max_height` ({self.spawn_max_height})."
            )
        return self

    @model_validator(mode="after")
    def _check_spawn_clear_of_capture(self) -> Self:
        """Rejects spawn radii that could start a game already captured.

        Returns:
            Self: the validated config.
        """
        if self.pursuer_spawn_radius - self.evader_spawn_radius <= self.capture_radius:
            raise ValueError(
                f"`pursuer_spawn_radius` - `evader_spawn_radius` "
                f"({self.pursuer_spawn_radius} - {self.evader_spawn_radius}) must "
                f"be more than `capture_radius` ({self.capture_radius})."
            )
        return self

    @model_validator(mode="after")
    def _check_spawn_inside_dome(self) -> Self:
        """Rejects spawn points that could lie outside the flight dome.

        Returns:
            Self: the validated config.
        """
        if math.hypot(self.pursuer_spawn_radius, self.spawn_max_height) >= (
            self.flight_dome_size
        ):
            raise ValueError(
                f"`pursuer_spawn_radius` ({self.pursuer_spawn_radius}) at "
                f"`spawn_max_height` ({self.spawn_max_height}) must be inside "
                f"`flight_dome_size` ({self.flight_dome_size})."
            )
        return self

    @model_validator(mode="after")
    def _check_start_pose_unset(self) -> Self:
        """Rejects a `start_pos` or `start_orn`, which the env does not use.

        Returns:
            Self: the validated config.
        """
        fields = type(self).model_fields
        for name in ("start_pos", "start_orn"):
            if getattr(self, name) != fields[name].default:
                raise ValueError(
                    f"`{name}` must be left at its default: the pursuit-evasion "
                    f"env samples the spawn poses; set `pursuer_spawn_radius`, "
                    f"`evader_spawn_radius`, `spawn_min_height` or "
                    f"`spawn_max_height` instead."
                )
        return self

    @property
    def num_agents(self) -> int:
        """Number of agents, and of vehicles, in the env.

        Returns:
            int: the pursuers and the one evader, `num_pursuers + 1`.
        """
        return self.num_pursuers + 1

    def instantiate(
        self, render_mode: None | MARenderMode = None
    ) -> MAQuadXPursuitEvasionEnv:
        """Instantiates the env.

        Args:
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.

        Returns:
            MAQuadXPursuitEvasionEnv: the env.
        """
        return MAQuadXPursuitEvasionEnv(self, render_mode)


class MAQuadXPursuitEvasionEnv(
    MAQuadXBaseEnv[FloatArray, MAQuadXPursuitEvasionEnvConfig, PursuitEvasionEnvInfo]
):
    """Pursuer quadrotors try to come near one evader quadrotor.

    The evader tries to stay away. Every agent has the same action space; the
    roles differ only in the role flag of the observation and in the reward.
    """

    metadata = {"render_modes": ["human"], "name": "ma_quadx_pursuit_evasion_v0"}

    # compute results once per agent step (R9); the family base sets True (Open 2)
    results_per_substep = False

    def __init__(
        self,
        config: None | MAQuadXPursuitEvasionEnvConfig = None,
        render_mode: None | MARenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | MAQuadXPursuitEvasionEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.
        """
        super().__init__(
            config=checked_env_config(config, MAQuadXPursuitEvasionEnvConfig),
            render_mode=render_mode,
            info_type=PursuitEvasionEnvInfo,
        )

        # the combined state, the role flag and one slot per other agent
        n = self.num_possible_agents
        self.agent_observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_spaces[0].shape[0] + 1 + OTHER_AGENT_DIM * (n - 1),),
            dtype=np.float64,
        )
        self.reset_game_state()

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

    def reset_game_state(self) -> None:
        """Creates the fleet-wide game state of a new episode, all zeros."""
        n = self.num_possible_agents
        self.drone_ids: IntArray = np.zeros((n,), dtype=np.int64)
        self.positions: FloatArray = np.zeros((n, 3))
        self.velocities: FloatArray = np.zeros((n, 3))
        self.collided: BoolArray = np.zeros((n,), dtype=bool)
        self.out_of_bounds: BoolArray = np.zeros((n,), dtype=bool)
        self.down: BoolArray = np.zeros((n,), dtype=bool)
        self.evader_distances: FloatArray = np.zeros((n - 1,))
        self.captured: bool = False

    def spawn_poses(self) -> tuple[FloatArray, FloatArray]:
        """Samples where every vehicle spawns this episode.

        The draws come from `self.np_random` in a fixed order: the phase of the
        pursuer ring, the evader's radius and bearing, then every height.

        Returns:
            tuple[FloatArray, FloatArray]: the (num_agents, 3) positions (row
                0 the evader, rows 1 and up the pursuers) and the
                (num_agents, 3) Euler orientations, all zero.
        """
        n = self.num_possible_agents
        config = self.config
        phase = self.np_random.uniform(0.0, 2.0 * np.pi)
        radius = config.evader_spawn_radius * math.sqrt(self.np_random.uniform())
        bearing = self.np_random.uniform(0.0, 2.0 * np.pi)
        heights = self.np_random.uniform(
            config.spawn_min_height, config.spawn_max_height, size=(n,)
        )

        angles = phase + 2.0 * np.pi * np.arange(config.num_pursuers) / (
            config.num_pursuers
        )
        positions = np.zeros((n, 3))
        positions[EVADER_ID, :2] = (
            radius * math.cos(bearing),
            radius * math.sin(bearing),
        )
        positions[1:, 0] = config.pursuer_spawn_radius * np.cos(angles)
        positions[1:, 1] = config.pursuer_spawn_radius * np.sin(angles)
        positions[:, 2] = heights
        return positions, np.zeros((n, 3))

    def reset_task(self) -> None:
        """Clears the game state and records the body id of every vehicle."""
        self.reset_game_state()
        self.drone_ids = np.array(
            [drone.Id for drone in self.aviary.drones], dtype=np.int64
        )

    # ------------------------------------------------------------------ #
    # fleet-wide state
    # ------------------------------------------------------------------ #

    def in_game_mask(self) -> BoolArray:
        """Which agents are still in the game.

        Returns:
            BoolArray: (num_agents,), ``True`` for an agent that is live at
                the start of the agent step and not down.
        """
        live = np.array([agent in self.agents for agent in self.possible_agents])
        return live & ~self.down

    def update_states(self) -> None:
        """Updates the fleet-wide game state after one control step.

        `Aviary.step` clears `contact_array` on every control step, so the
        collisions and the exits from the dome are latched here: one in an
        early control step of the agent step is not lost. The capture is
        latched the same way.
        """
        states = np.stack(self.aviary.all_states, axis=0)
        self.positions = states[:, 3, :]
        self.velocities = np.array(
            [self.aviary.client.getBaseVelocity(int(i))[0] for i in self.drone_ids],
            dtype=np.float64,
        )
        self.collided |= self.aviary.contact_array[self.drone_ids].any(axis=-1)
        self.out_of_bounds |= (
            np.linalg.norm(self.positions, axis=-1) > self.config.flight_dome_size
        )
        self.down = self.collided | self.out_of_bounds
        self.evader_distances = np.linalg.norm(
            self.positions[1:] - self.positions[EVADER_ID], axis=-1
        )

        in_game = self.in_game_mask()
        hunting = in_game[1:] & (self.evader_distances < self.config.capture_radius)
        self.captured |= bool(in_game[EVADER_ID] and hunting.any())

    # ------------------------------------------------------------------ #
    # per-agent hooks
    # ------------------------------------------------------------------ #

    def compute_observation_by_id(self, agent_id: int) -> FloatArray:
        """Computes the observation of one agent.

        The parts, in order:
        - ang_vel (3 values)
        - ang_pos (3 values) or the quaternion (4 values)
        - lin_vel, body frame (3 values)
        - lin_pos, ground frame (3 values)
        - auxiliary information (one value per rotor)
        - previous action (4 values)
        - role flag: 1.0 for the evader, 0.0 for a pursuer (1 value)
        - for every other agent, in ascending id order: relative position (3),
        relative ground-frame velocity (3), 1.0 if that agent is in the game
        (1); the 6 relative values are zeros for an agent out of the game.

        Args:
            agent_id (int): the agent id.

        Returns:
            FloatArray: the observation.
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude_by_id(
            agent_id
        )
        in_game = self.in_game_mask()
        others = np.zeros((self.num_possible_agents - 1, OTHER_AGENT_DIM))
        for slot, other in enumerate(
            j for j in range(self.num_possible_agents) if j != agent_id
        ):
            if not in_game[other]:
                continue
            others[slot, 0:3] = self.positions[other] - self.positions[agent_id]
            others[slot, 3:6] = self.velocities[other] - self.velocities[agent_id]
            others[slot, 6] = 1.0

        return np.concatenate(
            [
                ang_vel,
                quaternion if self.observe_quaternion else ang_pos,
                lin_vel,
                lin_pos,
                self.aviary.aux_state(agent_id),
                self.past_action_by_id(agent_id),
                [1.0 if agent_id == EVADER_ID else 0.0],
                others.reshape(-1),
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
        info = self.infos[agent_id]
        is_evader = agent_id == EVADER_ID
        pursuers_in_game = ~self.down[1:]
        if is_evader:
            distances = (
                self.evader_distances[pursuers_in_game]
                if pursuers_in_game.any()
                else self.evader_distances
            )
            distance = float(distances.min())
            opponents_down = bool(self.down[1:].all())
        else:
            distance = float(self.evader_distances[agent_id - 1])
            opponents_down = bool(self.down[EVADER_ID])
        info.evader_distance = distance
        info.captured = self.captured
        info.opponents_down = opponents_down

        # failures: the base sets the reward to `failure_penalty` after this hook
        if self.collided[agent_id]:
            info.collision = True
            self.mark_failure(agent_id)
        if self.out_of_bounds[agent_id]:
            info.out_of_bounds = True
            self.mark_failure(agent_id)

        reward = 0.0
        if self.captured:
            reward += (
                -self.config.capture_reward if is_evader else self.config.capture_reward
            )
        if not self.config.sparse_reward:
            sign = 1.0 if is_evader else -1.0
            reward += (
                sign
                * self.config.distance_reward_weight
                * distance
                / self.config.flight_dome_size
            )

        termination = self.captured or opponents_down
        return termination, self.step_limit_reached(), reward
