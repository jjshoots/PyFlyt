"""Multiagent Fixedwing Dogfighting Environment."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import numpy.typing as npt
from annotated_types import Ge, Le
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
from PyFlyt.core.vehicles import DroneConfig
from PyFlyt.gym_envs.env_config import checked_env_config
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo
from PyFlyt.pz_envs.fixedwing_envs.ma_fixedwing_base_env import (
    MAFixedwingBaseEnv,
    MAFixedwingEnvConfig,
)
from PyFlyt.pz_envs.ma_base_env import MARenderMode, as_vec3

UnitInterval = Annotated[float, Ge(0), Le(1)]
"""A weight between 0 and 1, both included."""

Float32Array = npt.NDArray[np.float32]
"""A float32 array: the healths and the accumulated rewards, kept in single
precision so that the rewards stay those of PyFlyt 1.0."""

DogfightObs = FloatArray | dict[str, FloatArray]
"""The observation of one agent: one flat vector, or ``{"self", "others"}``
when the config does not flatten it."""


class DogfightEnvInfo(AircraftEnvInfo):
    """Info of one agent of the dogfight.

    Attributes:
        out_of_bounds (StrictBool): the aircraft left the flight dome.
        env_complete (StrictBool): the task was completed.
        collision (StrictBool): the aircraft collided.
        health (float): remaining health of the aircraft, from 1.0 down to 0.0.
        received_hits (StrictInt): number of hits the aircraft has taken this
            episode.
        dead (StrictBool): the aircraft ran out of health.
        team_win (StrictBool): every opponent is out of health while any of
            the agent's own team has health left.
    """

    health: float = 1.0
    received_hits: StrictInt = 0
    dead: StrictBool = False
    team_win: StrictBool = False


class MAFixedwingDogfightEnvConfig(MAFixedwingEnvConfig):
    """Config of the team dogfight task.

    Attributes:
        team_size (PositiveInt): number of planes that comprises a team.
        spawn_min_radius (NonNegativeFloat): agents are spawned in a circle
            pointing outwards, this value is the min radius of that circle.
        spawn_max_radius (NonNegativeFloat): agents are spawned in a circle
            pointing outwards, this value is the max radius of that circle.
        spawn_min_height (PositiveFloat): minimum height to spawn the agents
            at the beginning of the simulation.
        spawn_max_height (PositiveFloat): maximum height to spawn the agents
            at the beginning of the simulation.
        damage_per_hit (NonNegativeFloat): health taken from an aircraft for
            each opponent that hits it (in the lethal cone, in range and
            chasing), once per simulation step (one ``Aviary.step``, a control
            step; an env step runs ``env_step_ratio`` of them); each agent
            starts with a health of 1.0.
        lethal_distance (PositiveFloat): how close before weapons become
            effective.
        lethal_angle_radians (PositiveFloat): the width of the cone of fire.
        aggressiveness (UnitInterval): a value between 0 and 1 controlling how
            greedy the reward function is. Lower values lead to greedier
            policies.
        cooperativeness (UnitInterval): a value between 0 and 1 controlling
            how cooperative with each other the reward function is.
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        flatten_observation (StrictBool): if False, this returns a Dict style
            observation.
        flight_dome_size (PositiveFloat): size of the allowable flying area.
    """

    team_size: PositiveInt = 2
    spawn_min_radius: NonNegativeFloat = 10.0
    spawn_max_radius: NonNegativeFloat = 50.0
    spawn_min_height: PositiveFloat = 20.0
    spawn_max_height: PositiveFloat = 50.0
    damage_per_hit: NonNegativeFloat = 0.003
    lethal_distance: PositiveFloat = 20.0
    lethal_angle_radians: PositiveFloat = 0.07
    aggressiveness: UnitInterval = 0.5
    cooperativeness: UnitInterval = 0.5
    sparse_reward: StrictBool = False
    flatten_observation: StrictBool = True
    flight_dome_size: PositiveFloat = 800.0

    @model_validator(mode="after")
    def _check_spawn_bounds_ordered(self) -> Self:
        """Rejects a spawn range whose minimum exceeds its maximum.

        Returns:
            Self: the validated config.
        """
        if self.spawn_min_radius > self.spawn_max_radius:
            raise ValueError(
                f"`spawn_min_radius` ({self.spawn_min_radius}) must not exceed "
                f"`spawn_max_radius` ({self.spawn_max_radius})."
            )
        if self.spawn_min_height > self.spawn_max_height:
            raise ValueError(
                f"`spawn_min_height` ({self.spawn_min_height}) must not exceed "
                f"`spawn_max_height` ({self.spawn_max_height})."
            )
        return self

    @model_validator(mode="after")
    def _check_angle_representation_is_euler(self) -> Self:
        """Rejects the quaternion layout, which the dogfight does not observe.

        Returns:
            Self: the validated config.
        """
        if self.angle_representation != "euler":
            raise ValueError(
                f"`angle_representation` ({self.angle_representation!r}) must "
                f"be 'euler': the dogfight observes attitudes relative to "
                f"each other in Euler angles."
            )
        return self

    @property
    def num_agents(self) -> int:
        """Number of agents, and of vehicles, in the env.

        Returns:
            int: two teams of `team_size`.
        """
        return 2 * self.team_size

    def instantiate(
        self, render_mode: None | MARenderMode = None
    ) -> MAFixedwingDogfightEnv:
        """Instantiates the env.

        Args:
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.

        Returns:
            MAFixedwingDogfightEnv: the env.
        """
        return MAFixedwingDogfightEnv(self, render_mode)


class MAFixedwingDogfightEnv(
    MAFixedwingBaseEnv[DogfightObs, MAFixedwingDogfightEnvConfig, DogfightEnvInfo]
):
    """Team Dogfighting Environment for the Acrowing model using the PettingZoo API.

    Two teams of `team_size` aircraft spawn on a circle, pointing outwards.
    An aircraft damages an opponent that it keeps within range and inside its
    cone of fire; a team wins when every opponent is out of health.
    """

    metadata = {"render_modes": ["human"], "name": "ma_fixedwing_team_dogfight_v3"}

    failure_penalty = -1000.0
    """The reward of an aircraft whose step ends in a collision or out of the
    flight dome; the combat rewards (hits, a team win) stay as they are."""

    def __init__(
        self,
        config: None | MAFixedwingDogfightEnvConfig = None,
        render_mode: None | MARenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | MAFixedwingDogfightEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.
        """
        super().__init__(
            config=checked_env_config(config, MAFixedwingDogfightEnvConfig),
            render_mode=render_mode,
            info_type=DogfightEnvInfo,
        )
        num_agents = self.num_possible_agents
        team_size = self.config.team_size

        # some environment constants
        self.team_flag: BoolArray = np.concatenate(
            (
                np.zeros((team_size,), dtype=bool),
                np.ones((team_size,), dtype=bool),
            ),
            axis=-1,
        )

        # the mask for friendly fire
        base_mask = np.ones((team_size, team_size), dtype=bool)
        self.friendly_fire_mask: BoolArray = np.concatenate(
            (
                np.concatenate((~base_mask, base_mask), axis=0),
                np.concatenate((base_mask, ~base_mask), axis=0),
            ),
            axis=1,
        )

        # observation_space
        self_space_shape = self.combined_space.shape[0] + 1
        others_space_shape = 12 + 1 + 1
        self.flat_observation_dim: int = (
            self_space_shape + (num_agents - 1) * others_space_shape
        )
        self.agent_observation_space: spaces.Box | spaces.Dict
        if not self.config.flatten_observation:
            self.agent_observation_space = spaces.Dict(
                {
                    # base + health
                    "self": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(self_space_shape,),
                        dtype=np.float64,
                    ),
                    # attitude + health + team_mask
                    "others": spaces.Sequence(
                        space=spaces.Box(
                            low=-np.inf,
                            high=np.inf,
                            shape=(others_space_shape,),
                            dtype=np.float64,
                        ),
                        stack=True,
                    ),
                }
            )
        else:
            self.agent_observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.flat_observation_dim,),
                dtype=np.float64,
            )

        # some rendering constants
        self.hit_colour: FloatArray = np.array([1.0, 0.0, 0.0, 0.2])
        self.nohit_color: FloatArray = np.array([0.0, 0.0, 0.0, 0.025])

        # per-episode state, created in `reset_task`
        self.start_velocity: FloatArray = np.zeros((num_agents, 3))
        self.drone_ids: IntArray = np.zeros((num_agents,), dtype=np.int64)
        self.observations: list[dict[str, FloatArray]] = []
        self.reset_combat_state()

    def observation_space(self, agent: str) -> spaces.Box | spaces.Dict:
        """The observation space of an agent; every agent has the same.

        Args:
            agent (str): the agent name.

        Returns:
            spaces.Box | spaces.Dict: a flat box, or ``{"self", "others"}``
                when the config does not flatten the observation.
        """
        return self.agent_observation_space

    def spawn_poses(self) -> tuple[FloatArray, FloatArray]:
        """Samples where every aircraft spawns this episode.

        The aircraft start equally spaced on a circle, pointing outwards and
        flying forwards at 20 m/s.

        Returns:
            tuple[FloatArray, FloatArray]: the (num_agents, 3) positions and
                the (num_agents, 3) Euler orientations.
        """
        num_agents = self.num_possible_agents

        # start out pointing in outward directions equally spaced
        start_radian = np.pi / self.config.team_size * np.arange(
            num_agents
        ) + self.np_random.uniform(0.0, 2 * np.pi)
        start_radius = self.np_random.uniform(
            low=self.config.spawn_min_radius,
            high=self.config.spawn_max_radius,
            size=(num_agents,),
        )
        start_height = self.np_random.uniform(
            low=self.config.spawn_min_height,
            high=self.config.spawn_max_height,
            size=(num_agents,),
        )

        # define the starting positions
        start_pos = np.zeros((num_agents, 3))
        start_pos[:, 0] = start_radius * np.cos(start_radian)
        start_pos[:, 1] = start_radius * np.sin(start_radian)
        start_pos[:, 2] = start_height

        # define the starting orientations
        start_orn = np.zeros((num_agents, 3))
        start_orn[:, 2] = start_radian + self.np_random.random(num_agents) * np.pi / 8.0

        # define custom forward velocity
        _, forward_vecs = self.compute_rotation_forward(start_orn)
        self.start_velocity = forward_vecs * 20.0

        return start_pos, start_orn

    def configure_drone(self, agent_id: int, drone_config: DroneConfig) -> DroneConfig:
        """Sends the aircraft of one agent off flying forwards.

        Args:
            agent_id (int): the agent id.
            drone_config (DroneConfig): the posed vehicle config.

        Returns:
            DroneConfig: the vehicle config with its starting velocity set.
        """
        return drone_config.replace(
            {"starting_velocity": as_vec3(self.start_velocity[agent_id])}
        )

    def reset_combat_state(self) -> None:
        """Clears the per-episode state of the engagement."""
        num_agents = self.num_possible_agents

        # inactive is a flag for when an aircraft has hit the ground and has 0 velocity
        self.inactive: BoolArray = np.zeros(num_agents, dtype=bool)

        # attitudes and health of all drones
        self.healths: Float32Array = np.ones(num_agents, dtype=np.float32)
        self.attitudes: FloatArray = np.zeros((num_agents, 4, 3), dtype=np.float64)
        self.other_attitudes: FloatArray = np.zeros(
            (num_agents, num_agents, 4, 3), dtype=np.float64
        )

        # engagement status
        self.in_cone: BoolArray = np.zeros((num_agents, num_agents), dtype=bool)
        self.in_range: BoolArray = np.zeros((num_agents, num_agents), dtype=bool)
        self.chasing: BoolArray = np.zeros((num_agents, num_agents), dtype=bool)

        # engagement state
        self.current_hits: BoolArray = np.zeros((num_agents, num_agents), dtype=bool)
        self.current_angles: FloatArray = np.zeros((num_agents, num_agents))
        self.current_offsets: FloatArray = np.zeros((num_agents, num_agents))
        self.current_distances: FloatArray = np.zeros((num_agents, num_agents))

        # past engagement state
        self.previous_hits: BoolArray = self.current_hits.copy()
        self.previous_angles: FloatArray = self.current_angles.copy()
        self.previous_offsets: FloatArray = self.current_offsets.copy()
        self.previous_distances: FloatArray = self.current_distances.copy()

        # distance from the origin
        self.distances_from_origin: FloatArray = np.zeros((num_agents,))

        # accumulation for rew, term, trunc, info
        self.accumulated_rewards: Float32Array = np.zeros(
            (num_agents,), dtype=np.float32
        )
        self.accumulated_terminations: BoolArray = np.zeros((num_agents,), dtype=bool)
        self.accumulated_truncations: BoolArray = np.zeros((num_agents,), dtype=bool)
        self.accumulated_infos: list[DogfightEnvInfo] = self.fresh_infos()

        # some tracking statistics
        self.received_hits: IntArray = np.zeros((num_agents,), dtype=np.int64)

        # for rendering
        self.current_render_hits: BoolArray = np.zeros((num_agents,), dtype=bool)
        self.current_render_deads: BoolArray = np.zeros((num_agents,), dtype=bool)
        self.previous_render_hits: BoolArray = np.zeros((num_agents,), dtype=bool)
        self.previous_render_deads: BoolArray = np.zeros((num_agents,), dtype=bool)

    def reset_task(self) -> None:
        """Resets the state of the engagement and paints the teams."""
        # store all drone ids
        self.drone_ids = np.array([drone.Id for drone in self.aviary.drones])

        self.reset_combat_state()

        # if we're rendering, set the colors of the wingtips and tail components
        if self.render_mode is not None:
            for agent_id in range(self.num_possible_agents):
                # wingtips and tail component IDs
                for component_id in [1, 2, 3, 4]:
                    self.aviary.client.changeVisualShape(
                        self.aviary.drones[agent_id].Id,
                        component_id,
                        rgbaColor=(
                            np.array([1.0, 0.0, 0.0, 1.0])
                            if self.team_flag[agent_id]
                            else np.array([0.0, 0.0, 1.0, 1.0])
                        ),
                    )

    def end_reset(self) -> None:
        """Settles the simulation, then drops the rewards the settling accumulated.

        The first step then reports only the rewards of that step.
        """
        super().end_reset()
        self.accumulated_rewards[:] = 0.0

    def update_states(self) -> None:
        """Updates all states and rewards after the aviary has stepped."""
        self._compute_observation()
        self._compute_term_trunc_rew_info()

    def _update_combat_state(self) -> None:
        """Computes who engages whom, and every aircraft as the others see it.

        Sets, for n aircraft:
        - in_cone: an [n, n] array indicating which agents have which agents in the lethal cone.
        - in_range: an [n, n] array indicating which agents have which agents in range.
        - chasing: an [n, n] array indicating which are in pursuit of which agents.
        - current_hits: an [n, n] array indicating agent has shot which agent.
        - current_distances: an [n, n] array of distances between each agent and every other agent.
        - current_angles: an [n, n] array of engagement angles between each agent and every other agent.
        - current_offsets: an [n, n] array of engagement offsets between each agent and every other agent.
        - other_attitudes: an [n, n, 4, 3] of each agents states relative to self.
        - distances_from_origin: an [n] array for the distances of each agent from the origin of the world.
        """
        ############################################################################################
        # COMPUTE HITS
        ############################################################################################

        # get the rotation matrices and forward vectors
        # attitudes returns the position of the aircraft nose, shift it to the center of the body
        rotation, forward_vecs = self.compute_rotation_forward(self.attitudes[:, 1])
        self.attitudes[:, -1, :] = self.attitudes[:, -1, :] - (forward_vecs * 0.35)

        # separation here is a [self, other, 3] array of pointwise distance vectors
        separation = self.attitudes[None, :, -1, :] - self.attitudes[:, None, -1, :]

        # compute the vectors of each drone to each drone
        current_distances = np.linalg.norm(separation, axis=-1)

        # compute engagement angles
        # WARNING: this has NaNs on the diagonal, watch for everything downstream
        with np.errstate(divide="ignore", invalid="ignore"):
            current_angles = np.arccos(
                np.sum(separation * forward_vecs[:, None, :], axis=-1)
                / current_distances
            )

        # compute engagement offsets
        current_offsets = np.linalg.norm(np.cross(separation, forward_vecs), axis=-1)

        # whether we're lethal or chasing or have opponent in cone
        in_cone = current_angles < self.config.lethal_angle_radians
        in_range = current_distances < self.config.lethal_distance
        chasing = np.abs(current_angles) < (np.pi / 2.0)

        # compute whether anyone hit anyone
        current_hits = in_cone & in_range & chasing

        ############################################################################################
        # COMPUTE STATES
        ############################################################################################

        # form the opponent state matrix
        # this is a [n, n, 4, 3] matrix since each agent needs to attend to every other agent
        opponent_attitudes = np.zeros(
            (self.attitudes.shape[0], *self.attitudes.shape), dtype=np.float64
        )

        # opponent angular rates are unchanged because already body frame
        opponent_attitudes[..., 0, :] = self.attitudes[:, 0, :]

        # opponent angular positions must convert to be relative to ours
        opponent_attitudes[..., 1, :] = (
            self.attitudes[None, :, 1] - self.attitudes[:, None, 1]
        )

        # rotate all velocities to be ground frame, this is [n, 3]
        ground_velocities = (rotation @ self.attitudes[:, -2, :][..., None])[..., 0]

        # then find all opponent velocities relative to our body frame
        # this is [self, other, 3]
        opponent_velocities = (
            ground_velocities[None, ..., None, :] @ rotation[:, None, ...]
        )[..., 0, :]

        # opponent velocities should be relative to our current velocity
        opponent_attitudes[..., 2, :] = (
            opponent_velocities - self.attitudes[:, 2, :][:, None, ...]
        )

        # opponent position is relative to ours in our body frame
        opponent_attitudes[..., 3, :] = separation @ rotation

        # compute distances from origin
        distances_from_origin = np.linalg.norm(self.attitudes[:, -1, :], axis=-1)

        self.in_cone = in_cone
        self.in_range = in_range
        self.chasing = chasing
        self.current_hits = current_hits
        self.current_distances = current_distances
        self.current_angles = current_angles
        self.current_offsets = current_offsets
        self.other_attitudes = opponent_attitudes
        self.distances_from_origin = distances_from_origin

    def _compute_observation(self) -> None:
        """Reads the simulation and builds the observation of every agent."""
        # get the states of both drones
        self.attitudes = np.stack(self.aviary.all_states, axis=0)

        # record some past statistics
        self.previous_hits = self.current_hits.copy()
        self.previous_distances = self.current_distances.copy()
        self.previous_angles = self.current_angles.copy()
        self.previous_offsets = self.current_offsets.copy()

        # compute new states
        self._update_combat_state()

        # mask out friendly fire - we don't shoot our friends
        self.current_hits &= self.friendly_fire_mask

        # compute whether anyone hit anyone
        received_hits_per_agent = self.current_hits.sum(axis=0)
        self.received_hits += received_hits_per_agent
        self.healths -= self.config.damage_per_hit * received_hits_per_agent
        self.healths[self.healths < 0.0] = 0.0

        # deactivate aircraft if they're dead, have heights close to the ground and have velocity less than 0.1
        self.inactive = (
            (self.healths <= 0.0)
            & (self.attitudes[:, -1, -1] < 2.0)
            & (np.linalg.norm(self.attitudes[:, -2, :], axis=-1) < 0.1)
        )

        # flatten things
        flat_attitudes = self.attitudes.reshape(self.num_possible_agents, -1)
        # widened to the float64 of the observation; exact
        flat_healths = self.healths.reshape(self.num_possible_agents, -1).astype(
            np.float64
        )
        flat_other_attitudes = self.other_attitudes.reshape(
            self.num_possible_agents, self.num_possible_agents, -1
        )

        # start stacking the observations
        self.observations = []
        for i in range(self.num_possible_agents):
            # flag for still active aircraft since we want to eliminate redundant observations
            relevant = np.ones(self.num_possible_agents, dtype=bool)
            relevant[i] = False
            relevant &= ~self.inactive

            # build the observation
            self.observations.append(
                {
                    # formulate the observation of self
                    "self": np.concatenate(
                        (
                            flat_attitudes[i],
                            self.aviary.aux_state(i),
                            flat_healths[i],
                            self.past_actions[i],
                        ),
                        axis=-1,
                    ),
                    # formulate the others status: select perspective, then pick out if active
                    "others": np.concatenate(
                        (
                            flat_other_attitudes[i][relevant, ...],
                            flat_healths[relevant, ...],
                            (self.team_flag[relevant, None] == self.team_flag[i]),
                        ),
                        axis=-1,
                    ),
                }
            )

    def _compute_engagement_rewards(self) -> Float32Array:
        """Computes the reward of every agent for engaging its opponents.

        Returns:
            Float32Array: [n, ] array of rewards for engagement.
        """
        # init engagement rewards
        # this is a [self, other] array for `self` engaging `other`
        # the transpose of this is `other` engaging `self`
        engagement_rewards = np.zeros(
            (self.num_possible_agents, self.num_possible_agents), dtype=np.float32
        )

        # sparse reward computation
        if not self.config.sparse_reward:
            # reward for closing the distance
            delta_distance = np.clip(
                self.previous_distances - self.current_distances,
                a_min=0.0,
                a_max=None,
            ) * (
                ~self.in_range & self.chasing & self.friendly_fire_mask
            )  # positive good, symmetric matrix (before masking) in range [-inf, inf]
            engagement_rewards += 4.0 * delta_distance

            # reward for progressing to engagement, penalty for losing angles is less
            # WARNING: NaN introduced here
            # positive good, asymmetric matrix (before masking) in range [-inf, inf]
            delta_angles = (self.previous_angles - self.current_angles) * (
                self.in_range & self.friendly_fire_mask
            )  # positive is good
            delta_angles[delta_angles < 0.0] *= self.config.aggressiveness
            engagement_rewards += 30.0 * delta_angles

            # reward for engaging the enemy, penalty for being engaged
            # WARNING: NaN introduced here
            inverse_abs_angles = (1.0 / (self.current_angles + 0.1)) * (
                self.friendly_fire_mask & self.in_range & self.chasing
            )  # positive good, asymmetric matrix (before masking) in range [0, inf]
            engagement_rewards += 3.0 * (
                inverse_abs_angles
                - (1.0 - self.config.aggressiveness) * inverse_abs_angles.T
            )

        # reward for hits, penalty for being hit
        engagement_rewards += 20.0 * (
            self.current_hits - (1.0 - self.config.aggressiveness) * self.current_hits.T
        )

        # remove the nans, and sum rewards along axes
        np.fill_diagonal(engagement_rewards, 0.0)
        engagement_rewards = engagement_rewards.sum(axis=1)

        # team-based rewards
        # reward for your friends hitting enemies, and penalty otherwise
        # we get 0.5x what our teammates receive
        engagement_rewards[self.team_flag] += (
            self.config.cooperativeness
            * (self.current_hits * self.team_flag[:, None]).sum()
        )
        engagement_rewards[~self.team_flag] += (
            self.config.cooperativeness
            * (self.current_hits * ~self.team_flag[:, None]).sum()
        )

        return engagement_rewards

    def _compute_boundary_rewards(self) -> Float32Array:
        """Computes the reward of every agent for keeping clear of the boundaries.

        Returns:
            Float32Array: [n, ] array of rewards for staying off the floor,
                inside the flight dome and away from the other aircraft.
        """
        boundary_rewards = np.zeros((self.num_possible_agents,), dtype=np.float32)

        if not self.config.sparse_reward:
            # too close to floor, add reward to encourage being above flight floor
            boundary_rewards += np.tanh(0.1 * self.attitudes[:, -1, -1] - 1.0)

            # too close to out of bounds, add penalty to avoid OOB
            boundary_rewards -= np.tanh(0.0025 * self.distances_from_origin - 1.0)

            # penalty for being too close to anyone, minus diagonal to ignore self
            boundary_rewards -= np.sum(
                10.0
                * (
                    (self.current_distances < 5.0)
                    - np.eye(self.current_distances.shape[0])
                )
                * (5.0 - self.current_distances),
                axis=-1,
            )

        return boundary_rewards

    def _compute_term_trunc_rew_info(self) -> None:
        """Accumulates the results of every agent for the current simulation step."""
        # accumulate engagement rewards and handle truncation
        self.accumulated_rewards += self._compute_engagement_rewards()
        self.accumulated_rewards += self._compute_boundary_rewards()
        self.accumulated_truncations |= self.step_limit_reached()

        # out of health
        zero_healths = self.healths <= 1e-3
        self.accumulated_terminations |= zero_healths

        # collision; the step reward becomes the failure penalty when popped
        collisions = self.aviary.contact_array[self.drone_ids].sum(axis=-1) > 0
        self.accumulated_terminations |= collisions
        self.healths[collisions] = 0.0

        # exceed flight dome; the step reward becomes the failure penalty when popped
        out_of_bounds = self.distances_from_origin > self.config.flight_dome_size
        self.accumulated_terminations |= out_of_bounds
        self.healths[out_of_bounds] = 0.0

        # all opponents deactivated, override reward, not add
        # this is hardcoded to have 2 teams by default
        team_wins = np.zeros_like(self.team_flag, dtype=bool)
        for team in [True, False]:
            team_wins[self.team_flag == team] = np.all(
                self.healths[self.team_flag != team] <= 0.0
            ) & np.any(self.healths[self.team_flag == team] > 0.0)
        self.accumulated_terminations |= team_wins
        self.accumulated_rewards[team_wins] = 300.0

        # splice out infos
        for agent_id, info in enumerate(self.accumulated_infos):
            info.health = float(self.healths[agent_id])
            info.received_hits = int(self.received_hits[agent_id])
            if zero_healths[agent_id]:
                info.dead = True
            if collisions[agent_id]:
                info.collision = True
            if out_of_bounds[agent_id]:
                info.out_of_bounds = True
            if team_wins[agent_id]:
                info.team_win = True

    def compute_observation_by_id(self, agent_id: int) -> DogfightObs:
        """Returns the observation of one agent, flattened if configured so.

        Args:
            agent_id (int): the agent id.

        Returns:
            DogfightObs: ``{"self", "others"}``, or both in one vector that is
                zero-padded where inactive aircraft have dropped out.
        """
        if not self.config.flatten_observation:
            return self.observations[agent_id]

        flat_observation = np.concatenate(
            (
                self.observations[agent_id]["self"],
                self.observations[agent_id]["others"].flatten(),
            ),
            axis=-1,
        )
        return np.concatenate(
            (
                flat_observation,
                np.zeros(self.flat_observation_dim - flat_observation.shape[0]),
            )
        )

    def compute_term_trunc_reward_by_id(
        self, agent_id: int
    ) -> tuple[bool, bool, float]:
        """Pops the results that one agent accumulated since it last reported.

        Args:
            agent_id (int): the agent id.

        Returns:
            tuple[bool, bool, float]: termination, truncation, reward.
        """
        reward = float(self.accumulated_rewards[agent_id])
        self.infos[agent_id] = self.accumulated_infos[agent_id]
        if self.infos[agent_id].collision or self.infos[agent_id].out_of_bounds:
            self.mark_failure(agent_id)

        # reset reward and info since this is a pop operation
        self.accumulated_rewards[agent_id] = 0.0
        self.accumulated_infos[agent_id] = DogfightEnvInfo()

        return (
            bool(self.accumulated_terminations[agent_id]),
            bool(self.accumulated_truncations[agent_id]),
            reward,
        )

    def post_step(self) -> None:
        """Recolours the gunsights and the dead aircraft when rendering."""
        if self.render_mode is None:
            return

        # colour the gunsights conditionally
        self.previous_render_hits = self.current_render_hits.copy()
        self.current_render_hits = self.current_hits.sum(axis=1) > 0
        for i in np.nonzero(
            self.current_render_hits != self.previous_render_hits,
        )[0]:
            self.aviary.client.changeVisualShape(
                self.aviary.drones[i].Id,
                7,
                rgbaColor=(
                    self.hit_colour if self.current_render_hits[i] else self.nohit_color
                ),
            )

        # blacken dead agents and make gunsight clear
        self.previous_render_deads = self.current_render_deads.copy()
        self.current_render_deads = self.healths <= 0.0
        for i in np.nonzero(
            self.current_render_deads != self.previous_render_deads,
        )[0]:
            for component_id in range(7):
                self.aviary.client.changeVisualShape(
                    self.aviary.drones[i].Id,
                    component_id,
                    rgbaColor=(np.array([0.0, 0.0, 0.0, 1.0])),
                )
            self.aviary.client.changeVisualShape(
                self.aviary.drones[i].Id,
                7,
                rgbaColor=(np.array([0.0, 0.0, 0.0, 0.0])),
            )
