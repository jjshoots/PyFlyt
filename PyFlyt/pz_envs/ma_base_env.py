"""The common ancestor of every PyFlyt PettingZoo environment.

:class:`MAPyFlytBaseEnv` owns what the vehicle families share: building the
fleet from the config tree, the ``reset`` and ``step`` skeletons, the per-agent
result bookkeeping and the conversion to the per-agent dicts of the PettingZoo
API. A family base (QuadX, Fixedwing) adds its spaces and its action mapping;
a task env adds its observation and its reward. Each layer does so by
overriding hooks, never by copying the skeleton.

The config root, the info models and the reset options are those of the
Gymnasium layer (:mod:`PyFlyt.gym_envs.env_config`,
:mod:`PyFlyt.gym_envs.env_payloads`); the env classes stay separate, since a
``gymnasium.Env`` and a ``ParallelEnv`` exchange differently shaped data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Generic, Literal, TypeVar

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from PyFlyt.base.types import BoolArray, FloatArray, PositiveFloat, Vec3, Vec4
from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles import DroneConfig
from PyFlyt.core.wind import WindFieldConfig
from PyFlyt.gym_envs.env_config import FAILURE_PENALTY, BaseEnvConfig, DroneT
from PyFlyt.gym_envs.env_payloads import (
    EnvInfo,
    InfoValue,
    ResetOptions,
    parse_reset_options,
)

ObsT = TypeVar("ObsT")
InfoT = TypeVar("InfoT", bound=EnvInfo)
OptionsT = TypeVar("OptionsT", bound=ResetOptions)

MARenderMode = Literal["human"]
"""How a PettingZoo env renders: a GUI window. There is no ``rgb_array`` mode."""

AgentInfos = dict[str, dict[str, InfoValue]]
"""The info of every agent, in the shape the PettingZoo API returns."""


class MAEnvConfig(BaseEnvConfig[DroneT], Generic[DroneT]):
    """What every multi-agent PyFlyt env is built from: a fleet from one pool.

    Attributes:
        vehicle_pool (FrozenSequence[DroneT | Randomizer[DroneT]]): the
            vehicles the agents fly, at least one. On every reset each agent
            takes one entry: a pool of one entry makes no random draw, a
            larger pool draws one index per agent. A `Randomizer` entry is
            then sampled. Every entry must give the agents the same spaces.
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated.
        angle_representation (AngleRepresentation): whether the observation
            carries the orientation as Euler angles (3 values) or as a
            quaternion (4 values).
        agent_hz (PositiveInt): rate of the agent to environment interaction;
            must roundly divide the vehicle's `control_hz`.
        world_scale (PositiveFloat): size factor of the ground plane only:
            at 1.0 a flat floor 200 m x 200 m centred on the origin, top face
            at z = 0. It scales nothing else (vehicles, distances, gravity).
        camera (CameraConfig): the onboard camera of the agents that carry
            one. Its `fps` must be left unset: the env captures one image per
            agent step.
        wind (None | AnyWindFieldConfig): the wind field of every episode;
            ``None`` is still air.
        wind_randomizer (None | Randomizer[AnyWindFieldConfig]): when set, a
            new wind is sampled from it on every reset (one wind for the
            whole fleet), from the env's generator. Set at most one of `wind`
            and `wind_randomizer`.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. An agent farther than this from the
            origin is out (`out_of_bounds`) and its episode ends as a failure.
    """

    flight_dome_size: PositiveFloat

    @property
    @abstractmethod
    def num_agents(self) -> int:
        """Number of agents, and of vehicles, in the env.

        Returns:
            int: the size of the fleet.
        """
        raise NotImplementedError


ConfigT = TypeVar("ConfigT", bound=MAEnvConfig[DroneConfig])


def parse_known_reset_options(
    model: type[OptionsT], options: None | Mapping[str, object]
) -> None | OptionsT:
    """Parses reset options at the PettingZoo boundary, ignoring unknown keys.

    PettingZoo's own ``parallel_api_test`` resets with an option no env
    declares, so a PettingZoo env must ignore an unknown key; the Gymnasium
    envs stay strict. A declared key is still validated.

    Args:
        model (type[OptionsT]): the options model of the env.
        options (None | Mapping[str, object]): the dict the caller passed to
            ``reset``, or ``None`` when it passed none.

    Returns:
        None | OptionsT: the validated options, or ``None`` when the caller
            passed none.
    """
    if options is None:
        return None
    known = {key: value for key, value in options.items() if key in model.model_fields}
    return parse_reset_options(model, known)


def as_vec3(vector: FloatArray) -> Vec3:
    """Converts a (3,) array to the plain tuple that a config holds.

    Args:
        vector (FloatArray): a (3,) array.

    Returns:
        Vec3: the same three values.
    """
    return (float(vector[0]), float(vector[1]), float(vector[2]))


class MAPyFlytBaseEnv(
    ParallelEnv[str, ObsT, FloatArray], ABC, Generic[ObsT, ConfigT, InfoT]
):
    """Base of all PyFlyt PettingZoo environments: one vehicle per agent.

    Hooks, in the order a ``reset`` calls them: :meth:`parse_reset_options`,
    :meth:`spawn_poses`, :meth:`sample_drone_config` and
    :meth:`configure_drone` (once per agent, in agent order),
    :meth:`sample_wind_config`, :meth:`post_spawn`, :meth:`reset_task`,
    :meth:`update_states`, then :meth:`compute_observation_by_id`. On a ``step``: :meth:`update_states`
    after every control step, :meth:`compute_term_trunc_reward_by_id` and
    :meth:`compute_observation_by_id` for every live agent, then
    :meth:`post_step`.

    The hooks that return config (:meth:`spawn_poses` to
    :meth:`sample_wind_config`) only return their value: they write no task
    attribute and no info field. A task sets its episode state in
    :meth:`reset_task`.

    Per-agent results are held as arrays indexed by agent id and as one info
    model per agent; they become dicts keyed by agent name only in the return
    of ``reset`` and ``step``.

    Every agent has its own action space, auxiliary size and flight mode; a
    uniform fleet passes the same value for each agent. The fleet's action
    buffers are `action_dim` (the largest action size) wide: agent ``i``'s
    action fills the first `action_dims[i]` columns, the rest stay zero.
    """

    metadata = {"render_modes": ["human"], "name": "ma_pyflyt_base"}

    results_per_substep: bool = False
    """Whether per-agent results are computed after every control step of
    an agent step and accumulated, instead of once after the last."""

    failure_penalty: float = FAILURE_PENALTY
    """The reward of an agent whose step ends in a failure (see
    :meth:`mark_failure`): it replaces every other term of that agent's step,
    bonuses included."""

    def __init__(
        self,
        config: ConfigT,
        render_mode: None | MARenderMode,
        info_type: type[InfoT],
        action_spaces: Sequence[spaces.Box],
        auxiliary_dims: Sequence[int],
        flight_modes: Sequence[int],
    ) -> None:
        """Stores the config and builds the spaces shared by every task.

        Args:
            config (ConfigT): the config describing this env.
            render_mode (None | MARenderMode): how to render, or ``None`` to
                not render.
            info_type (type[InfoT]): the info model this env reports for
                every agent.
            action_spaces (Sequence[spaces.Box]): the action space of each
                agent, in agent-id order.
            auxiliary_dims (Sequence[int]): the size of the auxiliary state of
                each agent's vehicle, in agent-id order.
            flight_modes (Sequence[int]): the flight mode each agent's vehicle
                is set to after every reset, in agent-id order.

        Raises:
            ValueError: if a per-agent sequence does not hold one entry per
                agent.
        """
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Invalid render mode {render_mode}, only {self.metadata['render_modes']} allowed."
            )
        self.config: ConfigT = config
        self.render_mode = render_mode
        self.info_type = info_type

        # agents
        self.num_possible_agents: int = config.num_agents
        self.possible_agents = [f"uav_{i}" for i in range(self.num_possible_agents)]
        self.agent_name_mapping: dict[str, int] = {
            agent: i for i, agent in enumerate(self.possible_agents)
        }
        self.agents: list[str] = []

        # one action space, auxiliary size and flight mode per agent
        for name, values in (
            ("action_spaces", action_spaces),
            ("auxiliary_dims", auxiliary_dims),
            ("flight_modes", flight_modes),
        ):
            if len(values) != self.num_possible_agents:
                raise ValueError(
                    f"`{name}` must hold one entry per agent "
                    f"({self.num_possible_agents}), got {len(values)}."
                )

        # spaces: the task env builds its observation spaces from these
        self.agent_action_spaces: list[spaces.Box] = list(action_spaces)
        self.action_dims: list[int] = [space.shape[0] for space in action_spaces]
        self.action_dim: int = max(self.action_dims)  # width of the action buffers
        self.auxiliary_spaces: list[spaces.Box] = [
            spaces.Box(low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float64)
            for dim in auxiliary_dims
        ]
        # the whole implicit state space = attitude + auxiliary information + previous action
        self.combined_spaces: list[spaces.Box] = [
            spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(config.attitude_dim + aux_dim + action_dim,),
                dtype=np.float64,
            )
            for aux_dim, action_dim in zip(auxiliary_dims, self.action_dims)
        ]

        # constants
        self.flight_modes: list[int] = list(flight_modes)
        self.max_steps: int = config.max_steps
        self.env_step_ratio: int = config.env_step_ratio
        self.observe_quaternion: bool = config.angle_representation == "quaternion"

        # the one generator of the env: reseeded by `reset(seed=...)`, handed
        # to the randomizer, the spawn sampling and the simulation
        self.np_random: np.random.Generator = seeding.np_random()[0]

        # per-episode state, created in `reset`
        self.live_aviary: None | Aviary = None
        self.step_count: int = 0
        self.start_pos: FloatArray = np.zeros((self.num_possible_agents, 3))
        self.start_orn: FloatArray = np.zeros((self.num_possible_agents, 3))
        self.current_actions: FloatArray = self.zero_actions()
        self.past_actions: FloatArray = self.zero_actions()

        # per-agent results of the current step, indexed by agent id
        self.rewards: FloatArray = np.zeros((self.num_possible_agents,))
        self.terminations: BoolArray = np.zeros((self.num_possible_agents,), dtype=bool)
        self.truncations: BoolArray = np.zeros((self.num_possible_agents,), dtype=bool)
        self.failures: BoolArray = np.zeros((self.num_possible_agents,), dtype=bool)
        self.infos: list[InfoT] = self.fresh_infos()

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #

    @property
    def aviary(self) -> Aviary:
        """The simulation of the current episode.

        Returns:
            Aviary: the live simulation.

        Raises:
            RuntimeError: if the env has not been reset yet.
        """
        if self.live_aviary is None:
            raise RuntimeError("The env has no simulation yet, call `reset()` first.")
        return self.live_aviary

    def close(self) -> None:
        """Disconnects the simulation, if there is one."""
        if self.live_aviary is not None:
            self.live_aviary.disconnect()
            self.live_aviary = None

    def action_space(self, agent: str) -> spaces.Box:
        """The action space of an agent.

        Args:
            agent (str): the agent name.

        Returns:
            spaces.Box: the action space.
        """
        return self.agent_action_spaces[self.agent_name_mapping[agent]]

    @abstractmethod
    def observation_space(self, agent: str) -> spaces.Space[ObsT]:
        """The observation space of an agent.

        Args:
            agent (str): the agent name.

        Returns:
            spaces.Space[ObsT]: the observation space.
        """
        raise NotImplementedError

    def zero_actions(self) -> FloatArray:
        """A zeroed action buffer for the whole fleet.

        Returns:
            FloatArray: (num_possible_agents, action_dim) zeros, `action_dim`
                being the largest action size of the fleet.
        """
        return np.zeros((self.num_possible_agents, self.action_dim), dtype=np.float64)

    def fresh_infos(self) -> list[InfoT]:
        """A new, default info for every agent.

        Returns:
            list[InfoT]: one info model per agent, indexed by agent id.
        """
        return [self.info_type() for _ in range(self.num_possible_agents)]

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #

    def reset(
        self, seed: None | int = None, options: None | Mapping[str, object] = None
    ) -> tuple[dict[str, ObsT], AgentInfos]:
        """Starts a new episode.

        Args:
            seed (None | int): seed for the env's random generator; ``None``
                keeps drawing from the current generator.
            options (None | Mapping[str, object]): reset options; see
                :meth:`parse_reset_options` for what this env accepts.

        Returns:
            tuple[dict[str, ObsT], AgentInfos]: the first observation and the
                info of every agent, keyed by agent name.
        """
        self.parse_reset_options(options)
        if seed is not None:
            self.np_random = seeding.np_random(seed)[0]

        self.begin_reset()
        self.reset_task()
        self.end_reset()

        return self.observe_agents(), self.dump_infos()

    def begin_reset(self) -> None:
        """The first half of a reset: clears the episode and builds the simulation."""
        self.close()

        self.step_count = 0
        self.agents = self.possible_agents[:]
        self.current_actions = self.zero_actions()
        self.past_actions = self.zero_actions()
        self.clear_results()

        # build the fleet, one vehicle config per agent
        self.start_pos, self.start_orn = self.spawn_poses()
        drones: list[DroneConfig] = []
        for agent_id in range(self.num_possible_agents):
            vehicle = self.sample_drone_config(agent_id).with_pose(
                start_pos=as_vec3(self.start_pos[agent_id]),
                start_orn_euler=as_vec3(self.start_orn[agent_id]),
            )
            vehicle = self.configure_drone(agent_id, vehicle)
            if self.uses_camera(agent_id):
                vehicle = vehicle.replace({"camera": self.config.onboard_camera})
            drones.append(vehicle)

        # one wind for the whole fleet, drawn after every vehicle
        wind = self.sample_wind_config()

        # init the simulation from the config tree
        self.live_aviary = AviaryConfig(
            drones=drones,
            render=self.render_mode == "human",
            world_scale=self.config.world_scale,
            wind=wind,
        ).instantiate(np_random=self.np_random)
        self.post_spawn()

    def end_reset(self) -> None:
        """The second half of a reset: settles the simulation and observes it."""
        # register all new collision bodies
        self.aviary.register_all_new_bodies()

        # set flight mode
        self.aviary.set_mode(self.flight_modes)

        # wait for env to stabilize
        for _ in range(10):
            self.aviary.step()
        self.update_states()

    def parse_reset_options(self, options: None | Mapping[str, object]) -> None:
        """Validates the options given to ``reset``; by default none is declared.

        An undeclared key is ignored, as PettingZoo's API test requires (see
        :func:`parse_known_reset_options`). A family that takes options
        overrides this, parses them into its own model with
        :func:`parse_known_reset_options` and keeps the result for the hooks
        that follow.

        Args:
            options (None | Mapping[str, object]): the options given to
                ``reset``.
        """
        parse_known_reset_options(ResetOptions, options)

    @abstractmethod
    def spawn_poses(self) -> tuple[FloatArray, FloatArray]:
        """Where every vehicle spawns this episode.

        Returns:
            tuple[FloatArray, FloatArray]: the (num_possible_agents, 3)
                positions and the (num_possible_agents, 3) Euler orientations.
        """
        raise NotImplementedError

    def sample_drone_config(self, agent_id: int) -> DroneConfig:
        """The vehicle of one agent: one entry of `vehicle_pool`, sampled if it randomizes.

        Called once per agent, in agent order, so every agent gets an
        independent draw and a seeded reset is deterministic. A pool of one
        entry makes no index draw.

        Args:
            agent_id (int): the agent id; the default ignores it, a mixed
                fleet picks the vehicle by it.

        Returns:
            DroneConfig: the vehicle config, before it is posed.
        """
        index = self.config.draw_pool_index(self.np_random)
        return self.config.sample_pool_entry(index, self.np_random)

    def sample_wind_config(self) -> None | WindFieldConfig:
        """The wind of this episode: a fresh sample if wind-randomizing.

        Called once per reset, after every agent's vehicle is sampled; one
        wind blows on the whole fleet.

        Returns:
            None | WindFieldConfig: `wind_randomizer.sample(self.np_random)`
                when set, else `wind` (``None`` is still air).
        """
        if self.config.wind_randomizer is not None:
            return self.config.wind_randomizer.sample(self.np_random)
        return self.config.wind

    def configure_drone(self, agent_id: int, vehicle: DroneConfig) -> DroneConfig:
        """Adapts the posed vehicle of one agent to the task.

        Args:
            agent_id (int): the agent id.
            vehicle (DroneConfig): the posed vehicle config.

        Returns:
            DroneConfig: the vehicle config to spawn; by default unchanged.
        """
        return vehicle

    def uses_camera(self, agent_id: int) -> bool:
        """Whether the vehicle of an agent carries the onboard camera.

        Args:
            agent_id (int): the agent id.

        Returns:
            bool: by default, no agent does.
        """
        return False

    def post_spawn(self) -> None:
        """Acts on the freshly built simulation, before any task body is added."""

    def reset_task(self) -> None:
        """Spawns the bodies of the task and resets its state."""

    # ------------------------------------------------------------------ #
    # per-agent hooks
    # ------------------------------------------------------------------ #

    def update_states(self) -> None:
        """Updates task state shared by all agents, after each control step."""

    def compute_attitude_by_id(
        self, agent_id: int
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, Vec4]:
        """Returns the base attitude of the vehicle of one agent.

        Args:
            agent_id (int): the agent id.

        Returns:
            tuple[FloatArray, FloatArray, FloatArray, FloatArray, Vec4]:
                ang_vel (3 values), ang_pos (3 values), lin_vel (3 values),
                lin_pos (3 values) and the quaternion (4 values).
        """
        raw_state = self.aviary.state(agent_id)

        # state breakdown
        ang_vel = raw_state[0]
        ang_pos = raw_state[1]
        lin_vel = raw_state[2]
        lin_pos = raw_state[3]

        # quaternion angles
        quaternion: Vec4 = self.aviary.client.getQuaternionFromEuler(ang_pos)

        return ang_vel, ang_pos, lin_vel, lin_pos, quaternion

    def past_action_by_id(self, agent_id: int) -> FloatArray:
        """The previous action of one agent, without the padding of the buffer.

        Args:
            agent_id (int): the agent id.

        Returns:
            FloatArray: the agent's previous action, `action_dims[agent_id]`
                values.
        """
        return self.past_actions[agent_id, : self.action_dims[agent_id]]

    @abstractmethod
    def compute_observation_by_id(self, agent_id: int) -> ObsT:
        """Computes the observation of one agent.

        Args:
            agent_id (int): the agent id.

        Returns:
            ObsT: the observation.
        """
        raise NotImplementedError

    @abstractmethod
    def compute_term_trunc_reward_by_id(
        self, agent_id: int
    ) -> tuple[bool, bool, float]:
        """Computes the termination, truncation and reward of one agent.

        What the agent reports beside these goes into ``self.infos[agent_id]``.
        This hook runs in ``step`` only, never in ``reset``: an info field
        that measures the state is also written in an ``end_reset`` override
        (after ``super().end_reset()``), so that the info ``reset`` returns
        holds its true value, not the default.

        Args:
            agent_id (int): the agent id.

        Returns:
            tuple[bool, bool, float]: termination, truncation, reward.
        """
        raise NotImplementedError

    def mark_failure(self, agent_id: int) -> None:
        """Ends the episode of one agent as a failure: a crash or out of bounds.

        The agent then terminates and its reward for the step is exactly
        :attr:`failure_penalty`; ``step`` applies it last, over the dense
        terms and any bonus of the same step. The caller sets the info flag
        that says which failure it was.

        Args:
            agent_id (int): the agent id.
        """
        self.failures[agent_id] = True
        self.terminations[agent_id] = True

    def step_limit_reached(self) -> bool:
        """Whether the episode has run for its maximum duration.

        ``step`` counts the agent step in progress before it simulates, so the
        `max_steps`-th call to ``step`` truncates every live agent.

        Returns:
            bool: ``True`` once the step count reaches the maximum.
        """
        return self.step_count >= self.max_steps

    def actions_to_setpoints(
        self, actions: FloatArray
    ) -> FloatArray | list[FloatArray]:
        """Maps the agents' actions to the setpoints of the vehicles.

        A family override must keep the per-agent shape: drone ``i`` takes
        a setpoint of the shape its flight mode expects.

        Args:
            actions (FloatArray): (num_possible_agents, action_dim) actions;
                zeros for agents that are done.

        Returns:
            FloatArray | list[FloatArray]: the setpoints; by default drone
                ``i`` gets the first `action_dims[i]` values of its row.
        """
        return [actions[i, :dim] for i, dim in enumerate(self.action_dims)]

    def post_step(self) -> None:
        """Acts after the control steps of one agent step, e.g. render effects."""

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #

    def clear_results(self) -> None:
        """Zeroes the per-agent results, before they are accumulated anew."""
        self.rewards = np.zeros((self.num_possible_agents,))
        self.terminations = np.zeros((self.num_possible_agents,), dtype=bool)
        self.truncations = np.zeros((self.num_possible_agents,), dtype=bool)
        self.failures = np.zeros((self.num_possible_agents,), dtype=bool)
        self.infos = self.fresh_infos()

    def accumulate_results(self) -> None:
        """Adds the current results of every live agent to those of the step."""
        for agent in self.agents:
            agent_id = self.agent_name_mapping[agent]
            term, trunc, reward = self.compute_term_trunc_reward_by_id(agent_id)
            self.terminations[agent_id] |= term
            self.truncations[agent_id] |= trunc
            self.rewards[agent_id] += reward

    def observe_agents(self) -> dict[str, ObsT]:
        """Observes every live agent.

        Returns:
            dict[str, ObsT]: the observations, keyed by agent name.
        """
        return {
            agent: self.compute_observation_by_id(self.agent_name_mapping[agent])
            for agent in self.agents
        }

    def dump_infos(self) -> AgentInfos:
        """Dumps the info of every live agent to the dicts that the API returns.

        Returns:
            AgentInfos: the infos, keyed by agent name.
        """
        return {
            agent: self.infos[self.agent_name_mapping[agent]].to_info()
            for agent in self.agents
        }

    def step(
        self, actions: dict[str, FloatArray]
    ) -> tuple[
        dict[str, ObsT],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        AgentInfos,
    ]:
        """Steps the environment.

        Args:
            actions (dict[str, FloatArray]): the action of every live agent,
                keyed by agent name; actions of agents that are done are
                ignored.

        Returns:
            tuple[dict[str, ObsT], dict[str, float], dict[str, bool], dict[str, bool], AgentInfos]:
                observations, rewards, terminations, truncations and infos of
                every agent that was live at the start of the step, keyed by
                agent name.
        """
        # copy over the past actions
        self.past_actions = self.current_actions.copy()

        # set the new actions and send to aviary; agents that are done get zeros
        self.current_actions = self.zero_actions()
        for agent, action in actions.items():
            if agent in self.agents:
                agent_id = self.agent_name_mapping[agent]
                self.current_actions[agent_id, : self.action_dims[agent_id]] = action
        self.aviary.set_all_setpoints(self.actions_to_setpoints(self.current_actions))

        # count this agent step before simulating it, for the step limit
        self.step_count += 1

        # step enough times for one RL step
        self.clear_results()
        for _ in range(self.env_step_ratio):
            self.aviary.step()
            self.update_states()
            if self.results_per_substep:
                self.accumulate_results()
        if not self.results_per_substep:
            self.accumulate_results()

        # a failure ends the agent's step at exactly the failure penalty
        self.rewards[self.failures] = self.failure_penalty

        # the one place where per-agent results become dicts keyed by agent name
        agent_ids = [(agent, self.agent_name_mapping[agent]) for agent in self.agents]
        observations = self.observe_agents()
        rewards = {agent: float(self.rewards[i]) for agent, i in agent_ids}
        terminations = {agent: bool(self.terminations[i]) for agent, i in agent_ids}
        truncations = {agent: bool(self.truncations[i]) for agent, i in agent_ids}
        infos = self.dump_infos()

        # cull dead agents for the next round
        self.agents = [
            agent
            for agent in self.agents
            if not (terminations[agent] or truncations[agent])
        ]
        self.post_step()

        return observations, rewards, terminations, truncations, infos
