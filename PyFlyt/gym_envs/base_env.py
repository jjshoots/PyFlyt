"""The common ancestor of every PyFlyt Gymnasium environment.

:class:`PyFlytBaseEnv` owns what the vehicle families share: building the
simulation from the config tree, the ``reset`` and ``step`` skeletons, the
end-of-episode bookkeeping and rendering. A family base (QuadX, Fixedwing,
Rocket) adds its spaces and its base termination rules; a task env adds its
observation and its reward. Each layer does so by overriding hooks, never by
copying the skeleton.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Generic, TypeVar

import gymnasium
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from PyFlyt.base.types import FloatArray, Vec3, Vec4
from PyFlyt.core.simulation import Aviary, AviaryConfig, ObstacleSpec
from PyFlyt.core.utils.compile_helpers import check_numpy
from PyFlyt.core.vehicles import DroneConfig
from PyFlyt.core.wind import WindFieldConfig
from PyFlyt.gym_envs.env_config import FAILURE_PENALTY, EnvConfig, RenderMode
from PyFlyt.gym_envs.env_payloads import (
    EnvInfo,
    InfoValue,
    ResetOptions,
    parse_reset_options,
)

ObsT = TypeVar("ObsT")
ConfigT = TypeVar("ConfigT", bound=EnvConfig[DroneConfig])
InfoT = TypeVar("InfoT", bound=EnvInfo)

Matrix = tuple[float, ...]
"""A flattened (4, 4) view or projection matrix, as PyBullet exchanges them."""


class PyFlytBaseEnv(
    gymnasium.Env[ObsT, FloatArray], ABC, Generic[ObsT, ConfigT, InfoT]
):
    """Base of all PyFlyt Gymnasium environments: one vehicle, one task.

    Hooks, in the order a ``reset`` calls them: :meth:`parse_reset_options`,
    :meth:`spawn_pose`, :meth:`draw_pool_index`, :meth:`sample_drone_config`,
    :meth:`sample_wind_config`, :meth:`scene_obstacles`, :meth:`post_spawn`,
    :meth:`reset_task`, then :meth:`compute_state`. On every control step
    of a ``step``: :meth:`compute_state` and
    :meth:`compute_term_trunc_reward`; :meth:`post_step` closes it.

    The hooks that return config (:meth:`spawn_pose` to
    :meth:`scene_obstacles`) only return their value: they write no task
    attribute and no info field. A task sets its episode state in
    :meth:`reset_task`, where it can read the built simulation and
    `pool_index`.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    """Render modes and frame rate; an instance sets `render_fps` to its `agent_hz`."""

    step_reward: float = -0.1
    """The reward every agent step starts from, before the task adds to it."""

    failure_penalty: float = FAILURE_PENALTY
    """The reward of a step that ends in a failure (see :meth:`mark_failure`):
    it replaces every other term of that step, bonuses included."""

    def __init__(
        self,
        config: ConfigT,
        render_mode: None | RenderMode,
        info_type: type[InfoT],
        action_space: spaces.Box,
        auxiliary_dim: int,
        flight_mode: int,
    ) -> None:
        """Stores the config and builds the spaces shared by every task.

        Args:
            config (ConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[InfoT]): the info model this env reports.
            action_space (spaces.Box): the action space of the vehicle family.
            auxiliary_dim (int): size of the vehicle's auxiliary state.
            flight_mode (int): the flight mode the vehicle is set to after
                every reset.
        """
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Invalid render mode {render_mode}, only {self.metadata['render_modes']} allowed."
            )
        self.config: ConfigT = config
        self.render_mode = render_mode
        # frames come once per agent step, so the frame rate is the agent rate
        self.metadata = {**type(self).metadata, "render_fps": config.agent_hz}
        self.info_type = info_type

        # spaces: the task env sets `observation_space` from these
        self.action_space = action_space
        self.action_dim: int = action_space.shape[0]
        self.attitude_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(config.attitude_dim,), dtype=np.float64
        )
        self.auxiliary_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(auxiliary_dim,), dtype=np.float64
        )
        # the whole implicit state space = attitude + previous action + auxiliary information
        self.combined_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(config.attitude_dim + self.action_dim + auxiliary_dim,),
            dtype=np.float64,
        )

        # constants
        self.flight_mode: int = flight_mode
        self.max_steps: int = config.max_steps
        self.env_step_ratio: int = config.env_step_ratio
        self.observe_quaternion: bool = config.angle_representation == "quaternion"

        # per-episode state, created in `reset`
        self.live_aviary: None | Aviary = None
        self.step_count: int = 0
        self.termination: bool = False
        self.truncation: bool = False
        self.failure: bool = False
        self.reward: float = 0.0
        self.action: FloatArray = np.zeros((self.action_dim,))
        self.info: InfoT = info_type()
        self.pool_index: int = 0
        self.state: ObsT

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

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #

    def reset(
        self, *, seed: None | int = None, options: None | Mapping[str, object] = None
    ) -> tuple[ObsT, dict[str, InfoValue]]:
        """Starts a new episode.

        Args:
            seed (None | int): seed for the env's random generator.
            options (None | Mapping[str, object]): reset options; see
                :meth:`parse_reset_options` for what this env accepts.

        Returns:
            tuple[ObsT, dict[str, InfoValue]]: the first observation and info.
        """
        super().reset(seed=seed)
        self.begin_reset(options)
        self.reset_task()
        self.end_reset()

        return self.state, self.info.to_info()

    def begin_reset(self, options: None | Mapping[str, object]) -> None:
        """The first half of a reset: clears the episode and builds the simulation.

        Args:
            options (None | Mapping[str, object]): the options given to
                ``reset``.
        """
        self.parse_reset_options(options)
        self.close()

        self.step_count = 0
        self.termination = False
        self.truncation = False
        self.failure = False
        self.reward = 0.0
        self.action = np.zeros((self.action_dim,))
        self.info = self.info_type()

        # place the vehicle, and mount a camera when rendering or observing images
        start_pos, start_orn = self.spawn_pose()
        self.pool_index = self.draw_pool_index()
        vehicle = self.sample_drone_config().with_pose(
            start_pos=start_pos, start_orn_euler=start_orn
        )
        if self.uses_camera():
            vehicle = vehicle.replace({"camera": self.config.onboard_camera})

        # the wind and the static obstacles, drawn after the vehicle
        wind = self.sample_wind_config()
        obstacles = self.scene_obstacles()

        # init the simulation from the config tree
        self.live_aviary = AviaryConfig(
            drones=[vehicle],
            render=self.render_mode == "human",
            world_scale=self.config.world_scale,
            wind=wind,
            obstacles=obstacles,
        ).instantiate(np_random=self.np_random)
        self.post_spawn()

        if self.render_mode == "human":
            self.camera_parameters = self.aviary.client.getDebugVisualizerCamera()

    def end_reset(self) -> None:
        """The second half of a reset: settles the simulation and observes it."""
        # register all new collision bodies
        self.aviary.register_all_new_bodies()

        # set flight mode
        self.aviary.set_mode(self.flight_mode)

        # wait for env to stabilize
        for _ in range(10):
            self.aviary.step()

        self.compute_state()

    def parse_reset_options(self, options: None | Mapping[str, object]) -> None:
        """Validates the options given to ``reset``; by default none is accepted.

        A family that takes options overrides this, parses them into its own
        model with :func:`~PyFlyt.gym_envs.env_payloads.parse_reset_options`
        and keeps the result for the hooks that follow.

        Args:
            options (None | Mapping[str, object]): the options given to
                ``reset``.
        """
        parse_reset_options(ResetOptions, options)

    def spawn_pose(self) -> tuple[Vec3, Vec3]:
        """Where the vehicle spawns this episode.

        Returns:
            tuple[Vec3, Vec3]: the position and the Euler orientation.
        """
        return self.config.start_pos, self.config.start_orn

    def draw_pool_index(self) -> int:
        """The index of the `vehicle_pool` entry that flies this episode.

        The base keeps the result as `pool_index`. A pool of one entry makes
        no draw; a larger pool draws one index from the env's generator.

        Returns:
            int: an index of `vehicle_pool`.
        """
        return self.config.draw_pool_index(self.np_random)

    def sample_drone_config(self) -> DroneConfig:
        """The vehicle of this episode: the `pool_index` entry, sampled if it randomizes.

        Returns:
            DroneConfig: the vehicle config, before it is posed.
        """
        return self.config.sample_pool_entry(self.pool_index, self.np_random)

    def sample_wind_config(self) -> None | WindFieldConfig:
        """The wind of this episode: a fresh sample if wind-randomizing.

        Called once per reset, after :meth:`sample_drone_config`, so a wind
        draw comes after the vehicle draw.

        Returns:
            None | WindFieldConfig: `wind_randomizer.sample(self.np_random)`
                when set, else `wind` (``None`` is still air).
        """
        if self.config.wind_randomizer is not None:
            return self.config.wind_randomizer.sample(self.np_random)
        return self.config.wind

    def scene_obstacles(self) -> tuple[ObstacleSpec, ...]:
        """The static obstacles of this episode, sampled from the env's generator.

        Called once per reset, after :meth:`sample_wind_config`. The obstacles
        spawn after the vehicle, so the vehicle keeps body id 1.

        Returns:
            tuple[ObstacleSpec, ...]: by default, none.
        """
        return ()

    def uses_camera(self) -> bool:
        """Whether the vehicle carries its onboard camera this episode.

        Returns:
            bool: by default, only when rendering.
        """
        return self.render_mode is not None

    def post_spawn(self) -> None:
        """Acts on the freshly built simulation, before any task body is added."""

    def reset_task(self) -> None:
        """Spawns the bodies of the task and resets its state."""

    # ------------------------------------------------------------------ #
    # observation
    # ------------------------------------------------------------------ #

    @abstractmethod
    def compute_state(self) -> None:
        """Computes the observation of the current timestep into ``self.state``.

        This is the one task hook that also runs at the end of ``reset``, so
        an info field that measures the state (a distance, an error) is set
        here: then the info that ``reset`` returns holds its true value, not
        the default.
        """
        raise NotImplementedError

    def compute_auxiliary(self) -> FloatArray:
        """Returns the auxiliary state of the vehicle.

        Returns:
            FloatArray: the auxiliary state.
        """
        return self.aviary.aux_state(0)

    def compute_attitude(
        self,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, Vec4]:
        """Returns the base attitude of the vehicle.

        Returns:
            tuple[FloatArray, FloatArray, FloatArray, FloatArray, Vec4]:
                ang_vel (3 values), ang_pos (3 values), lin_vel (3 values),
                lin_pos (3 values) and the quaternion (4 values).
        """
        raw_state = self.aviary.state(0)

        # state breakdown
        ang_vel = raw_state[0]
        ang_pos = raw_state[1]
        lin_vel = raw_state[2]
        lin_pos = raw_state[3]

        # quaternion angles
        quaternion: Vec4 = self.aviary.client.getQuaternionFromEuler(ang_pos)

        return ang_vel, ang_pos, lin_vel, lin_pos, quaternion

    def attitude_observation(
        self,
        ang_vel: FloatArray,
        ang_pos: FloatArray,
        lin_vel: FloatArray,
        lin_pos: FloatArray,
        quaternion: Vec4,
        aux_state: FloatArray,
    ) -> FloatArray:
        """Builds the part of the observation that every task shares.

        Args:
            ang_vel (FloatArray): (3,) angular velocity.
            ang_pos (FloatArray): (3,) Euler angles.
            lin_vel (FloatArray): (3,) linear velocity.
            lin_pos (FloatArray): (3,) position.
            quaternion (Vec4): the orientation as a quaternion.
            aux_state (FloatArray): the auxiliary state of the vehicle.

        Returns:
            FloatArray: ang_vel, the orientation in the configured angle
                representation, lin_vel, lin_pos, the previous action and
                aux_state, concatenated; matches ``combined_space``.
        """
        return np.concatenate(
            [
                ang_vel,
                quaternion if self.observe_quaternion else ang_pos,
                lin_vel,
                lin_pos,
                self.action,
                aux_state,
            ],
            axis=-1,
        )

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #

    @abstractmethod
    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep.

        It runs after each control step of ``step``, never in ``reset``: an
        info field set only here keeps its default in the info that ``reset``
        returns. Set a measured info field in :meth:`compute_state` instead.
        """
        raise NotImplementedError

    def mark_failure(self) -> None:
        """Ends the episode as a failure: a crash, out of bounds, or another task failure.

        The step then terminates and its reward is exactly
        :attr:`failure_penalty`; ``step`` applies it last, over the dense
        terms and any bonus of the same step. The caller sets the info flag
        that says which failure it was.
        """
        self.failure = True
        self.termination = True

    def compute_step_limit(self) -> None:
        """Truncates the episode once it has run for its maximum duration.

        ``step`` counts the agent step in progress before it simulates, so the
        `max_steps`-th call to ``step`` returns ``truncated=True``.
        """
        if self.step_count >= self.max_steps:
            self.truncation |= True

    def action_to_setpoint(self, action: FloatArray) -> FloatArray:
        """Maps the agent's action to the setpoint of the vehicle.

        Args:
            action (FloatArray): the action given to ``step``.

        Returns:
            FloatArray: the setpoint; by default the action itself.
        """
        return action

    def post_step(self) -> None:
        """Acts after the control steps of one agent step, e.g. render effects."""

    def step(
        self, action: FloatArray
    ) -> tuple[ObsT, float, bool, bool, dict[str, InfoValue]]:
        """Steps the environment.

        Args:
            action (FloatArray): the action.

        Returns:
            tuple[ObsT, float, bool, bool, dict[str, InfoValue]]: state,
                reward, termination, truncation, info.
        """
        self.action = action.copy()

        # count this agent step before simulating it, for the step limit
        self.step_count += 1

        # reset the reward and set the action
        self.reward = self.step_reward
        self.aviary.set_setpoint(0, self.action_to_setpoint(action))

        # step through env, the internal env updates a few steps before the outer env
        for _ in range(self.env_step_ratio):
            # if we've already ended, don't continue
            if self.termination or self.truncation:
                break

            self.aviary.step()

            # compute state and done
            self.compute_state()
            self.compute_term_trunc_reward()

        # a failure ends the step at exactly the failure penalty
        if self.failure:
            self.reward = self.failure_penalty

        self.post_step()

        return (
            self.state,
            self.reward,
            self.termination,
            self.truncation,
            self.info.to_info(),
        )

    # ------------------------------------------------------------------ #
    # render
    # ------------------------------------------------------------------ #

    def render_matrices(self) -> tuple[Matrix, Matrix]:
        """The view and projection matrices a frame is rendered with.

        Returns:
            tuple[Matrix, Matrix]: by default, those of the onboard camera.
        """
        # the onboard camera is always mounted when a render mode is set
        camera = self.aviary.drones[0].camera
        if camera is None:
            raise RuntimeError("The vehicle has no camera to render from.")
        return camera.view_mat, camera.proj_mat

    def render(self) -> npt.NDArray[np.uint8]:
        """Renders one frame.

        Returns:
            npt.NDArray[np.uint8]: a (height, width, 3) RGB image.
        """
        check_numpy()
        if self.render_mode is None:
            raise ValueError(
                "Please set `render_mode='human'` or `render_mode='rgb_array'` in init to use this function."
            )

        height, width = self.config.render_resolution
        view_matrix, projection_matrix = self.render_matrices()
        _, _, rgba_img, _, _ = self.aviary.client.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
        )

        rgba = np.asarray(rgba_img, dtype=np.uint8).reshape(height, width, 4)
        return rgba[..., :3]
