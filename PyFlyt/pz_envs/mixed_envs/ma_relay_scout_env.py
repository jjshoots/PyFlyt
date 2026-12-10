"""Multi-agent relay-scout task: an airship relay and quadrotor scouts.

Quadrotor scouts score ground targets, but only while they are inside the link
range of an airship relay; the relay must fly the team's link bubble to the
targets while the scouts stay inside it.
"""

from __future__ import annotations

import math
import os

import numpy as np
from gymnasium import spaces
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.types import (
    FloatArray,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    StrictInt,
)
from PyFlyt.core.vehicles import (
    AirshipConfig,
    DroneConfig,
    MultirotorConfig,
    SetpointBounds,
)
from PyFlyt.core.vehicles.presets import AIRSHIP_DEFAULT, QUADX_CF2X
from PyFlyt.gym_envs.airship_envs.airship_base_env import airship_action_bounds
from PyFlyt.gym_envs.env_config import (
    AngleRepresentation,
    check_flight_mode_supported,
    checked_env_config,
)
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo
from PyFlyt.gym_envs.quadx_envs.quadx_base_env import (
    quadx_action_bounds,
    quadx_action_space,
)
from PyFlyt.pz_envs.ma_base_env import MAEnvConfig, MAPyFlytBaseEnv, MARenderMode

RELAY_ID: int = 0
"""Agent id of the relay; the scouts are ids 1 .. num_scouts."""

_RELAY_FLIGHT_MODE: int = 0  # the airship's [forward, yaw, climb] mode
_MIN_SCOUT_SPACING: float = 0.5  # m between neighbouring scouts at spawn


class RelayScoutEnvInfo(AircraftEnvInfo):
    """Info of one agent of the relay-scout task.

    Attributes:
        out_of_bounds (StrictBool): the vehicle of the agent left the flight
            dome.
        env_complete (StrictBool): every target is scored.
        collision (StrictBool): the vehicle of the agent touched a body.
        team_lost (StrictBool): the agent ends because the relay, or every
            scout, failed; not set on the agent that failed.
        num_targets_reached (NonNegativeInt): targets the team has scored so
            far.
        num_linked_scouts (NonNegativeInt): live scouts within `link_range` of
            the relay at the end of the agent step.
    """

    team_lost: StrictBool = False
    num_targets_reached: NonNegativeInt = 0
    num_linked_scouts: NonNegativeInt = 0


class MARelayScoutEnvConfig(MAEnvConfig[MultirotorConfig]):
    """Config of the multi-agent relay-scout task.

    Agent ``uav_0`` flies the airship relay; agents ``uav_1`` to
    ``uav_<num_scouts>`` fly the scouts.

    Attributes:
        drone_config (MultirotorConfig): the vehicle of every scout; defaults
            to the CrazyFlie quad-X (`QUADX_CF2X`).
        randomizer (None | Randomizer[MultirotorConfig]): optional domain
            randomizer. When set, a new scout vehicle is sampled from it for
            every scout on every reset; the relay is never sampled.
        relay_config (AirshipConfig): the vehicle of the relay; a
            two-thruster airship at the default pose, with the `control_hz`
            of the scouts.
        num_scouts (PositiveInt): number of scout agents.
        flight_mode (StrictInt): the flight mode of every scout.
        max_setpoint_velocity (PositiveFloat): the bound of a scout
            linear-velocity action, m/s.
        flight_dome_size (PositiveFloat): radius of the allowed flight area
            around the origin, m.
        max_duration_seconds (PositiveFloat): simulated time after which an
            episode is truncated, s.
        angle_representation (AngleRepresentation): whether the observation
            carries the orientation as Euler angles or as a quaternion.
        agent_hz (PositiveInt): rate of the agent to environment interaction;
            must roundly divide the vehicles' `control_hz`.
        world_scale (PositiveFloat): scaling factor for the ground plane.
        camera (CameraConfig): the onboard camera; no agent of this task
            carries one.
        wind (None | AnyWindFieldConfig): the wind field of every episode;
            ``None`` is still air.
        wind_randomizer (None | Randomizer[AnyWindFieldConfig]): when set, a
            new wind is sampled from it on every reset. Set at most one of
            `wind` and `wind_randomizer`.
        sparse_reward (StrictBool): ``True`` gives only the score bonus and the
            failure penalty, without the potential term.
        num_targets (PositiveInt): targets per episode.
        target_min_radius (NonNegativeFloat): inner radius of the target ring,
            m.
        target_max_radius (PositiveFloat): outer radius of the target ring, m.
        target_height (PositiveFloat): height of every target, m.
        target_tolerance (PositiveFloat): distance from a target at which a
            linked scout scores it, m.
        link_range (PositiveFloat): 3D distance from the relay inside which a
            scout is linked, m.
        relay_spawn_height (PositiveFloat): start height of the relay above
            the origin, m.
        scout_spawn_radius (PositiveFloat): radius of the scouts' start circle
            around the origin, m.
        scout_spawn_height (PositiveFloat): start height of the scouts, m.
    """

    drone_config: MultirotorConfig = QUADX_CF2X
    relay_config: AirshipConfig = AIRSHIP_DEFAULT
    num_scouts: PositiveInt = 2
    flight_mode: StrictInt = 4
    max_setpoint_velocity: PositiveFloat = 2.0
    flight_dome_size: PositiveFloat = 25.0
    max_duration_seconds: PositiveFloat = 60.0
    angle_representation: AngleRepresentation = "quaternion"
    agent_hz: PositiveInt = 30
    sparse_reward: StrictBool = False
    num_targets: PositiveInt = 4
    target_min_radius: NonNegativeFloat = 5.0
    target_max_radius: PositiveFloat = 15.0
    target_height: PositiveFloat = 1.5
    target_tolerance: PositiveFloat = 0.5
    link_range: PositiveFloat = 8.0
    relay_spawn_height: PositiveFloat = 4.0
    scout_spawn_radius: PositiveFloat = 1.5
    scout_spawn_height: PositiveFloat = 1.5

    @model_validator(mode="after")
    def _check_flight_mode_supported(self) -> Self:
        """Rejects a scout `flight_mode` that the scout vehicle does not implement.

        Returns:
            Self: the validated config.
        """
        check_flight_mode_supported(self.vehicle, self.flight_mode)
        return self

    @model_validator(mode="after")
    def _check_action_bounds_finite(self) -> Self:
        """Rejects a config whose scout action space would have an infinite bound.

        Returns:
            Self: the validated config.
        """
        _ = self.action_bounds
        return self

    @model_validator(mode="after")
    def _check_relay_pose_unset(self) -> Self:
        """Rejects a spawn pose on the relay, which the env sets.

        Returns:
            Self: the validated config.
        """
        fields = AirshipConfig.model_fields
        poses = (
            ("start_pos", self.relay_config.start_pos),
            ("start_orn_euler", self.relay_config.start_orn_euler),
        )
        for name, value in poses:
            if value != fields[name].default:
                raise ValueError(
                    f"`relay_config.{name}` must be left at its default: the env "
                    "sets the spawn pose of every vehicle. Set "
                    "`relay_spawn_height` instead."
                )
        return self

    @model_validator(mode="after")
    def _check_relay_has_two_thrusters(self) -> Self:
        """Rejects a relay that is not the two-thruster airship.

        Returns:
            Self: the validated config.
        """
        num_thrusters = len(self.relay_config.thrusters.rotors)
        if num_thrusters != 2:
            raise ValueError(
                f"`relay_config.thrusters` must hold 2 thrusters, got "
                f"{num_thrusters}: flight mode 0 and the 6-value auxiliary state "
                "need the two-thruster airship."
            )
        return self

    @model_validator(mode="after")
    def _check_relay_control_hz_matches_scouts(self) -> Self:
        """Rejects a relay whose control rate differs from that of the scouts.

        Returns:
            Self: the validated config.
        """
        if self.relay_config.control_hz != self.vehicle.control_hz:
            raise ValueError(
                f"`relay_config.control_hz` ({self.relay_config.control_hz}) "
                f"must equal the scouts' `control_hz` ({self.vehicle.control_hz}): "
                "one aviary step serves both vehicles, and `env_step_ratio` "
                "comes from the scouts."
            )
        return self

    @model_validator(mode="after")
    def _check_target_radii_ordered(self) -> Self:
        """Rejects an inner target radius above the outer one.

        Returns:
            Self: the validated config.
        """
        if self.target_min_radius > self.target_max_radius:
            raise ValueError(
                f"`target_min_radius` ({self.target_min_radius}) must not be "
                f"more than `target_max_radius` ({self.target_max_radius})."
            )
        return self

    @model_validator(mode="after")
    def _check_layout_inside_dome(self) -> Self:
        """Rejects targets or a relay spawn outside the flight dome.

        Returns:
            Self: the validated config.
        """
        for name, value in (
            ("target_max_radius", self.target_max_radius),
            ("relay_spawn_height", self.relay_spawn_height),
        ):
            if value >= self.flight_dome_size:
                raise ValueError(
                    f"`{name}` ({value}) must be less than `flight_dome_size` "
                    f"({self.flight_dome_size})."
                )
        return self

    @model_validator(mode="after")
    def _check_scouts_spawn_apart(self) -> Self:
        """Rejects a scout start circle on which neighbouring scouts overlap.

        Returns:
            Self: the validated config.
        """
        if self.num_scouts >= 2:
            spacing = (
                2.0 * self.scout_spawn_radius * math.sin(math.pi / self.num_scouts)
            )
            if spacing < _MIN_SCOUT_SPACING:
                raise ValueError(
                    f"`scout_spawn_radius` ({self.scout_spawn_radius}) puts "
                    f"neighbouring scouts {spacing:.2f} m apart for "
                    f"`num_scouts` ({self.num_scouts}); they need at least "
                    f"{_MIN_SCOUT_SPACING} m."
                )
        return self

    @property
    def num_agents(self) -> int:
        """Number of agents, and of vehicles, in the env.

        Returns:
            int: the relay plus `num_scouts`.
        """
        return 1 + self.num_scouts

    @property
    def num_rotors(self) -> int:
        """Number of rotors of the scout vehicle.

        Returns:
            int: the length of `vehicle.rotors.rotors`.
        """
        return len(self.vehicle.rotors.rotors)

    @property
    def relay_auxiliary_dim(self) -> int:
        """Size of the relay's auxiliary state in the observation.

        Returns:
            int: one throttle per thruster, then 2 axis states per gimbal.
        """
        return len(self.relay_config.thrusters.rotors) + 2 * len(
            self.relay_config.gimbal.gimbals
        )

    @property
    def action_bounds(self) -> SetpointBounds:
        """The bounds of a scout action in the configured flight mode.

        Returns:
            SetpointBounds: see
                :func:`~PyFlyt.gym_envs.quadx_envs.quadx_base_env.quadx_action_bounds`.
        """
        return quadx_action_bounds(
            self.flight_mode,
            self.flight_dome_size,
            self.max_setpoint_velocity,
            self.vehicle.mode_controllers,
            self.num_rotors,
        )

    def instantiate(self, render_mode: None | MARenderMode = None) -> MARelayScoutEnv:
        """Instantiates the env.

        Args:
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.

        Returns:
            MARelayScoutEnv: the env.
        """
        return MARelayScoutEnv(self, render_mode)


class MARelayScoutEnv(
    MAPyFlytBaseEnv[FloatArray, MARelayScoutEnvConfig, RelayScoutEnvInfo]
):
    """An airship relay and quadrotor scouts score targets as one team.

    Agent ``uav_0`` flies the relay in airship flight mode 0
    (``[forward, yaw, climb]``, each in [-1, 1]); the other agents fly the
    scouts in `flight_mode`. A scout scores a target when it comes within
    `target_tolerance` of it while it is within `link_range` of the relay.
    Every live agent gets the same team reward.
    """

    metadata = {"render_modes": ["human"], "name": "ma_relay_scout_v0"}

    visit_bonus: float = 100.0
    """The team reward for each target scored, given to every live agent."""

    def __init__(
        self,
        config: None | MARelayScoutEnvConfig = None,
        render_mode: None | MARenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | MARelayScoutEnvConfig): the config describing this
                env; ``None`` is the default config.
            render_mode (None | MARenderMode): ``"human"`` to render, or
                ``None`` to not render.
        """
        config = checked_env_config(config, MARelayScoutEnvConfig)
        num_scouts = config.num_scouts
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=RelayScoutEnvInfo,
            action_spaces=[
                quadx_action_space(
                    airship_action_bounds(
                        _RELAY_FLIGHT_MODE,
                        len(config.relay_config.thrusters.rotors),
                        config.relay_config.mode_controllers,
                    )
                )
            ]
            + [quadx_action_space(config.action_bounds)] * num_scouts,
            auxiliary_dims=[config.relay_auxiliary_dim]
            + [config.num_rotors] * num_scouts,
            flight_modes=[_RELAY_FLIGHT_MODE] + [config.flight_mode] * num_scouts,
        )
        self.scout_ids: list[int] = list(range(1, 1 + num_scouts))

        # observation spaces: the combined state, then the task parts
        num_targets = config.num_targets
        relay_dim = self.combined_spaces[RELAY_ID].shape[0] + 5 * num_scouts
        scout_dim = self.combined_spaces[1].shape[0] + 3 + 3 + 1 + 4 * (num_scouts - 1)
        self.relay_observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(relay_dim + 4 * num_targets,),
            dtype=np.float64,
        )
        self.scout_observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(scout_dim + 4 * num_targets,),
            dtype=np.float64,
        )

        file_dir = os.path.dirname(os.path.realpath(__file__))
        self.target_urdf_path: str = os.path.join(file_dir, "../../models/target.urdf")

    def observation_space(self, agent: str) -> spaces.Box:
        """The observation space of an agent: one for the relay, one for scouts.

        Args:
            agent (str): the agent name.

        Returns:
            spaces.Box: the observation space.
        """
        if self.agent_name_mapping[agent] == RELAY_ID:
            return self.relay_observation_space
        return self.scout_observation_space

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #

    def spawn_poses(self) -> tuple[FloatArray, FloatArray]:
        """The relay above the origin, the scouts on a circle around it.

        Returns:
            tuple[FloatArray, FloatArray]: the (num_agents, 3) positions and
                the (num_agents, 3) Euler orientations, all zero.
        """
        cfg = self.config
        start_pos = np.zeros((self.num_possible_agents, 3), dtype=np.float64)
        start_pos[RELAY_ID] = (0.0, 0.0, cfg.relay_spawn_height)
        for k, scout_id in enumerate(self.scout_ids):
            angle = 2.0 * math.pi * k / cfg.num_scouts
            start_pos[scout_id] = (
                cfg.scout_spawn_radius * math.cos(angle),
                cfg.scout_spawn_radius * math.sin(angle),
                cfg.scout_spawn_height,
            )
        start_orn = np.zeros((self.num_possible_agents, 3), dtype=np.float64)
        return start_pos, start_orn

    def sample_drone_config(self, agent_id: int) -> DroneConfig:
        """The relay airship for the relay, a scout vehicle for every scout.

        Args:
            agent_id (int): the agent id.

        Returns:
            DroneConfig: `relay_config` for the relay; for a scout, a sample of
                the randomizer if set, else `drone_config`.
        """
        if agent_id == RELAY_ID:
            return self.config.relay_config
        return super().sample_drone_config(agent_id)

    def post_spawn(self) -> None:
        """Pulls the debug camera back to where the team is in view."""
        if self.render_mode == "human":
            self.aviary.client.resetDebugVisualizerCamera(
                cameraDistance=20,
                cameraYaw=30,
                cameraPitch=-35,
                cameraTargetPosition=[0, 0, 2],
            )

    def reset_task(self) -> None:
        """Draws the targets of the episode and clears the task state."""
        cfg = self.config
        angles = self.np_random.uniform(0.0, 2.0 * math.pi, cfg.num_targets)
        radii = self.np_random.uniform(
            cfg.target_min_radius, cfg.target_max_radius, cfg.num_targets
        )
        self.targets: FloatArray = np.stack(
            [
                radii * np.cos(angles),
                radii * np.sin(angles),
                np.full(cfg.num_targets, cfg.target_height),
            ],
            axis=1,
        )
        self.visited = np.zeros(cfg.num_targets, dtype=bool)
        self.linked = np.zeros(self.num_possible_agents, dtype=bool)

        if self.render_mode == "human":
            for target in self.targets:
                self.aviary.client.loadURDF(
                    self.target_urdf_path,
                    basePosition=target,
                    useFixedBase=True,
                    globalScaling=cfg.target_tolerance / 4.0,
                )

        self._clear_step_events()
        self.potential_prev: float = 0.0

    def end_reset(self) -> None:
        """Settles the simulation, then drops what the settling steps recorded.

        A target scored during the settling steps would otherwise stay scored
        with no bonus. `linked` is kept: it is the current link state, which
        the first observation reports.
        """
        super().end_reset()
        self.visited[:] = False
        self._clear_step_events()
        self.potential_prev = self.team_potential()
        num_linked = int(self.linked.sum())
        for info in self.infos:
            info.num_linked_scouts = num_linked

    # ------------------------------------------------------------------ #
    # task state
    # ------------------------------------------------------------------ #

    def _clear_step_events(self) -> None:
        """Zeroes the events accumulated over the simulation steps of one agent step."""
        self.step_collided = np.zeros(self.num_possible_agents, dtype=bool)
        self.step_out_of_bounds = np.zeros(self.num_possible_agents, dtype=bool)
        self.step_new_visits: int = 0

    def live_scout_ids(self) -> list[int]:
        """The ids of the scouts that were live at the start of the agent step.

        Returns:
            list[int]: the ids, in order.
        """
        return [j for j in self.scout_ids if self.possible_agents[j] in self.agents]

    def update_states(self) -> None:
        """Accumulates contacts, dome exits, links and scores after each simulation step."""
        cfg = self.config
        for agent in self.agents:
            agent_id = self.agent_name_mapping[agent]
            drone = self.aviary.drones[agent_id]
            if np.any(self.aviary.contact_array[drone.Id]):
                self.step_collided[agent_id] = True
            if np.linalg.norm(self.aviary.state(agent_id)[-1]) > cfg.flight_dome_size:
                self.step_out_of_bounds[agent_id] = True

        # the link state is overwritten every call; it is state, not an event
        relay_pos = self.aviary.state(RELAY_ID)[-1]
        self.linked[:] = False
        for scout_id in self.live_scout_ids():
            scout_pos = self.aviary.state(scout_id)[-1]
            if np.linalg.norm(scout_pos - relay_pos) > cfg.link_range:
                continue
            self.linked[scout_id] = True
            reached = (
                np.linalg.norm(self.targets - scout_pos, axis=1) <= cfg.target_tolerance
            )
            new = reached & ~self.visited
            self.step_new_visits += int(new.sum())
            self.visited |= new

    def team_potential(self) -> float:
        """The potential of the team: minus the distance it still has to cover.

        Over the live scouts: minus, for every unscored target, the distance
        to its nearest scout, and minus, for every scout, how far it is
        outside `link_range` of the relay.

        Returns:
            float: the potential, at most 0; ``0.0`` when every target is
                scored or no scout is live.
        """
        scouts = self.live_scout_ids()
        if not scouts or self.visited.all():
            return 0.0
        relay_pos = self.aviary.state(RELAY_ID)[-1]
        scout_pos = np.stack([self.aviary.state(j)[-1] for j in scouts])
        open_targets = self.targets[~self.visited]
        distances = np.linalg.norm(
            open_targets[:, None, :] - scout_pos[None, :, :], axis=-1
        )
        link_excess = np.maximum(
            0.0,
            np.linalg.norm(scout_pos - relay_pos, axis=1) - self.config.link_range,
        )
        return -float(distances.min(axis=1).sum() + link_excess.sum())

    def team_lost(self, agent_id: int) -> bool:
        """Whether the agent ends because its team failed this step.

        Args:
            agent_id (int): the agent id.

        Returns:
            bool: for a scout, whether the relay failed; for the relay,
                whether every live scout failed. Never ``True`` for an agent
                that failed itself.
        """
        failed = self.step_collided | self.step_out_of_bounds
        if failed[agent_id]:
            return False
        if agent_id == RELAY_ID:
            return all(failed[j] for j in self.live_scout_ids())
        return bool(failed[RELAY_ID])

    # ------------------------------------------------------------------ #
    # per-agent hooks
    # ------------------------------------------------------------------ #

    def compute_observation_by_id(self, agent_id: int) -> FloatArray:
        """Computes the observation of one agent.

        Both roles start with the attitude (angular velocity, orientation,
        linear velocity, position), the auxiliary state and the previous
        action. The relay then has, per scout, the scout position minus its
        own (3), alive (1) and linked (1). A scout then has the relay position
        minus its own (3), the relay linear velocity in the ground frame (3),
        linked (1) and, per
        other scout, the position minus its own (3) and alive (1). Both end
        with, per target, the target minus the own position (3) and scored
        (1). A scout that is not alive appears as zeros.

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
            np.asarray(quaternion if self.observe_quaternion else ang_pos),
            lin_vel,
            lin_pos,
            self.aviary.aux_state(agent_id),
            self.past_action_by_id(agent_id),
        ]

        live = set(self.live_scout_ids())
        if agent_id == RELAY_ID:
            for scout_id in self.scout_ids:
                if scout_id in live and not self.failures[scout_id]:
                    rel = self.aviary.state(scout_id)[-1] - lin_pos
                    parts.append(rel)
                    parts.append(np.array([1.0, float(self.linked[scout_id])]))
                else:
                    parts.append(np.zeros(5))
        else:
            # the relay velocity in the ground frame; `state` holds it in the
            # relay's body frame
            relay_id = self.aviary.drones[RELAY_ID].Id
            relay_lin_vel = self.aviary.client.getBaseVelocity(relay_id)[0]
            parts.append(self.aviary.state(RELAY_ID)[-1] - lin_pos)
            parts.append(np.asarray(relay_lin_vel, dtype=np.float64))
            parts.append(np.array([float(self.linked[agent_id])]))
            for scout_id in self.scout_ids:
                if scout_id == agent_id:
                    continue
                if scout_id in live and not self.failures[scout_id]:
                    parts.append(self.aviary.state(scout_id)[-1] - lin_pos)
                    parts.append(np.array([1.0]))
                else:
                    parts.append(np.zeros(4))

        targets = np.concatenate(
            [self.targets - lin_pos, self.visited[:, None].astype(np.float64)],
            axis=1,
        )
        parts.append(targets.reshape(-1))
        return np.concatenate(parts, axis=-1)

    def compute_term_trunc_reward_by_id(
        self, agent_id: int
    ) -> tuple[bool, bool, float]:
        """Computes the termination, truncation and reward of one agent.

        Reads only what the simulation steps of this agent step accumulated,
        so the order of the agents does not matter.

        Args:
            agent_id (int): the agent id.

        Returns:
            tuple[bool, bool, float]: termination, truncation, reward.
        """
        info = self.infos[agent_id]
        info.num_targets_reached = int(self.visited.sum())
        info.num_linked_scouts = int(self.linked.sum())

        # failures; the base sets the reward to the failure penalty
        if self.step_collided[agent_id]:
            info.collision = True
            self.mark_failure(agent_id)
        if self.step_out_of_bounds[agent_id]:
            info.out_of_bounds = True
            self.mark_failure(agent_id)

        term = False
        if self.visited.all():
            info.env_complete = True
            term = True
        if self.team_lost(agent_id):
            info.team_lost = True
            term = True

        reward = self.visit_bonus * self.step_new_visits
        if not self.config.sparse_reward:
            reward += self.team_potential() - self.potential_prev

        return term, self.step_limit_reached(), reward

    def post_step(self) -> None:
        """Sets the potential over the scouts still live and clears the step events."""
        self.potential_prev = self.team_potential()
        self._clear_step_events()
