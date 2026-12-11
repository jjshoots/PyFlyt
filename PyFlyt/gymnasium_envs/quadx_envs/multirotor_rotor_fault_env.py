"""Multirotor Rotor Fault Environment."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    StrictInt,
)
from PyFlyt.core.vehicles import MultirotorConfig
from PyFlyt.core.vehicles.presets import HEX_X
from PyFlyt.env_base.env_config import (
    RenderMode,
    check_pool_agrees,
    checked_env_config,
)
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.env_base.utils.rotor_fault_sampler import RotorFaultSampler
from PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env import QuadXBaseEnv, QuadXEnvConfig


class RotorFaultEnvInfo(AircraftEnvInfo):
    """Info of the rotor fault task.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): never set by this task.
        collision (StrictBool): the vehicle hit the floor.
        fault_active (StrictBool): at least one scheduled rotor fault has
            passed its onset.
        num_faults_active (NonNegativeInt): how many scheduled rotor faults
            have passed their onset.
    """

    fault_active: StrictBool = False
    num_faults_active: NonNegativeInt = 0


class MultirotorRotorFaultEnvConfig(QuadXEnvConfig):
    """Config of the multirotor rotor fault task.

    Attributes:
        vehicle_pool (FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]]):
            the vehicles, one per episode; any multirotor works, and every
            entry must have the same rotor count. Defaults to the hexarotor
            `HEX_X` alone.
        flight_mode (StrictInt): the flight mode of the vehicle; -1 (the default)
            commands the pwm of each rotor.
        sparse_reward (StrictBool): whether to use sparse rewards or not.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin.
        agent_hz (PositiveInt): looprate of the agent to environment
            interaction.
        faults (RotorFaultSampler): the rotor fault schedule drawn for each
            episode.
        observe_faults (StrictBool): append one 0/1 fault flag per rotor to
            the observation.
    """

    vehicle_pool: FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]] = (
        Field(default=(HEX_X,), min_length=1, validate_default=True)
    )
    flight_mode: StrictInt = -1
    sparse_reward: StrictBool = False
    flight_dome_size: PositiveFloat = 3.0
    agent_hz: PositiveInt = 40
    faults: RotorFaultSampler = RotorFaultSampler()
    observe_faults: StrictBool = True

    @model_validator(mode="after")
    def _check_pool_rotor_counts_agree(self) -> Self:
        """Rejects a pool of vehicles with different rotor counts.

        The fault flags of the observation have one value per rotor.

        Returns:
            Self: the validated config.
        """
        check_pool_agrees(
            "rotor count", [len(v.rotors.rotors) for v in self.pool_vehicles]
        )
        return self

    @model_validator(mode="after")
    def _check_fault_count_below_rotor_count(self) -> Self:
        """Rejects a schedule that faults every rotor of the vehicle.

        Returns:
            Self: the validated config.

        Raises:
            ValueError: if `faults.num_faults` is not below the rotor count.
        """
        if self.faults.num_faults >= self.num_rotors:
            raise ValueError(
                f"`faults.num_faults` ({self.faults.num_faults}) must be below "
                f"the rotor count of the vehicle ({self.num_rotors})."
            )
        return self

    @model_validator(mode="after")
    def _check_fault_onset_within_episode(self) -> Self:
        """Rejects a fault onset that can come after the episode ends.

        Returns:
            Self: the validated config.

        Raises:
            ValueError: if the high of `faults.onset_range` is not below
                `max_duration_seconds`.
        """
        if self.faults.onset_range[1] >= self.max_duration_seconds:
            raise ValueError(
                f"`faults.onset_range` high ({self.faults.onset_range[1]}) must "
                f"be below `max_duration_seconds` ({self.max_duration_seconds})."
            )
        return self

    @model_validator(mode="after")
    def _check_fixed_or_sampled_faults(self) -> Self:
        """Rejects a sampled schedule over a vehicle that already has a fault.

        Returns:
            Self: the validated config.

        Raises:
            ValueError: if `faults.num_faults` is above 0 and a rotor of a
                vehicle of the pool has a fault.
        """
        if self.faults.num_faults == 0:
            return self
        for index, vehicle in enumerate(self.pool_vehicles):
            if any(rotor.fault is not None for rotor in vehicle.rotors.rotors):
                raise ValueError(
                    f"`faults.num_faults` ({self.faults.num_faults}) would "
                    f"overwrite the fixed rotor faults of `vehicle_pool[{index}]`; "
                    f"set `faults.num_faults=0` to fly the fixed schedule of the "
                    f"pool."
                )
        return self

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> MultirotorRotorFaultEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            MultirotorRotorFaultEnv: the env.
        """
        return MultirotorRotorFaultEnv(self, render_mode)


class MultirotorRotorFaultEnv(
    QuadXBaseEnv[FloatArray, MultirotorRotorFaultEnvConfig, RotorFaultEnvInfo]
):
    """Multirotor Rotor Fault Environment.

    The agent holds a multirotor at its spawn point. At a random time, one or
    more rotors lose their thrust. The mixer and the flight controller do not
    see the fault; the observation carries one fault flag per rotor.
    """

    def __init__(
        self,
        config: None | MultirotorRotorFaultEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | MultirotorRotorFaultEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, MultirotorRotorFaultEnvConfig),
            render_mode=render_mode,
            info_type=RotorFaultEnvInfo,
        )
        num_rotors = self.config.num_rotors
        if self.config.observe_faults:
            self.observation_space = spaces.Box(
                low=np.concatenate([self.combined_space.low, np.zeros(num_rotors)]),
                high=np.concatenate([self.combined_space.high, np.ones(num_rotors)]),
                dtype=np.float64,
            )
        else:
            self.observation_space = self.combined_space

        # per-episode fault schedule, set in `reset_task`
        self.fault_onsets: FloatArray = np.full(num_rotors, np.inf)

    def sample_drone_config(self) -> MultirotorConfig:
        """The vehicle of this episode, with this episode's rotor faults.

        Returns:
            MultirotorConfig: the (possibly randomized) vehicle with the
                faults that `config.faults` draws.

        Raises:
            TypeError: if the sampled vehicle is not a multirotor.
        """
        vehicle = super().sample_drone_config()
        if not isinstance(vehicle, MultirotorConfig):
            raise TypeError(
                f"The rotor fault task needs a `MultirotorConfig`, got "
                f"{type(vehicle).__name__}."
            )
        return self.config.faults.sample(vehicle, self.np_random)

    def reset_task(self) -> None:
        """Reads the fault schedule of this episode from the spawned vehicle.

        Raises:
            TypeError: if the spawned vehicle is not a multirotor.
        """
        vehicle = self.aviary.config.drones[0]
        if not isinstance(vehicle, MultirotorConfig):
            raise TypeError(
                f"The rotor fault task needs a `MultirotorConfig`, got "
                f"{type(vehicle).__name__}."
            )
        self.fault_onsets = np.array(
            [
                np.inf if rotor.fault is None else rotor.fault.onset
                for rotor in vehicle.rotors.rotors
            ]
        )

    def compute_state(self) -> None:
        """Computes the state of the current timestep.

        This returns the observation.
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - previous_action (vector of n values in mode -1, else 4)
        - auxiliary information (vector of n values, one per rotor)
        - fault flags (vector of n values, if `observe_faults`)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()
        attitude = self.attitude_observation(
            ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
        )

        # a flag rises once the simulation time passes the onset
        flags = (self.aviary.elapsed_time >= self.fault_onsets).astype(np.float64)
        self.info.num_faults_active = int(flags.sum())
        self.info.fault_active = bool(flags.any())

        if self.config.observe_faults:
            self.state = np.concatenate([attitude, flags], axis=-1)
        else:
            self.state = attitude

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()
        if not self.config.sparse_reward:
            state = self.aviary.state(0)
            # distance from the spawn point, which is the hover point
            distance = float(
                np.linalg.norm(state[-1] - np.array(self.config.start_pos))
            )
            # how far are we from 0 roll pitch
            tilt = float(np.linalg.norm(state[1][:2]))
            self.reward += 1.0 - distance - tilt - self.yaw_rate_penalty()
