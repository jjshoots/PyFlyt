"""Fixedwing Thermal Soaring Environment.

An unpowered glider must find thermals (invisible vertical updrafts) and
climb in them to stay in the air. The thermals are a
:class:`~PyFlyt.core.wind.ThermalWindConfig`, sampled anew on every reset by
the inherited `wind_randomizer`, so the lifting surfaces feel them through the
simulation's wind field.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer, UniformConfig
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    PositiveFloat,
    StrictBool,
    Vec3,
)
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.vehicles import FixedwingConfig
from PyFlyt.core.vehicles.presets import GLIDER
from PyFlyt.core.wind import ThermalSpec, ThermalWind, ThermalWindConfig
from PyFlyt.env_base.env_config import RenderMode, checked_env_config
from PyFlyt.env_base.env_payloads import AircraftEnvInfo
from PyFlyt.gymnasium_envs.fixedwing_envs.fixedwing_base_env import (
    FixedwingBaseEnv,
    FixedwingEnvConfig,
)

_GRAVITY = 9.81
"""Gravitational acceleration in m/s^2, as the simulation sets it."""


def _default_wind_randomizer() -> Randomizer[AnyWindFieldConfig]:
    """Three thermals, re-placed and re-sized every episode.

    Centres uniform in a 400 m x 400 m square about the origin, radius
    60-100 m, core updraft 4-6 m/s, ceiling 300 m.

    Returns:
        Randomizer[AnyWindFieldConfig]: the default thermal sampler.
    """
    spec = ThermalSpec(center=(0.0, 0.0), radius=80.0, core_velocity=5.0)
    return Randomizer[AnyWindFieldConfig](
        base=ThermalWindConfig(
            thermals=(spec, spec, spec), ceiling=300.0, fade_depth=30.0
        ),
        rules={
            "thermals.*.center.*": UniformConfig(low=-200.0, high=200.0),
            "thermals.*.radius": UniformConfig(low=60.0, high=100.0),
            "thermals.*.core_velocity": UniformConfig(low=4.0, high=6.0),
        },
    )


class ThermalSoaringEnvInfo(AircraftEnvInfo):
    """Info of the thermal soaring task.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the flight dome.
        env_complete (StrictBool): the episode reached its time limit without
            a failure and with the vehicle at or above its start altitude.
        collision (StrictBool): the vehicle touched something.
        ground_strike (StrictBool): the vehicle went below `floor_height`.
        altitude_gain (float): altitude now minus the altitude at the start
            of the episode, metres.
    """

    ground_strike: StrictBool = False
    altitude_gain: float = 0.0


class FixedwingThermalSoaringEnvConfig(FixedwingEnvConfig):
    """Config of the Fixedwing thermal soaring task.

    The thermals are the wind of the episode: set `wind_randomizer` (a new
    field every reset; the default) or `wind` (one fixed field) to a
    `ThermalWindConfig`, and leave the other ``None``.

    Attributes:
        vehicle_pool (FrozenSequence[FixedwingConfig | Randomizer[FixedwingConfig]]):
            the vehicles, one per episode; each must be unpowered
            (`rotors=None`). Defaults to `GLIDER` alone.
        start_pos (Vec3): spawn position; the vehicle starts heading +x at
            the preset's `starting_velocity`.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin.
        max_duration_seconds (PositiveFloat): time limit of an episode.
        wind_randomizer (None | Randomizer[AnyWindFieldConfig]): samples the
            thermals of each episode; defaults to three thermals in a
            400 m x 400 m square.
        floor_height (PositiveFloat): altitude below which the vehicle has
            struck the ground (a failure), metres.
        updraft_probe_offset (PositiveFloat): lateral distance of the left
            and right updraft probes from the vehicle, metres.
    """

    vehicle_pool: FrozenSequence[FixedwingConfig | Randomizer[FixedwingConfig]] = Field(
        default=(GLIDER,), min_length=1, validate_default=True
    )
    start_pos: Vec3 = (0.0, 0.0, 100.0)
    flight_dome_size: PositiveFloat = 600.0
    max_duration_seconds: PositiveFloat = 120.0
    wind_randomizer: None | Randomizer[AnyWindFieldConfig] = _default_wind_randomizer()
    floor_height: PositiveFloat = 1.0
    updraft_probe_offset: PositiveFloat = 5.0

    @model_validator(mode="after")
    def _check_vehicle_unpowered(self) -> Self:
        """Rejects a vehicle with a motor, which would make the task trivial.

        Returns:
            Self: the validated config.
        """
        for index, vehicle in enumerate(self.pool_vehicles):
            if vehicle.rotors is not None:
                raise ValueError(
                    f"The `rotors` of `vehicle_pool[{index}]` must be None: the "
                    "thermal soaring task flies an unpowered glider (use `GLIDER`)."
                )
        return self

    @model_validator(mode="after")
    def _check_flight_mode_is_zero(self) -> Self:
        """Rejects every flight mode but 0, whose command the action is.

        Returns:
            Self: the validated config.
        """
        if self.flight_mode != 0:
            raise ValueError(
                f"`flight_mode` ({self.flight_mode}) must be 0: the action is "
                "the [roll, pitch, yaw] command of mode 0."
            )
        return self

    @model_validator(mode="after")
    def _check_wind_is_thermal(self) -> Self:
        """Rejects a wind that is not a thermal field.

        Returns:
            Self: the validated config.
        """
        if self.thermal_wind is None:
            source = self.wind_randomizer.base if self.wind_randomizer else self.wind
            raise ValueError(
                "`wind_randomizer.base` or `wind` must be a `ThermalWindConfig`: "
                "the thermal soaring task observes its thermals, got "
                f"{type(source).__name__}."
            )
        return self

    @model_validator(mode="after")
    def _check_start_between_floor_and_ceiling(self) -> Self:
        """Rejects a start below the floor or above the thermal ceiling.

        Returns:
            Self: the validated config.
        """
        if self.thermal_wind is None:
            return self
        ceiling = self.thermal_wind.ceiling
        if not self.floor_height < self.start_pos[2] < ceiling:
            raise ValueError(
                f"`start_pos` height ({self.start_pos[2]}) must be above "
                f"`floor_height` ({self.floor_height}) and below the thermal "
                f"`ceiling` ({ceiling})."
            )
        return self

    @property
    def thermal_wind(self) -> None | ThermalWindConfig:
        """The thermal field of the wind source that is set.

        Returns:
            None | ThermalWindConfig: `wind_randomizer.base` if set, else
                `wind`; ``None`` if that is not a thermal field.
        """
        wind = (
            self.wind_randomizer.base if self.wind_randomizer is not None else self.wind
        )
        return wind if isinstance(wind, ThermalWindConfig) else None

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> FixedwingThermalSoaringEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            FixedwingThermalSoaringEnv: the env.
        """
        return FixedwingThermalSoaringEnv(self, render_mode)


class FixedwingThermalSoaringEnv(
    FixedwingBaseEnv[
        FloatArray, FixedwingThermalSoaringEnvConfig, ThermalSoaringEnvInfo
    ]
):
    """Fixedwing Thermal Soaring Environment.

    Actions are roll, pitch and yaw commands of flight mode 0; the glider has
    no thrust. The reward is the change of specific energy height,
    ``z + |v|^2 / (2 g)``, in metres. The episode succeeds when the glider
    is still flying at the time limit, at or above its start altitude.
    """

    step_reward = 0.0
    """No per-step cost: with one, an early crash would pay more than a long glide."""

    def __init__(
        self,
        config: None | FixedwingThermalSoaringEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | FixedwingThermalSoaringEnvConfig): the config
                describing this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, FixedwingThermalSoaringEnvConfig),
            render_mode=render_mode,
            info_type=ThermalSoaringEnvInfo,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.combined_space.shape[0] + 3,),
            dtype=np.float64,
        )

        # per-episode state, created in `reset`
        self.thermals: ThermalWind
        self.start_altitude: float = 0.0
        self.previous_energy_height: float = 0.0

    def post_spawn(self) -> None:
        """Keeps the live thermal field of the new simulation.

        Raises:
            RuntimeError: if the simulation's wind field is not a thermal field.
        """
        wind = self.aviary.wind_field
        if not isinstance(wind, ThermalWind):
            raise RuntimeError(
                "The thermal soaring env needs its ThermalWind; got "
                f"{type(wind).__name__}."
            )
        self.thermals = wind

    def end_reset(self) -> None:
        """Settles the simulation, then records the start altitude and energy."""
        super().end_reset()
        _, _, lin_vel, lin_pos = self.aviary.state(0)
        self.start_altitude = float(lin_pos[2])
        self.previous_energy_height = self.energy_height(lin_vel, lin_pos)

    @staticmethod
    def energy_height(lin_vel: FloatArray, lin_pos: FloatArray) -> float:
        """Specific total energy as a height: altitude plus speed head.

        Args:
            lin_vel (FloatArray): (3,) linear velocity; its norm is the same
                in every frame.
            lin_pos (FloatArray): (3,) ground-frame position.

        Returns:
            float: ``z + |v|^2 / (2 g)``, metres.
        """
        return float(lin_pos[2] + lin_vel @ lin_vel / (2.0 * _GRAVITY))

    def probe_positions(self, lin_pos: FloatArray, yaw: float) -> FloatArray:
        """The points at which the updraft is observed.

        The left and right probes are horizontal, `updraft_probe_offset` to
        each side of the heading; they ignore bank, like a variometer pair.

        Args:
            lin_pos (FloatArray): (3,) ground-frame position of the vehicle.
            yaw (float): heading of the vehicle, radians.

        Returns:
            FloatArray: (3, 3) array of positions: the vehicle, the left
                probe, the right probe.
        """
        left = self.config.updraft_probe_offset * np.array(
            [-np.sin(yaw), np.cos(yaw), 0.0], dtype=np.float64
        )
        return np.stack([lin_pos, lin_pos + left, lin_pos - left])

    def compute_state(self) -> None:
        """Computes the observation of the current timestep.

        The observation is a flat array:
        - ang_vel (vector of 3 values)
        - ang_pos (vector of 3/4 values)
        - lin_vel (vector of 3 values)
        - lin_pos (vector of 3 values)
        - previous_action (vector of 3 values)
        - auxiliary information (vector of 5 values for `GLIDER`)
        - updraft at the vehicle, at the left probe and at the right probe
        (vector of 3 values, m/s, positive is up)
        """
        ang_vel, ang_pos, lin_vel, lin_pos, quaternion = self.compute_attitude()
        aux_state = self.compute_auxiliary()
        updraft = self.thermals(
            self.aviary.elapsed_time, self.probe_positions(lin_pos, ang_pos[2])
        )[:, 2]

        self.state = np.concatenate(
            [
                self.attitude_observation(
                    ang_vel, ang_pos, lin_vel, lin_pos, quaternion, aux_state
                ),
                updraft,
            ],
            axis=-1,
        )

    def compute_term_trunc_reward(self) -> None:
        """Computes the termination, truncation, and reward of the current timestep."""
        self.compute_base_term_trunc_reward()

        # dense reward: the change of energy height, which telescopes
        _, _, lin_vel, lin_pos = self.aviary.state(0)
        energy_height = self.energy_height(lin_vel, lin_pos)
        self.reward += energy_height - self.previous_energy_height
        self.previous_energy_height = energy_height
        self.info.altitude_gain = float(lin_pos[2]) - self.start_altitude

        # the contact check can miss a fast glider, so check the floor too
        if lin_pos[2] < self.config.floor_height:
            self.info.ground_strike = True
            self.mark_failure()

        if self.truncation and not self.termination:
            self.info.env_complete = self.info.altitude_gain >= 0.0
