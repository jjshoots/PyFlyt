"""The root config shared by every PyFlyt environment.

An env config is the only construction input of its env, exactly like every
other config in PyFlyt. It holds what describes the task: the vehicle, the
rates, the episode length, the observation layout. What belongs to one run of
the program and not to the task (the render mode) is a runtime argument of
``instantiate``, the same split as config versus context elsewhere.

This module imports neither Gymnasium nor PettingZoo, so both env layers can
build on it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Generic, Literal, TypeVar

import numpy as np
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import ClassConfig, Randomizer
from PyFlyt.base.types import FrozenSequence, PositiveFloat, PositiveInt, Vec3
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.vehicles import (
    CameraConfig,
    DroneConfig,
    ModeControllerConfig,
    SetpointBounds,
)

RenderMode = Literal["human", "rgb_array"]
"""The render mode of an env. ``"human"`` opens the PyBullet window, and
``"rgb_array"`` makes ``render()`` return frames."""

AngleRepresentation = Literal["euler", "quaternion"]
"""How the vehicle's orientation appears in the observation."""

FAILURE_PENALTY: float = -100.0
"""The reward of a step that ends in a failure (a crash, out of bounds), in
every env that does not set its own; see `failure_penalty` on the env bases."""

DroneT = TypeVar("DroneT", bound=DroneConfig, covariant=True)
EnvConfigT = TypeVar("EnvConfigT", bound="BaseEnvConfig[DroneConfig]")


def checked_env_config(config: object, expected: type[EnvConfigT]) -> EnvConfigT:
    """Returns the config an env was given, its default, or a clear error.

    Every env calls this on its ``config`` argument before reading it, so a
    dict, or the config of another env, fails at construction with a message
    instead of an unrelated error later (or the wrong task, silently).

    Args:
        config (object): the ``config`` argument the env received.
        expected (type[EnvConfigT]): the env's own config class.

    Returns:
        EnvConfigT: ``config``, or the default ``expected`` when ``config``
            is ``None``.

    Raises:
        TypeError: if ``config`` is neither ``None`` nor an ``expected``.
    """
    if config is None:
        return expected.model_validate({})
    if not isinstance(config, expected):
        name = expected.__name__
        raise TypeError(
            f"`config` must be a {name}, got {type(config).__name__}. Build one "
            f"with `{name}(...)`, derive one with `{name}().replace({{...}})`, "
            f"or load a dict with `{name}.model_validate(data)`."
        )
    return config


def check_flight_mode_supported(
    vehicles: Sequence[DroneConfig], flight_mode: int
) -> None:
    """Rejects a `flight_mode` that a vehicle of the env's pool does not implement.

    Args:
        vehicles (Sequence[DroneConfig]): the vehicles of the env's
            `vehicle_pool`, in pool order (see `pool_vehicles`).
        flight_mode (int): the env's `flight_mode`.

    Raises:
        ValueError: if `flight_mode` is not a flight mode of every vehicle.
    """
    for index, vehicle in enumerate(vehicles):
        modes = sorted(vehicle.flight_modes())
        if flight_mode not in modes:
            raise ValueError(
                f"`flight_mode` ({flight_mode}) must be one of the flight modes "
                f"of `vehicle_pool[{index}]` ({type(vehicle).__name__}: {modes})."
            )


def check_pool_agrees(what: str, values: Sequence[object]) -> None:
    """Rejects a vehicle pool whose entries give the env different sizes.

    The spaces of an env do not change from one episode to the next, so every
    vehicle of the pool must give the same value for what sizes them.

    Args:
        what (str): what the values are, for the error message (for example
            ``"rotor count"``).
        values (Sequence[object]): the value of each entry of `vehicle_pool`,
            in pool order.

    Raises:
        ValueError: if two values differ.
    """
    if any(value != values[0] for value in values[1:]):
        raise ValueError(
            f"Every entry of `vehicle_pool` must have the same {what}: the "
            f"spaces of the env are fixed. Found {list(values)}."
        )


def custom_mode_bounds(
    flight_mode: int,
    mode_controllers: Sequence[ModeControllerConfig],
    family: str,
) -> SetpointBounds:
    """The bounds that the mode controller of a custom flight mode declares.

    Args:
        flight_mode (int): the custom flight mode.
        mode_controllers (Sequence[ModeControllerConfig]): the custom modes of
            the vehicle.
        family (str): the vehicle family of the env, for the error message
            (for example ``"QuadX"``).

    Returns:
        SetpointBounds: the bounds of the mode controller's setpoint.

    Raises:
        ValueError: if no mode controller declares bounds for `flight_mode`.
    """
    for controller in mode_controllers:
        if controller.mode != flight_mode:
            continue
        bounds = controller.setpoint_bounds()
        if bounds is None:
            raise ValueError(
                f"`flight_mode` ({flight_mode}) is the custom mode of "
                f"{type(controller).__name__}, which declares no action bounds. "
                f"Override `setpoint_bounds()` on {type(controller).__name__} "
                f"to return a `SetpointBounds` with a finite `low` and `high`."
            )
        return bounds
    raise ValueError(
        f"`flight_mode` ({flight_mode}) is neither a built-in {family} flight "
        f"mode nor a mode of the vehicle's `mode_controllers`."
    )


class BaseEnvConfig(ClassConfig, Generic[DroneT]):
    """What every PyFlyt env is built from, however many vehicles it flies.

    The Gymnasium envs build on :class:`EnvConfig`, which adds the spawn pose
    of the one vehicle; the PettingZoo envs build on their own subclass, which
    describes a fleet.

    The vehicle comes from `vehicle_pool`. Each entry is a vehicle config,
    or a :class:`~PyFlyt.base.Randomizer` over one. On every reset the env
    takes one entry: a pool of one entry makes no random draw, a larger pool
    draws one index uniformly from the env's generator. A `Randomizer` entry
    is then sampled. A family subclass declares the field again with its own
    vehicle class and its default pool.

    Attributes:
        vehicle_pool (FrozenSequence[DroneT | Randomizer[DroneT]]): the
            vehicles to fly, at least one. Write one vehicle as a one-entry
            tuple, ``(HEX_X,)``. Repeat an entry to weight it. Every entry
            must share one `control_hz` and keep its default pose.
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
        camera (CameraConfig): the onboard camera, mounted when the env
            renders or when the task observes images. Its `fps` must be left
            unset: the env captures one image per agent step.
        wind (None | AnyWindFieldConfig): the wind field of every episode;
            ``None`` is still air.
        wind_randomizer (None | Randomizer[AnyWindFieldConfig]): when set, a
            new wind is sampled from it on every reset, from the env's
            generator. Set at most one of `wind` and `wind_randomizer`.
    """

    vehicle_pool: FrozenSequence[DroneT | Randomizer[DroneT]] = Field(min_length=1)
    max_duration_seconds: PositiveFloat = 10.0
    angle_representation: AngleRepresentation = "quaternion"
    agent_hz: PositiveInt = 30
    world_scale: PositiveFloat = 1.0
    camera: CameraConfig = CameraConfig()
    wind: None | AnyWindFieldConfig = None
    wind_randomizer: None | Randomizer[AnyWindFieldConfig] = None

    @model_validator(mode="after")
    def _check_single_wind_source(self) -> Self:
        """Rejects a fixed wind beside a wind randomizer: only one can apply.

        Returns:
            Self: the validated config.
        """
        if self.wind is not None and self.wind_randomizer is not None:
            raise ValueError(
                "Set `wind` (one wind for every episode) or `wind_randomizer` "
                "(a new wind each episode), not both."
            )
        return self

    @model_validator(mode="after")
    def _check_pool_shares_control_hz(self) -> Self:
        """Rejects a pool whose vehicles run at different control rates.

        Returns:
            Self: the validated config.
        """
        rates = sorted({vehicle.control_hz for vehicle in self.pool_vehicles})
        if len(rates) > 1:
            raise ValueError(
                f"Every entry of `vehicle_pool` must share one `control_hz`, "
                f"found {rates}."
            )
        return self

    @model_validator(mode="after")
    def _check_agent_hz_divides_control_hz(self) -> Self:
        """Rejects an agent rate that the vehicle's control rate cannot serve.

        Returns:
            Self: the validated config.
        """
        control_hz = self.vehicle.control_hz
        if control_hz % self.agent_hz != 0:
            ratio = control_hz // self.agent_hz
            lowest = control_hz // (ratio + 1)
            highest = control_hz // ratio if ratio > 0 else control_hz
            raise ValueError(
                f"`agent_hz` ({self.agent_hz}) must roundly divide the "
                f"vehicle's `control_hz` ({control_hz}), try {lowest} or "
                f"{highest}."
            )
        return self

    @model_validator(mode="after")
    def _check_vehicle_pose_unset(self) -> Self:
        """Rejects a spawn pose on a vehicle of the pool, which the env overrides.

        Returns:
            Self: the validated config.
        """
        for index, vehicle in enumerate(self.pool_vehicles):
            fields = type(vehicle).model_fields
            for pose in ("start_pos", "start_orn_euler"):
                if getattr(vehicle, pose) != fields[pose].default:
                    raise ValueError(
                        f"The `{pose}` of `vehicle_pool[{index}]` must be left "
                        "at its default: the env sets the spawn pose of every "
                        "vehicle. Set the env config's `start_pos` / "
                        "`start_orn` instead, where the env has them."
                    )
        return self

    @model_validator(mode="after")
    def _check_camera_fps_unset(self) -> Self:
        """Rejects a camera capture rate, which the env derives from `agent_hz`.

        Returns:
            Self: the validated config.
        """
        if self.camera.fps is not None:
            raise ValueError(
                f"`camera.fps` ({self.camera.fps}) must be left unset: the env "
                f"captures one image per agent step (`agent_hz`)."
            )
        return self

    @property
    def pool_vehicles(self) -> tuple[DroneT, ...]:
        """The vehicle of each entry of `vehicle_pool`, before any sampling.

        Returns:
            tuple[DroneT, ...]: in pool order, an entry itself, or the `base`
                of a `Randomizer` entry.
        """
        return tuple(
            entry.base if isinstance(entry, Randomizer) else entry
            for entry in self.vehicle_pool
        )

    @property
    def vehicle(self) -> DroneT:
        """The vehicle that fixes the rates and the spaces: the first of the pool.

        Every entry shares its `control_hz` (`_check_pool_shares_control_hz`),
        and each family checks that the entries agree on what sizes its
        spaces.

        Returns:
            DroneT: the first of `pool_vehicles`.
        """
        return self.pool_vehicles[0]

    def draw_pool_index(self, np_random: np.random.Generator) -> int:
        """Draws the index of the `vehicle_pool` entry of one vehicle.

        Args:
            np_random (np.random.Generator): the env's generator.

        Returns:
            int: 0, with no draw, for a pool of one entry; else a uniform
                draw from the indices of the pool.
        """
        if len(self.vehicle_pool) == 1:
            return 0
        return int(np_random.integers(len(self.vehicle_pool)))

    def sample_pool_entry(self, index: int, np_random: np.random.Generator) -> DroneT:
        """The vehicle of one entry of `vehicle_pool`, sampled if it randomizes.

        Args:
            index (int): the index of the entry.
            np_random (np.random.Generator): the env's generator; a vehicle
                entry draws nothing from it.

        Returns:
            DroneT: the entry itself, or a sample of a `Randomizer` entry.
        """
        entry = self.vehicle_pool[index]
        if isinstance(entry, Randomizer):
            return entry.sample(np_random)
        return entry

    @property
    def env_step_ratio(self) -> int:
        """Number of simulation (control) steps per agent step.

        Returns:
            int: the vehicle's `control_hz` over `agent_hz`.
        """
        return self.vehicle.control_hz // self.agent_hz

    @property
    def max_steps(self) -> int:
        """Number of agent steps in an episode; the last of them truncates it.

        Returns:
            int: `agent_hz` times `max_duration_seconds`, rounded down.
        """
        return int(self.agent_hz * self.max_duration_seconds)

    @property
    def attitude_dim(self) -> int:
        """Size of the attitude part of the observation.

        Returns:
            int: 12 for Euler angles, 13 for a quaternion.
        """
        return 13 if self.angle_representation == "quaternion" else 12

    @property
    def onboard_camera(self) -> CameraConfig:
        """The camera to mount on the vehicle, capturing once per agent step.

        Returns:
            CameraConfig: `camera` with its `fps` set to `agent_hz`.
        """
        return self.camera.replace({"fps": self.agent_hz})


class EnvConfig(BaseEnvConfig[DroneT], Generic[DroneT]):
    """What every single-vehicle PyFlyt env is built from, whatever the task.

    Attributes:
        vehicle_pool (FrozenSequence[DroneT | Randomizer[DroneT]]): the
            vehicles to fly, at least one; each reset flies one entry.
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
        camera (CameraConfig): the onboard camera, mounted when the env
            renders or when the task observes images. Its `fps` must be left
            unset: the env captures one image per agent step.
        wind (None | AnyWindFieldConfig): the wind field of every episode;
            ``None`` is still air.
        wind_randomizer (None | Randomizer[AnyWindFieldConfig]): when set, a
            new wind is sampled from it on every reset, from the env's
            generator. Set at most one of `wind` and `wind_randomizer`.
        start_pos (Vec3): spawn position of the vehicle.
        start_orn (Vec3): spawn orientation of the vehicle, in Euler angles
            (radians).
        render_resolution (tuple[PositiveInt, PositiveInt]): [height, width]
            of the frames returned by ``render()``.
    """

    start_pos: Vec3 = (0.0, 0.0, 1.0)
    start_orn: Vec3 = (0.0, 0.0, 0.0)
    render_resolution: tuple[PositiveInt, PositiveInt] = (480, 480)
