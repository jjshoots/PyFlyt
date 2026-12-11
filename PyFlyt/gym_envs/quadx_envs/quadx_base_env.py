"""Base PyFlyt Environment for the QuadX model using the Gymnasium API."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Literal, TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import Randomizer
from PyFlyt.base.types import FloatArray, FrozenSequence, PositiveFloat, StrictInt
from PyFlyt.core.vehicles import (
    ModeControllerConfig,
    MultirotorConfig,
    SetpointBounds,
)
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.gym_envs.base_env import Matrix, ObsT, PyFlytBaseEnv
from PyFlyt.gym_envs.env_config import (
    EnvConfig,
    RenderMode,
    check_flight_mode_supported,
    check_pool_agrees,
    custom_mode_bounds,
)
from PyFlyt.gym_envs.env_payloads import AircraftEnvInfo

SetpointKind = Literal["thrust", "rate", "angle", "velocity", "height", "position"]
"""What one action value of a QuadX flight mode commands; the kind fixes the
bounds of the value (see :func:`quadx_action_bounds`)."""

QUADX_SETPOINT_KINDS: Mapping[int, tuple[SetpointKind, ...]] = MappingProxyType(
    {
        -1: ("thrust", "thrust", "thrust", "thrust"),  # pwm per rotor; 4 for a quad
        0: ("rate", "rate", "rate", "thrust"),  # vp, vq, vr, T
        1: ("angle", "angle", "angle", "velocity"),  # p, q, r, vz
        2: ("rate", "rate", "rate", "height"),  # vp, vq, vr, z
        3: ("angle", "angle", "angle", "height"),  # p, q, r, z
        4: ("velocity", "velocity", "rate", "height"),  # u, v, vr, z
        5: ("velocity", "velocity", "rate", "velocity"),  # u, v, vr, vz
        6: ("velocity", "velocity", "rate", "velocity"),  # vx, vy, vr, vz
        7: ("position", "position", "angle", "height"),  # x, y, r, z
    }
)
"""The kind of each action value of each built-in QuadX flight mode. With
:func:`quadx_action_bounds`, the one bounds table of the Gymnasium and the
PettingZoo QuadX envs."""

_POSITION_KINDS: frozenset[SetpointKind] = frozenset({"height", "position"})


def _kind_bounds(
    kind: SetpointKind, flight_dome_size: float, max_setpoint_velocity: float
) -> tuple[float, float]:
    """The (low, high) bounds of one action value.

    Args:
        kind (SetpointKind): what the value commands.
        flight_dome_size (float): radius of the flight dome, m.
        max_setpoint_velocity (float): largest linear-velocity setpoint, m/s.

    Returns:
        tuple[float, float]: the lower and the upper bound.
    """
    if kind in ("rate", "angle"):
        return (-math.pi, math.pi)  # rad/s or rad
    if kind == "thrust":
        return (0.0, 0.8)  # a pwm, a fraction of max rpm; 0.8 is 1.0's bound
    if kind == "velocity":
        return (-max_setpoint_velocity, max_setpoint_velocity)
    if kind == "height":
        return (0.0, flight_dome_size)
    return (-flight_dome_size, flight_dome_size)


def quadx_action_bounds(
    flight_mode: int,
    flight_dome_size: float,
    max_setpoint_velocity: float,
    mode_controllers: Sequence[ModeControllerConfig],
    num_rotors: int,
) -> SetpointBounds:
    """The finite action bounds of a QuadX env flown in `flight_mode`.

    Angles (rad) and angular rates (rad/s) are in [-pi, pi], thrust and pwm
    in [0, 0.8], linear velocities in
    [-`max_setpoint_velocity`, `max_setpoint_velocity`], x and y in
    [-`flight_dome_size`, `flight_dome_size`] and a height in
    [0, `flight_dome_size`]. A custom mode takes the bounds that its mode
    controller declares.

    A pwm (flight mode -1, one per rotor) is the rotor's throttle command,
    a fraction of its `max_rpm`; thrust goes as rpm squared, so a held pwm
    of 0.8 gives 0.64 of the rotor's peak thrust. The thrust T (flight mode
    0) is the collective command on the same scale: the mixer sums it with
    the attitude commands into each rotor's pwm (on a symmetric frame T
    adds equally to every rotor), then fits the result into
    [`pwm_floor`, 1]. The 0.8 bound is kept from PyFlyt 1.0.

    Args:
        flight_mode (int): the flight mode of the vehicle.
        flight_dome_size (float): radius of the flight dome, m.
        max_setpoint_velocity (float): largest linear-velocity setpoint, m/s.
        mode_controllers (Sequence[ModeControllerConfig]): the custom modes of
            the vehicle.
        num_rotors (int): the rotor count of the vehicle; flight mode -1 has
            one pwm bound per rotor.

    Returns:
        SetpointBounds: the bounds of each action value.

    Raises:
        ValueError: if a bound would be infinite, or a custom mode declares
            no bounds.
    """
    if not math.isfinite(max_setpoint_velocity):
        raise ValueError(
            f"`max_setpoint_velocity` ({max_setpoint_velocity}) must be finite."
        )
    kinds = (
        ("thrust",) * num_rotors
        if flight_mode == -1
        else QUADX_SETPOINT_KINDS.get(flight_mode)
    )
    if kinds is None:
        return custom_mode_bounds(flight_mode, mode_controllers, "QuadX")
    if not math.isfinite(flight_dome_size) and _POSITION_KINDS.intersection(kinds):
        raise ValueError(
            f"`flight_mode` ({flight_mode}) commands a position, so its action "
            f"bounds need a finite `flight_dome_size` (now {flight_dome_size}). "
            f"Set `flight_dome_size` on the env config."
        )
    pairs = [_kind_bounds(k, flight_dome_size, max_setpoint_velocity) for k in kinds]
    return SetpointBounds(low=[p[0] for p in pairs], high=[p[1] for p in pairs])


def quadx_action_space(bounds: SetpointBounds) -> spaces.Box:
    """The action space that some action bounds describe.

    Args:
        bounds (SetpointBounds): the bounds, from :func:`quadx_action_bounds`.

    Returns:
        spaces.Box: a float64 box from `low` to `high`.
    """
    return spaces.Box(
        low=np.array(bounds.low), high=np.array(bounds.high), dtype=np.float64
    )


class QuadXEnvConfig(EnvConfig[MultirotorConfig]):
    """What every QuadX env is built from.

    Attributes:
        vehicle_pool (FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]]):
            the vehicles to fly, one per episode; defaults to the Crazyflie
            quad-X (`QUADX_CF2X`) alone. Any multirotor works. The auxiliary
            state has one value per rotor of the largest vehicle of the pool,
            zero-padded for a smaller one. Every entry must fly `flight_mode`
            with the same action bounds, so flight mode -1 (one pwm per
            rotor) needs one rotor count over the pool.
        flight_mode (StrictInt): the flight mode of the vehicle; it fixes the
            meaning and the bounds of the action.
        flight_dome_size (PositiveFloat): radius of the flight dome, m: a
            sphere centred on the origin. The episode ends as a failure
            (`out_of_bounds`) when the vehicle is farther than this from the
            origin. `inf` (the default) sets no bound. A flight mode that
            commands a position needs it finite: it bounds that action (x and y
            in [-size, size], the height in [0, size]).
        max_setpoint_velocity (PositiveFloat): the bound of a linear-velocity
            action, m/s; the action is in [-`max_setpoint_velocity`,
            `max_setpoint_velocity`].
    """

    vehicle_pool: FrozenSequence[MultirotorConfig | Randomizer[MultirotorConfig]] = (
        Field(default=(QUADX_CF2X,), min_length=1, validate_default=True)
    )
    flight_mode: StrictInt = 0
    flight_dome_size: PositiveFloat = np.inf
    max_setpoint_velocity: PositiveFloat = math.pi

    @model_validator(mode="after")
    def _check_flight_mode_supported(self) -> Self:
        """Rejects a `flight_mode` that a vehicle of the pool does not implement.

        Returns:
            Self: the validated config.
        """
        check_flight_mode_supported(self.pool_vehicles, self.flight_mode)
        return self

    @model_validator(mode="after")
    def _check_action_bounds_finite(self) -> Self:
        """Rejects a config whose action space would have an infinite bound.

        Returns:
            Self: the validated config.
        """
        _ = self.action_bounds
        return self

    @model_validator(mode="after")
    def _check_pool_action_bounds_agree(self) -> Self:
        """Rejects a pool whose vehicles give `flight_mode` different action bounds.

        Returns:
            Self: the validated config.
        """
        check_pool_agrees(
            f"action bounds in `flight_mode` {self.flight_mode}",
            [self.vehicle_action_bounds(v) for v in self.pool_vehicles],
        )
        return self

    def vehicle_action_bounds(self, vehicle: MultirotorConfig) -> SetpointBounds:
        """The bounds of the action of the configured flight mode, for one vehicle.

        Args:
            vehicle (MultirotorConfig): a vehicle of the pool.

        Returns:
            SetpointBounds: see :func:`quadx_action_bounds`.
        """
        return quadx_action_bounds(
            self.flight_mode,
            self.flight_dome_size,
            self.max_setpoint_velocity,
            vehicle.mode_controllers,
            len(vehicle.rotors.rotors),
        )

    @property
    def action_bounds(self) -> SetpointBounds:
        """The bounds of the action of the configured flight mode.

        Every entry of the pool has the same bounds
        (`_check_pool_action_bounds_agree`).

        Returns:
            SetpointBounds: see :func:`quadx_action_bounds`.
        """
        return self.vehicle_action_bounds(self.vehicle)

    @property
    def num_rotors(self) -> int:
        """Number of rotors of the vehicle: the size of a flight mode -1 action.

        Returns:
            int: the length of `vehicle.rotors.rotors`.
        """
        return len(self.vehicle.rotors.rotors)

    @property
    def auxiliary_dim(self) -> int:
        """Size of the auxiliary state: one slot per rotor of the largest vehicle.

        Returns:
            int: the largest rotor count of the pool; a vehicle with fewer
                rotors fills the remaining slots with zeros.
        """
        return max(len(vehicle.rotors.rotors) for vehicle in self.pool_vehicles)


QuadXConfigT = TypeVar("QuadXConfigT", bound=QuadXEnvConfig)
QuadXInfoT = TypeVar("QuadXInfoT", bound=AircraftEnvInfo)


class QuadXBaseEnv(PyFlytBaseEnv[ObsT, QuadXConfigT, QuadXInfoT]):
    """Base PyFlyt Environment for the QuadX model using the Gymnasium API."""

    def __init__(
        self,
        config: QuadXConfigT,
        render_mode: None | RenderMode,
        info_type: type[QuadXInfoT],
    ) -> None:
        """Builds the QuadX action space for the configured flight mode.

        Args:
            config (QuadXConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[QuadXInfoT]): the info model this env reports.
        """
        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_space=quadx_action_space(config.action_bounds),
            auxiliary_dim=config.auxiliary_dim,
            flight_mode=config.flight_mode,
        )

    def compute_auxiliary(self) -> FloatArray:
        """Returns the rotor throttles, padded with zeros to `auxiliary_dim`.

        Returns:
            FloatArray: (auxiliary_dim,) throttles, zeros after the last rotor
                of a vehicle smaller than the largest of the pool.
        """
        aux_state = self.aviary.aux_state(0)
        padded = np.zeros((self.auxiliary_space.shape[0],))
        padded[: aux_state.shape[0]] = aux_state
        return padded

    def compute_base_term_trunc_reward(self) -> None:
        """Applies the termination rules that every QuadX task shares."""
        # exceed step count
        self.compute_step_limit()

        # if anything hits the floor, basically game over
        if np.any(self.aviary.contact_array[self.aviary.planeId]):
            self.info.collision = True
            self.mark_failure()

        # exceed flight dome
        if np.linalg.norm(self.aviary.state(0)[-1]) > self.config.flight_dome_size:
            self.info.out_of_bounds = True
            self.mark_failure()

    def yaw_rate_penalty(self) -> float:
        """The dense-reward penalty that discourages spinning about the yaw axis.

        Returns:
            float: 0.01 times the squared yaw rate.
        """
        yaw_rate = abs(self.aviary.state(0)[0][2])
        return 0.01 * yaw_rate**2

    def render_matrices(self) -> tuple[Matrix, Matrix]:
        """The view and projection matrices a frame is rendered with.

        Returns:
            tuple[Matrix, Matrix]: those of the debug visualizer in human
                mode, else those of the onboard camera.
        """
        if self.render_mode == "human":
            return self.camera_parameters[2], self.camera_parameters[3]
        return super().render_matrices()
