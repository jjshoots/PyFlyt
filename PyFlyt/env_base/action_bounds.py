"""The action bounds of the QuadX and airship flight modes, for both env layers.

The Gymnasium and the PettingZoo envs read the same bounds, so they live here,
in a module that imports neither env API. Each env layer turns the bounds into
its action space.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Literal

from PyFlyt.core.vehicles import ModeControllerConfig, SetpointBounds
from PyFlyt.env_base.env_config import custom_mode_bounds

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


def airship_action_bounds(
    flight_mode: int,
    num_thrusters: int,
    mode_controllers: Sequence[ModeControllerConfig],
) -> SetpointBounds:
    """The finite action bounds of an airship env flown in `flight_mode`.

    Mode 0 (``[forward, yaw, climb]``) has 3 values in [-1, 1] and needs
    exactly 2 thrusters. Mode -1 (the pwm of each thruster, then the tilt of
    each gimbal) has ``2 * num_thrusters`` values in [-1, 1]. A custom mode
    takes the bounds that its mode controller declares.

    Args:
        flight_mode (int): the flight mode of the vehicle.
        num_thrusters (int): the thruster count of the vehicle.
        mode_controllers (Sequence[ModeControllerConfig]): the custom modes of
            the vehicle.

    Returns:
        SetpointBounds: the bounds of each action value.

    Raises:
        ValueError: if mode 0 is asked of an airship that does not have 2
            thrusters, or a custom mode declares no bounds.
    """
    if flight_mode == 0:
        if num_thrusters != 2:
            raise ValueError(
                f"`flight_mode` ({flight_mode}) is the [forward, yaw, climb] "
                f"mixer of a two-thruster airship, but the vehicle has "
                f"{num_thrusters} thrusters; use `flight_mode` -1."
            )
        return SetpointBounds(low=[-1.0] * 3, high=[1.0] * 3)
    if flight_mode == -1:
        size = 2 * num_thrusters
        return SetpointBounds(low=[-1.0] * size, high=[1.0] * size)
    return custom_mode_bounds(flight_mode, mode_controllers, "airship")
