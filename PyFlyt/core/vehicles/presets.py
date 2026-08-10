"""Ready-made vehicle configs reproducing PyFlyt 1.0's bundled drones.

Each constant here is a :class:`~PyFlyt.core.vehicles.multirotor.MultirotorConfig`
(or sibling) whose every field is chosen to bit-match the corresponding 1.0
drone loaded from its YAML. :data:`QUADX_CF2X` is the 2.0 equivalent of
``drone_type="quadx"`` on the ``cf2x`` model: same URDF, same motor/drag
constants, same hand-written motor mixer, and the same cascaded PID gains.
"""

from __future__ import annotations

import math

from PyFlyt.core.components.boring_bodies import BoringBodiesConfig, BoringBodySpec
from PyFlyt.core.components.motors import RotorSpec
from PyFlyt.core.vehicles.controllers.pid import PIDGains
from PyFlyt.core.vehicles.controllers.quadx_cascade import QuadXCascadeConfig
from PyFlyt.core.vehicles.multirotor import (
    GeometryMixerConfig,
    MultirotorConfig,
    SignMixerConfig,
)

# motor constants from models/vehicles/cf2x/cf2x.yaml (motor_params)
_TOTAL_THRUST = 2.0
_THRUST_COEF = 3.16e-10
_TORQUE_COEF = 7.94e-12
_MAX_RPM = math.sqrt(_TOTAL_THRUST / (4 * _THRUST_COEF))

QUADX_CF2X: MultirotorConfig = MultirotorConfig(
    urdf_path="vehicles/cf2x/cf2x.urdf",
    control_hz=120,
    # four rotors in the PX4 quad-X layout; torque signs are [-, -, +, +]
    rotors=[
        RotorSpec(
            link_id=0,
            thrust_coef=_THRUST_COEF,
            torque_coef=-_TORQUE_COEF,
            max_rpm=_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(0.0, 0.0, 1.0),
        ),
        RotorSpec(
            link_id=1,
            thrust_coef=_THRUST_COEF,
            torque_coef=-_TORQUE_COEF,
            max_rpm=_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(0.0, 0.0, 1.0),
        ),
        RotorSpec(
            link_id=2,
            thrust_coef=_THRUST_COEF,
            torque_coef=+_TORQUE_COEF,
            max_rpm=_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(0.0, 0.0, 1.0),
        ),
        RotorSpec(
            link_id=3,
            thrust_coef=_THRUST_COEF,
            torque_coef=+_TORQUE_COEF,
            max_rpm=_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(0.0, 0.0, 1.0),
        ),
    ],
    # 1.0's hand-written motor_map, one (roll, pitch, yaw, thrust) row per rotor
    mixer=SignMixerConfig(
        matrix=(
            (-1.0, -1.0, -1.0, +1.0),
            (+1.0, +1.0, -1.0, +1.0),
            (+1.0, -1.0, +1.0, +1.0),
            (-1.0, +1.0, +1.0, +1.0),
        )
    ),
    # cascaded PID gains from cf2x.yaml (control_params); z loops are 1-tuples
    controller=QuadXCascadeConfig(
        ang_vel=PIDGains(
            kp=(4.0e-2, 4.0e-2, 8.0e-2),
            ki=(5.0e-7, 5.0e-7, 2.7e-4),
            kd=(1.0e-4, 1.0e-4, 0.0),
            lim=(1.0, 1.0, 1.0),
        ),
        ang_pos=PIDGains(
            kp=(2.0, 2.0, 2.0),
            ki=(0.0, 0.0, 0.0),
            kd=(0.0, 0.0, 0.0),
            lim=(3.0, 3.0, 3.0),
        ),
        lin_vel=PIDGains(
            kp=(0.8, 0.8),
            ki=(0.3, 0.3),
            kd=(0.5, 0.5),
            lim=(0.4, 0.4),
        ),
        lin_pos=PIDGains(
            kp=(1.0, 1.0),
            ki=(0.0, 0.0),
            kd=(0.0, 0.0),
            lim=(2.0, 2.0),
        ),
        z_pos=PIDGains(kp=(1.0,), ki=(0.0,), kd=(0.0,), lim=(1.0,)),
        z_vel=PIDGains(kp=(2.0,), ki=(0.5,), kd=(0.05,), lim=(1.0,)),
    ),
    # main-body drag: 1.0's BoringBodies on link 4 (drag_params)
    body=BoringBodiesConfig(
        bodies=[
            BoringBodySpec(
                link_id=4,
                drag_coefs=(3.0, 3.0, 3.0),
                normal_areas=(4.0e-4, 4.0e-4, 4.0e-4),
            )
        ]
    ),
    # 1.0's drag_coef_pqr pseudo rotational drag
    rotational_drag_coef=1.0e-4,
)
"""The CrazyFlie 2.x in the quad-X configuration — 2.0 twin of 1.0's ``quadx``."""


# ===========================================================================
# generic multirotor frames — the mixer is *derived* from URDF geometry
# ===========================================================================
# One vehicle class, four airframes. Each shares the cf2x rotor model (~0.5 N
# peak thrust per rotor) and the same cascaded-PID gains as a stabilising
# starting point; what differs is only geometry (the URDF) and rotor
# count/spin. Every frame uses a GeometryMixerConfig, so its control allocation
# is *derived* from the rotor link positions in the URDF rather than
# hand-written — the config is the airframe. A hexrotor is not new code, it is
# new data. The spin patterns below match the ordering emitted by
# ``tools/generate_multirotor_frames.py``, the source of truth for the geometry.

# the shared cascade gains, deep-copied per frame so each owns (and can later
# retune) its own controller
_CASCADE = QUADX_CF2X.controller
assert _CASCADE is not None


def _frame_rotors(spins: tuple[int, ...]) -> list[RotorSpec]:
    """Builds a uniform rotor list from a per-rotor spin (torque-sign) pattern.

    Every rotor shares the cf2x rotor model and points thrust up ``+z``; only
    the reaction-torque sign (spin direction) varies, per ``spins``. The list
    index is the URDF ``prop{i}_link`` id, so order must match the generator.

    Args:
        spins (tuple[int, ...]): per-rotor spin sign (+1 / -1); its length is
            the rotor count.

    Returns:
        list[RotorSpec]: the rotors, in URDF link order.
    """
    return [
        RotorSpec(
            link_id=i,
            thrust_coef=_THRUST_COEF,
            torque_coef=spin * _TORQUE_COEF,
            max_rpm=_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(0.0, 0.0, 1.0),
        )
        for i, spin in enumerate(spins)
    ]


def _frame_config(name: str, spins: tuple[int, ...]) -> MultirotorConfig:
    """Builds a geometry-mixed multirotor preset for a bundled frame URDF.

    Args:
        name (str): frame name; selects ``vehicles/<name>/<name>.urdf``.
        spins (tuple[int, ...]): per-rotor spin pattern, in URDF link order.

    Returns:
        MultirotorConfig: the ready-to-fly preset.
    """
    return MultirotorConfig(
        urdf_path=f"vehicles/{name}/{name}.urdf",
        control_hz=120,
        rotors=_frame_rotors(spins),
        # the control allocation is derived from the URDF's rotor geometry
        mixer=GeometryMixerConfig(),
        controller=_CASCADE.model_copy(deep=True),
        # light main-body drag on the frame's drag_body link (index == rotor count)
        body=BoringBodiesConfig(
            bodies=[
                BoringBodySpec(
                    link_id=len(spins),
                    drag_coefs=(3.0, 3.0, 3.0),
                    normal_areas=(1.0e-3, 1.0e-3, 1.0e-3),
                )
            ]
        ),
        rotational_drag_coef=1.0e-4,
    )


HEX_X: MultirotorConfig = _frame_config("hex_x", (1, -1, 1, -1, 1, -1))
"""Hexrotor in the X layout — 6 coplanar rotors, alternating spin."""

OCT_X: MultirotorConfig = _frame_config("oct_x", (1, -1, 1, -1, 1, -1, 1, -1))
"""Octorotor in the X layout — 8 coplanar rotors, alternating spin."""

COAX_X8: MultirotorConfig = _frame_config("coax_x8", (1, -1, -1, 1, 1, -1, -1, 1))
"""Coaxial X8 — 4 quad-X arms, each a counter-rotating coaxial rotor pair."""

Y6: MultirotorConfig = _frame_config("y6", (1, -1, -1, 1, 1, -1))
"""Y6 tricopter — 3 arms (one forward), each a counter-rotating coaxial pair."""


# one import point for every bundled preset
from PyFlyt.core.vehicles.fixedwing import ACROWING as ACROWING  # noqa: E402
from PyFlyt.core.vehicles.fixedwing import (  # noqa: E402
    FIXEDWING_DEFAULT as FIXEDWING_DEFAULT,
)
from PyFlyt.core.vehicles.rocket import ROCKET_DEFAULT as ROCKET_DEFAULT  # noqa: E402
