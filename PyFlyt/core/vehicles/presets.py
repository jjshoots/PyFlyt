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
from PyFlyt.core.vehicles.multirotor import MultirotorConfig, SignMixerConfig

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

# one import point for every bundled preset
from PyFlyt.core.vehicles.fixedwing import ACROWING as ACROWING  # noqa: E402
from PyFlyt.core.vehicles.fixedwing import (  # noqa: E402
    FIXEDWING_DEFAULT as FIXEDWING_DEFAULT,
)
from PyFlyt.core.vehicles.rocket import ROCKET_DEFAULT as ROCKET_DEFAULT  # noqa: E402
