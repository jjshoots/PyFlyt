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
from PyFlyt.core.components.buoyancy import BuoyancyConfig, BuoyancySpec
from PyFlyt.core.components.gimbals import GimbalsConfig, GimbalSpec
from PyFlyt.core.components.lifting_surfaces import LiftingSurfaceSpec
from PyFlyt.core.components.motors import RotorsConfig, RotorSpec
from PyFlyt.core.vehicles.airship import AirshipConfig
from PyFlyt.core.vehicles.controllers.pid import PIDGains
from PyFlyt.core.vehicles.controllers.quadx_cascade import QuadXCascadeConfig
from PyFlyt.core.vehicles.multirotor import (
    GeometryMixerConfig,
    MultirotorConfig,
    SignMixerConfig,
)
from PyFlyt.core.vehicles.quadplane import QuadplaneConfig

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
# retune) its own controller. The assert narrows the attribute access *before*
# binding, so `_CASCADE` is non-optional even when read inside a function body
# (a module-level assert on the name alone would not narrow across that scope).
assert QUADX_CF2X.controller is not None
_CASCADE = QUADX_CF2X.controller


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


# ===========================================================================
# quadplane VTOL — a lift-rotor multirotor fused with a fixed wing
# ===========================================================================
# Built on the bundled quadplane URDF (link map: cruise motor link 0; surfaces
# horizontal tail 1, vertical tail 2, left aileron 3, right aileron 4, main wing
# 5; lift rotors 7-10). The four lift rotors carry a bigger rotor than the cf2x
# (~12 N peak each, ~2:1 thrust-to-weight over the ~2.35 kg airframe) and are
# flown in hover by the same cascade + geometry mixer as any multirotor; the
# cruise rotor (thrust forward, +y) and the aerodynamic surfaces provide
# wing-borne flight, driven through mode -1.

_QP_LIFT_THRUST_COEF = 8.3e-8
_QP_CRUISE_THRUST_COEF = 1.0e-7
_QP_TORQUE_COEF = 2.5e-9
_QP_MAX_RPM = 12000.0

# lift rotors: links 7-10 in diagonal co-rotating pairs ({7,8}=+, {9,10}=-),
# thrust up; the geometry mixer derives the hover allocation from their layout
_QP_LIFT_SPINS = ((7, 1), (8, 1), (9, -1), (10, -1))


def _quadplane_lift_rotors() -> list[RotorSpec]:
    """Builds the four vertical lift rotors for the quadplane.

    Returns:
        list[RotorSpec]: the lift rotors, one per URDF prop link.
    """
    return [
        RotorSpec(
            link_id=link_id,
            thrust_coef=_QP_LIFT_THRUST_COEF,
            torque_coef=spin * _QP_TORQUE_COEF,
            max_rpm=_QP_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(0.0, 0.0, 1.0),
        )
        for link_id, spin in _QP_LIFT_SPINS
    ]


def _quadplane_surface(link_id: int, lifting_unit, chord, span, deflection_limit):
    """Builds one quadplane lifting surface, travelling along +y (nose forward).

    Args:
        link_id (int): URDF link the surface's forces act on.
        lifting_unit (tuple): unit vector along which lift acts, link frame.
        chord (float): chord length, meters.
        span (float): span length, meters.
        deflection_limit (float): maximum flap deflection, degrees.

    Returns:
        LiftingSurfaceSpec: the surface spec.
    """
    return LiftingSurfaceSpec(
        link_id=link_id,
        lifting_unit=lifting_unit,
        forward_unit=(0.0, 1.0, 0.0),
        Cl_alpha_2D=6.283,
        chord=chord,
        span=span,
        flap_to_chord=0.3,
        eta=0.65,
        alpha_0_base=0.0,
        alpha_stall_P_base=12.0,
        alpha_stall_N_base=-12.0,
        Cd_0=0.01,
        deflection_limit=deflection_limit,
        tau=0.05,
    )


QUADPLANE_DEFAULT: QuadplaneConfig = QuadplaneConfig(
    urdf_path="vehicles/quadplane/quadplane.urdf",
    control_hz=120,
    lift_rotors=_quadplane_lift_rotors(),
    # single forward pusher on link 0, thrust along +y (nose direction)
    cruise_rotors=[
        RotorSpec(
            link_id=0,
            thrust_coef=_QP_CRUISE_THRUST_COEF,
            torque_coef=_QP_TORQUE_COEF,
            max_rpm=_QP_MAX_RPM,
            tau=0.01,
            noise_ratio=0.02,
            thrust_unit=(0.0, 1.0, 0.0),
        )
    ],
    # main wing + horizontal/vertical tails + ailerons; lift up (+z) except the
    # vertical tail which lifts sideways (+x), all travelling forward along +y
    surfaces=[
        _quadplane_surface(5, (0.0, 0.0, 1.0), chord=0.3, span=1.8, deflection_limit=0.0),
        _quadplane_surface(1, (0.0, 0.0, 1.0), chord=0.3, span=0.6, deflection_limit=20.0),
        _quadplane_surface(2, (1.0, 0.0, 0.0), chord=0.3, span=0.3, deflection_limit=20.0),
        _quadplane_surface(3, (0.0, 0.0, 1.0), chord=0.3, span=0.3, deflection_limit=30.0),
        _quadplane_surface(4, (0.0, 0.0, 1.0), chord=0.3, span=0.3, deflection_limit=30.0),
    ],
    # the hover allocation is derived from the lift-rotor geometry
    hover_mixer=GeometryMixerConfig(),
    hover_controller=_CASCADE.model_copy(deep=True),
)
"""A quadplane VTOL: 4 lift rotors + 1 cruise pusher + a fixed wing, one config."""


# ===========================================================================
# airship: a lighter-than-air, thrust-vectored blimp
# ===========================================================================

# envelope geometry from tools/generate_airship.py (the URDF source of truth):
# a cylinder R=0.5, L=2.4 along +x -> volume 1.885 m^3. Links: envelope=0,
# nose=1, tail=2 (fore/aft drag stations), thrusterL=3 (+y), thrusterR=4 (-y).
# Near-neutral buoyancy (net +0.09 N).
_AIRSHIP_VOLUME = 1.885
_AIRSHIP_THRUST_COEF = 1.0e-6
# a thruster's reaction torque is negligible for an airship; keep it small so
# differential-thrust yaw does not couple into roll when the two thruster
# throttles differ (their opposite spins only cancel at equal throttle)
_AIRSHIP_TORQUE_COEF = 1.0e-9
_AIRSHIP_MAX_THRUST = 5.0  # newtons per thruster at full pwm
_AIRSHIP_MAX_RPM = math.sqrt(_AIRSHIP_MAX_THRUST / _AIRSHIP_THRUST_COEF)


def _airship_thruster(link_id: int, spin: int) -> RotorSpec:
    """A forward-facing gimballed thruster on the gondola.

    Args:
        link_id (int): URDF link the thruster is mounted on.
        spin (int): reaction-torque sign; the two thrusters spin oppositely so
            their (tiny) roll reaction torques cancel.

    Returns:
        RotorSpec: the thruster spec.
    """
    return RotorSpec(
        link_id=link_id,
        thrust_coef=_AIRSHIP_THRUST_COEF,
        torque_coef=spin * _AIRSHIP_TORQUE_COEF,
        max_rpm=_AIRSHIP_MAX_RPM,
        tau=0.1,  # airship thrusters spool slowly
        noise_ratio=0.0,
        thrust_unit=(1.0, 0.0, 0.0),
    )


def _airship_gimbal() -> GimbalSpec:
    """A single-axis thrust-vectoring gimbal (tilt forward thrust toward +z).

    Returns:
        GimbalSpec: the gimbal spec; axis 1 tilts +x thrust up (for climb),
            axis 2 is orthogonal but unused (zero range).
    """
    return GimbalSpec(
        gimbal_unit_1=(0.0, -1.0, 0.0),  # +cmd rotates +x thrust toward +z
        gimbal_unit_2=(0.0, 0.0, 1.0),  # orthogonal, held fixed
        gimbal_tau=0.05,
        gimbal_range_degrees=(60.0, 0.0),
    )


AIRSHIP_DEFAULT: AirshipConfig = AirshipConfig(
    urdf_path="vehicles/airship/airship.urdf",
    control_hz=120,
    start_pos=(0.0, 0.0, 5.0),
    # the buoyant envelope (link 0): static lift from displaced sea-level air
    envelope=BuoyancyConfig(
        bodies=[BuoyancySpec(link_id=0, volume=_AIRSHIP_VOLUME)],
        fluid_density=1.225,
        gravity=9.81,
    ),
    # aerodynamic drag split fore/aft (links 1, 2) so the long body damps pitch
    # and yaw; each station carries half the envelope's areas. Streamlined along
    # +x, bluff broadside.
    bodies=BoringBodiesConfig(
        bodies=[
            BoringBodySpec(
                link_id=1,
                drag_coefs=(0.1, 0.5, 0.5),
                normal_areas=(0.3927, 1.2, 1.2),
            ),
            BoringBodySpec(
                link_id=2,
                drag_coefs=(0.1, 0.5, 0.5),
                normal_areas=(0.3927, 1.2, 1.2),
            ),
        ]
    ),
    # two gondola thrusters (links 3, 4), counter-spinning to cancel reaction
    thrusters=RotorsConfig(rotors=[_airship_thruster(3, +1), _airship_thruster(4, -1)]),
    # one vectoring gimbal per thruster
    gimbal=GimbalsConfig(gimbals=[_airship_gimbal(), _airship_gimbal()]),
)
"""A near-neutrally-buoyant, thrust-vectored airship, one config."""


# one import point for every bundled preset
from PyFlyt.core.vehicles.fixedwing import ACROWING as ACROWING  # noqa: E402
from PyFlyt.core.vehicles.fixedwing import (  # noqa: E402
    FIXEDWING_DEFAULT as FIXEDWING_DEFAULT,
)
from PyFlyt.core.vehicles.rocket import ROCKET_DEFAULT as ROCKET_DEFAULT  # noqa: E402
