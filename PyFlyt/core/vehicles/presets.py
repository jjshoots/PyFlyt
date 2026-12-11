"""Ready-made vehicle configs: every bundled preset, built by a typed function.

Each preset is a builder function returning a fresh config (``quadx_cf2x()``),
plus an ``UPPER_SNAKE`` constant holding one built instance
(:data:`QUADX_CF2X`). Configs are frozen, so the constant is safe to share and
is what the environments use as a default argument; call the builder, or
``.replace(...)`` the constant, to derive a variation.

The 1.0 vehicles (:data:`QUADX_CF2X`, :data:`FIXEDWING_DEFAULT`,
:data:`ACROWING`, :data:`ROCKET_DEFAULT`) are chosen field for field to
bit-match the corresponding 1.0 drone as it was loaded from its YAML: same
URDF, same motor/aero constants, same mixing tables, and the same cascaded PID
gains. The cascade adds a hover-thrust feedforward to its height loops, which
1.0 lacked, so a multirotor flown in modes 1 to 7 does not fly the 1.0 path.
"""

from __future__ import annotations

import math

from PyFlyt.base.randomize import Randomizer, ScaledConfig
from PyFlyt.base.types import UnitVec3
from PyFlyt.core.components.boosters import BoostersConfig, BoosterSpec
from PyFlyt.core.components.boring_bodies import BoringBodiesConfig, BoringBodySpec
from PyFlyt.core.components.buoyancy import BuoyancyConfig, BuoyancySpec
from PyFlyt.core.components.gimbals import GimbalsConfig, GimbalSpec
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfacesConfig,
    LiftingSurfaceSpec,
)
from PyFlyt.core.components.motors import RotorsConfig, RotorSpec
from PyFlyt.core.vehicles.airship import AirshipConfig
from PyFlyt.core.vehicles.controllers.pid import PIDConfig
from PyFlyt.core.vehicles.controllers.quadx_cascade import QuadXCascadeConfig
from PyFlyt.core.vehicles.fixedwing import FixedwingConfig
from PyFlyt.core.vehicles.multirotor import (
    GeometryMixerConfig,
    MultirotorConfig,
    SignMixerConfig,
)
from PyFlyt.core.vehicles.quadplane import QuadplaneConfig
from PyFlyt.core.vehicles.rocket import RocketConfig

# ===========================================================================
# quadrotor-X on the cf2x airframe
# ===========================================================================

# motor constants from the PyFlyt 1.0 cf2x.yaml (motor_params)
_TOTAL_THRUST = 2.0
_THRUST_COEF = 3.16e-10
_TORQUE_COEF = 7.94e-12
_MAX_RPM = math.sqrt(_TOTAL_THRUST / (4 * _THRUST_COEF))


def _cf2x_rotor(link_id: int, spin: int) -> RotorSpec:
    """Builds one rotor of the shared cf2x rotor model, thrusting up ``+z``.

    Args:
        link_id (int): URDF link the rotor is mounted on.
        spin (int): reaction-torque sign (+1 / -1), the rotor's spin direction.

    Returns:
        RotorSpec: the rotor spec.
    """
    return RotorSpec(
        link_id=link_id,
        thrust_coef=_THRUST_COEF,
        torque_coef=spin * _TORQUE_COEF,
        max_rpm=_MAX_RPM,
        tau=0.01,
        noise_ratio=0.02,
        thrust_unit=(0.0, 0.0, 1.0),
    )


def _quadx_cascade() -> QuadXCascadeConfig:
    """Builds the cf2x cascaded PID controller, shared by every multirotor preset.

    The gains are from the PyFlyt 1.0 cf2x.yaml (control_params); the z loops
    are 1-tuples.

    Returns:
        QuadXCascadeConfig: the cascade controller config.
    """
    return QuadXCascadeConfig(
        ang_vel=PIDConfig(
            kp=(4.0e-2, 4.0e-2, 8.0e-2),
            ki=(5.0e-7, 5.0e-7, 2.7e-4),
            kd=(1.0e-4, 1.0e-4, 0.0),
            lim=(1.0, 1.0, 1.0),
        ),
        ang_pos=PIDConfig(
            kp=(2.0, 2.0, 2.0),
            ki=(0.0, 0.0, 0.0),
            kd=(0.0, 0.0, 0.0),
            lim=(3.0, 3.0, 3.0),
        ),
        lin_vel=PIDConfig(
            kp=(0.8, 0.8),
            ki=(0.3, 0.3),
            kd=(0.5, 0.5),
            lim=(0.4, 0.4),
        ),
        lin_pos=PIDConfig(
            kp=(1.0, 1.0),
            ki=(0.0, 0.0),
            kd=(0.0, 0.0),
            lim=(2.0, 2.0),
        ),
        z_pos=PIDConfig(kp=(1.0,), ki=(0.0,), kd=(0.0,), lim=(1.0,)),
        z_vel=PIDConfig(kp=(2.0,), ki=(0.5,), kd=(0.05,), lim=(1.0,)),
    )


def quadx_cf2x() -> MultirotorConfig:
    """Builds the Crazyflie 2.x in the quad-X configuration.

    Four rotors in an X, as the Bitcraze Crazyflie 2.x nano quadrotor
    (model ``cf2x``). It has the parameters of the PyFlyt 1.0 vehicle that
    ``drone_type="quadx"`` loaded, field for field.

    Returns:
        MultirotorConfig: the preset.
    """
    return MultirotorConfig(
        urdf_path="vehicles/cf2x/cf2x.urdf",
        control_hz=120,
        # four rotors in the PX4 quad-X layout; torque signs are [-, -, +, +]
        rotors=RotorsConfig(
            rotors=[
                _cf2x_rotor(0, -1),
                _cf2x_rotor(1, -1),
                _cf2x_rotor(2, +1),
                _cf2x_rotor(3, +1),
            ]
        ),
        # 1.0's hand-written motor_map, one (roll, pitch, yaw, thrust) row per rotor
        mixer=SignMixerConfig(
            matrix=(
                (-1.0, -1.0, -1.0, +1.0),
                (+1.0, +1.0, -1.0, +1.0),
                (+1.0, -1.0, +1.0, +1.0),
                (-1.0, +1.0, +1.0, +1.0),
            )
        ),
        controller=_quadx_cascade(),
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


QUADX_CF2X: MultirotorConfig = quadx_cf2x()
"""The Crazyflie 2.x in the quad-X configuration: the parameters of PyFlyt 1.0's ``quadx``."""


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


def _frame_config(name: str, spins: tuple[int, ...]) -> MultirotorConfig:
    """Builds a geometry-mixed multirotor preset for a bundled frame URDF.

    Every rotor shares the cf2x rotor model and points thrust up ``+z``; only
    the reaction-torque sign (spin direction) varies, per ``spins``. The index
    into ``spins`` is the URDF ``prop{i}_link`` id, so its order must match the
    generator.

    Args:
        name (str): frame name; selects ``vehicles/<name>/<name>.urdf``.
        spins (tuple[int, ...]): per-rotor spin sign (+1 / -1), in URDF link
            order; its length is the rotor count.

    Returns:
        MultirotorConfig: the ready-to-fly preset.
    """
    return MultirotorConfig(
        urdf_path=f"vehicles/{name}/{name}.urdf",
        control_hz=120,
        rotors=RotorsConfig(
            rotors=[_cf2x_rotor(i, spin) for i, spin in enumerate(spins)]
        ),
        # the control allocation is derived from the URDF's rotor geometry
        mixer=GeometryMixerConfig(),
        controller=_quadx_cascade(),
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


def hex_x() -> MultirotorConfig:
    """Builds the hexrotor in the X layout: 6 coplanar rotors, alternating spin.

    Returns:
        MultirotorConfig: the preset.
    """
    return _frame_config("hex_x", (1, -1, 1, -1, 1, -1))


def oct_x() -> MultirotorConfig:
    """Builds the octorotor in the X layout: 8 coplanar rotors, alternating spin.

    Returns:
        MultirotorConfig: the preset.
    """
    return _frame_config("oct_x", (1, -1, 1, -1, 1, -1, 1, -1))


def coax_x8() -> MultirotorConfig:
    """Builds the coaxial X8: 4 quad-X arms, each a counter-rotating rotor pair.

    Returns:
        MultirotorConfig: the preset.
    """
    return _frame_config("coax_x8", (1, -1, -1, 1, 1, -1, -1, 1))


def y6() -> MultirotorConfig:
    """Builds the Y6: 3 arms, each a counter-rotating coaxial rotor pair.

    The arms are at 90, 210 and 330 degrees counterclockwise from the body
    ``+x`` (nose) axis: one arm points along ``+y``, and no arm points forward.

    Returns:
        MultirotorConfig: the preset.
    """
    return _frame_config("y6", (1, -1, -1, 1, 1, -1))


HEX_X: MultirotorConfig = hex_x()
"""Hexrotor in the X layout — 6 coplanar rotors, alternating spin."""

OCT_X: MultirotorConfig = oct_x()
"""Octorotor in the X layout — 8 coplanar rotors, alternating spin."""

COAX_X8: MultirotorConfig = coax_x8()
"""Coaxial X8 — 4 quad-X arms, each a counter-rotating coaxial rotor pair."""

Y6: MultirotorConfig = y6()
"""Y6 tricopter — 3 arms at 90, 210 and 330 degrees from the nose, each a counter-rotating coaxial pair."""


def morphology_frames() -> tuple[Randomizer[MultirotorConfig], ...]:
    """Builds a vehicle pool: five multirotor presets, one rule set.

    Each preset is randomized by the same rules: the thrust coefficient of
    each rotor (x0.9 to x1.1), the motor time constant of each rotor (x0.8 to
    x1.2) and the rotational drag (x0.5 to x1.5).

    Returns:
        tuple[Randomizer[MultirotorConfig], ...]: in this order, which fixes
            the pool index of each vehicle: `QUADX_CF2X`, `HEX_X`, `OCT_X`,
            `COAX_X8`, `Y6`.
    """
    return tuple(
        Randomizer[MultirotorConfig](
            base=frame,
            rules={
                "rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1),
                "rotors.rotors.*.tau": ScaledConfig(low=0.8, high=1.2),
                "rotational_drag_coef": ScaledConfig(low=0.5, high=1.5),
            },
        )
        for frame in (QUADX_CF2X, HEX_X, OCT_X, COAX_X8, Y6)
    )


MORPHOLOGY_FRAMES: tuple[Randomizer[MultirotorConfig], ...] = morphology_frames()
"""A vehicle pool of five randomized multirotors with 4 to 8 rotors; the default
`vehicle_pool` of the multirotor waypoints env."""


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


def _quadplane_lift_rotors() -> RotorsConfig:
    """Builds the four vertical lift rotors for the quadplane.

    Returns:
        RotorsConfig: the lift rotors, one per URDF prop link.
    """
    return RotorsConfig(
        rotors=[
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
    )


def _quadplane_surface(
    link_id: int,
    lifting_unit: UnitVec3,
    chord: float,
    span: float,
    deflection_limit: float,
) -> LiftingSurfaceSpec:
    """Builds one quadplane lifting surface, travelling along +y (nose forward).

    Args:
        link_id (int): URDF link the surface's forces act on.
        lifting_unit (UnitVec3): unit vector along which lift acts, link frame.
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


def quadplane_default() -> QuadplaneConfig:
    """Builds the quadplane VTOL: 4 lift rotors, 1 cruise pusher, a fixed wing.

    Returns:
        QuadplaneConfig: the preset.
    """
    return QuadplaneConfig(
        urdf_path="vehicles/quadplane/quadplane.urdf",
        control_hz=120,
        lift_rotors=_quadplane_lift_rotors(),
        # single forward pusher on link 0, thrust along +y (nose direction)
        cruise_rotors=RotorsConfig(
            rotors=[
                RotorSpec(
                    link_id=0,
                    thrust_coef=_QP_CRUISE_THRUST_COEF,
                    torque_coef=_QP_TORQUE_COEF,
                    max_rpm=_QP_MAX_RPM,
                    tau=0.01,
                    noise_ratio=0.02,
                    thrust_unit=(0.0, 1.0, 0.0),
                )
            ]
        ),
        # main wing + horizontal/vertical tails + ailerons; lift up (+z) except
        # the vertical tail which lifts sideways (+x), all travelling forward
        # along +y
        surfaces=LiftingSurfacesConfig(
            surfaces=[
                _quadplane_surface(
                    5, (0.0, 0.0, 1.0), chord=0.3, span=1.8, deflection_limit=0.0
                ),
                _quadplane_surface(
                    1, (0.0, 0.0, 1.0), chord=0.3, span=0.6, deflection_limit=20.0
                ),
                _quadplane_surface(
                    2, (1.0, 0.0, 0.0), chord=0.3, span=0.3, deflection_limit=20.0
                ),
                _quadplane_surface(
                    3, (0.0, 0.0, 1.0), chord=0.3, span=0.3, deflection_limit=30.0
                ),
                _quadplane_surface(
                    4, (0.0, 0.0, 1.0), chord=0.3, span=0.3, deflection_limit=30.0
                ),
            ]
        ),
        # the hover allocation is derived from the lift-rotor geometry
        hover_mixer=GeometryMixerConfig(),
        hover_controller=_quadx_cascade(),
    )


QUADPLANE_DEFAULT: QuadplaneConfig = quadplane_default()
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


def airship_default() -> AirshipConfig:
    """Builds the near-neutrally-buoyant, thrust-vectored airship.

    Returns:
        AirshipConfig: the preset.
    """
    return AirshipConfig(
        urdf_path="vehicles/airship/airship.urdf",
        control_hz=120,
        # the buoyant envelope (link 0): static lift from displaced sea-level air
        envelope=BuoyancyConfig(
            bodies=[BuoyancySpec(link_id=0, volume=_AIRSHIP_VOLUME)],
            fluid_density=1.225,
            gravity=9.81,
        ),
        # aerodynamic drag split fore/aft (links 1, 2) so the long body damps
        # pitch and yaw; each station carries half the envelope's areas.
        # Streamlined along +x, bluff broadside.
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
        thrusters=RotorsConfig(
            rotors=[_airship_thruster(3, +1), _airship_thruster(4, -1)]
        ),
        # one vectoring gimbal per thruster
        gimbal=GimbalsConfig(gimbals=[_airship_gimbal(), _airship_gimbal()]),
    )


AIRSHIP_DEFAULT: AirshipConfig = airship_default()
"""A near-neutrally-buoyant, thrust-vectored airship, one config."""


# ===========================================================================
# fixed-wing planes
# ===========================================================================

# mode-0 actuation map shared by both bundled planes; one (channel, sign) pair
# per actuator in actuation order: LeftAil, RightAil, HorTail, VertTail,
# MainWing, Motor. Channels index the compact [roll, pitch, yaw, thrust]
# command. This fuses 1.0's `surface_assist_ids = [0, 0, 1, 2, 1, 3]` and
# `surface_assist_signs = [1, -1, 1, -1, -1, 1]`.
_FW_ACTUATION_MAP: tuple[tuple[int, float], ...] = (
    (0, +1.0),  # left aileron   <- +roll
    (0, -1.0),  # right aileron  <- -roll
    (1, +1.0),  # horizontal tail <- +pitch
    (2, -1.0),  # vertical tail  <- -yaw
    (1, -1.0),  # main wing      <- -pitch
    (3, +1.0),  # motor          <- +thrust
)

# motor constants from the PyFlyt 1.0 fixedwing.yaml (motor_params);
# max_rpm derived as 1.0 does: sqrt(total_thrust / thrust_coef) for one motor.
_FW_THRUST_COEF = 3.16e-10
_FW_TORQUE_COEF = 7.94e-12
_FW_TOTAL_THRUST = 18.0
# motor constants from the PyFlyt 1.0 acrowing.yaml (motor_params).
_ACRO_TOTAL_THRUST = 30.0


def _plane_surface(
    link_id: int,
    lifting_unit: UnitVec3,
    chord: float,
    span: float,
    flap_to_chord: float,
    alpha_0_base: float,
    alpha_stall_P_base: float,
    alpha_stall_N_base: float,
    deflection_limit: float,
) -> LiftingSurfaceSpec:
    """Builds one lifting surface of a bundled plane, travelling along +x.

    Args:
        link_id (int): URDF link the surface's forces act on.
        lifting_unit (UnitVec3): unit vector along which lift acts, link frame.
        chord (float): chord length, meters.
        span (float): span length, meters.
        flap_to_chord (float): ratio of the surface that is an actuated flap.
        alpha_0_base (float): zero-lift angle-of-attack, degrees.
        alpha_stall_P_base (float): positive stall angle, degrees.
        alpha_stall_N_base (float): negative stall angle, degrees.
        deflection_limit (float): maximum flap deflection, degrees.

    Returns:
        LiftingSurfaceSpec: the surface spec.
    """
    return LiftingSurfaceSpec(
        link_id=link_id,
        lifting_unit=lifting_unit,
        forward_unit=(1.0, 0.0, 0.0),
        Cl_alpha_2D=6.283,
        chord=chord,
        span=span,
        flap_to_chord=flap_to_chord,
        eta=0.65,
        alpha_0_base=alpha_0_base,
        alpha_stall_P_base=alpha_stall_P_base,
        alpha_stall_N_base=alpha_stall_N_base,
        Cd_0=0.01,
        deflection_limit=deflection_limit,
        tau=0.05,
    )


def _plane_motor(total_thrust: float) -> RotorsConfig:
    """Builds the single pusher motor on link 0, thrusting along +x.

    Args:
        total_thrust (float): the motor's peak thrust, newtons; ``max_rpm`` is
            derived from it as 1.0 does, ``sqrt(total_thrust / thrust_coef)``.

    Returns:
        RotorsConfig: the one-motor array.
    """
    return RotorsConfig(
        rotors=[
            RotorSpec(
                link_id=0,
                thrust_coef=_FW_THRUST_COEF,
                torque_coef=_FW_TORQUE_COEF,
                max_rpm=math.sqrt(total_thrust / _FW_THRUST_COEF),
                tau=0.01,
                noise_ratio=0.02,
                thrust_unit=(1.0, 0.0, 0.0),
            )
        ]
    )


def fixedwing_default() -> FixedwingConfig:
    """Builds the default fixed-wing plane, with the parameters of PyFlyt 1.0's ``fixedwing``.

    Returns:
        FixedwingConfig: the preset.
    """
    up: UnitVec3 = (0.0, 0.0, 1.0)
    side: UnitVec3 = (0.0, 1.0, 0.0)
    return FixedwingConfig(
        urdf_path="vehicles/fixedwing/fixedwing.urdf",
        control_hz=120,
        # surfaces in 1.0's actuation order: left aileron (link 3), right
        # aileron (link 4), horizontal tail (link 1), vertical tail (link 2),
        # main wing (link 5). Per-surface params baked from the PyFlyt 1.0 fixedwing.yaml.
        surfaces=LiftingSurfacesConfig(
            surfaces=[
                _plane_surface(3, up, 0.3, 0.3, 0.3, -2.0, 14.0, -9.0, 30.0),
                _plane_surface(4, up, 0.3, 0.3, 0.3, -2.0, 14.0, -9.0, 30.0),
                _plane_surface(1, up, 0.2, 0.625, 0.3, 0.0, 9.0, -9.0, 20.0),
                _plane_surface(2, side, 0.2, 0.312, 0.3, 0.0, 9.0, -9.0, 20.0),
                _plane_surface(5, up, 0.3, 1.6, 0.3, -2.0, 14.0, -9.0, 0.0),
            ]
        ),
        rotors=_plane_motor(_FW_TOTAL_THRUST),
        actuation_map=_FW_ACTUATION_MAP,
    )


def acrowing() -> FixedwingConfig:
    """Builds the aerobatic plane, named ``acrowing`` in PyFlyt 1.0.

    The same class, surface layout (links 3, 4, 1, 2, 5) and units as the
    default plane, with its own URDF, a stronger motor (30 N of total thrust
    against 18 N) and its own per-surface parameters, baked from the PyFlyt
    1.0 acrowing.yaml. The PettingZoo fixed-wing envs fly it by default.

    Returns:
        FixedwingConfig: the preset.
    """
    up: UnitVec3 = (0.0, 0.0, 1.0)
    side: UnitVec3 = (0.0, 1.0, 0.0)
    return FixedwingConfig(
        urdf_path="vehicles/acrowing/acrowing.urdf",
        control_hz=120,
        surfaces=LiftingSurfacesConfig(
            surfaces=[
                _plane_surface(3, up, 0.3, 0.3, 0.3, 0.0, 16.0, -12.0, 30.0),
                _plane_surface(4, up, 0.3, 0.3, 0.3, 0.0, 16.0, -12.0, 30.0),
                _plane_surface(1, up, 0.3, 0.8, 0.5, 0.0, 11.0, -11.0, 20.0),
                _plane_surface(2, side, 0.4, 0.4, 0.4, 0.0, 11.0, -11.0, 35.0),
                _plane_surface(5, up, 0.3, 1.6, 0.1, -2.0, 16.0, -10.0, 15.0),
            ]
        ),
        rotors=_plane_motor(_ACRO_TOTAL_THRUST),
        actuation_map=_FW_ACTUATION_MAP,
    )


def glider() -> FixedwingConfig:
    """Builds an unpowered glider: the default airframe with its motor removed.

    Same URDF and surfaces as ``fixedwing_default``; no rotors, so the
    actuation map drops the motor entry. It starts at 15 m/s, near the speed
    of minimum sink of this airframe (about 1.5 m/s).

    Returns:
        FixedwingConfig: the preset.
    """
    return fixedwing_default().replace(
        {
            "rotors": None,
            "actuation_map": _FW_ACTUATION_MAP[:5],
            "starting_velocity": (15.0, 0.0, 0.0),
        }
    )


FIXEDWING_DEFAULT: FixedwingConfig = fixedwing_default()
"""The default fixed-wing plane: the parameters of PyFlyt 1.0's ``fixedwing``."""

ACROWING: FixedwingConfig = acrowing()
"""The aerobatic plane (``acrowing`` in PyFlyt 1.0): the default plane's layout, a stronger motor."""

GLIDER: FixedwingConfig = glider()
"""An unpowered glider — the default airframe without its motor."""


# ===========================================================================
# rocket: a 1:10 scale thrust-vectored booster
# ===========================================================================


def _rocket_finlet(link_id: int, lifting_unit: UnitVec3) -> LiftingSurfaceSpec:
    """Builds one grid-fin finlet, pointing "forward" along -z.

    The aero constants are baked from the PyFlyt 1.0 rocket.yaml and
    are the same for all four finlets.

    Args:
        link_id (int): URDF link the finlet's forces act on.
        lifting_unit (UnitVec3): unit vector along which lift acts, link frame.

    Returns:
        LiftingSurfaceSpec: the finlet spec.
    """
    return LiftingSurfaceSpec(
        link_id=link_id,
        lifting_unit=lifting_unit,
        forward_unit=(0.0, 0.0, -1.0),
        Cl_alpha_2D=6.283,
        chord=0.5,
        span=0.5,
        flap_to_chord=1.0,
        eta=0.65,
        alpha_0_base=0.0,
        alpha_stall_P_base=20.0,
        alpha_stall_N_base=-20.0,
        Cd_0=0.01,
        deflection_limit=45.0,
        tau=0.05,
    )


def rocket_default() -> RocketConfig:
    """Builds the rocket, with the parameters of PyFlyt 1.0's ``rocket``.

    Its URDF approximates the first stage and interstage of a SpaceX Falcon 9
    at 1:10 scale in length, with every mass scaled 1:1000.

    Returns:
        RocketConfig: the preset.
    """
    return RocketConfig(
        urdf_path="vehicles/rocket/rocket.urdf",
        control_hz=120,
        # fuselage drag body on link 0 (body_params)
        bodies=BoringBodiesConfig(
            bodies=[
                BoringBodySpec(
                    link_id=0,
                    drag_coefs=(1.16, 1.16, 2.0),
                    normal_areas=(1.7649, 1.7649, 0.1075),
                )
            ]
        ),
        # four grid-fin finlets: links 0,1 are the x-axis fins (lift along +y),
        # links 2,3 are the y-axis fins (lift along +x)
        finlets=LiftingSurfacesConfig(
            surfaces=[
                _rocket_finlet(0, (0.0, 1.0, 0.0)),
                _rocket_finlet(1, (0.0, 1.0, 0.0)),
                _rocket_finlet(2, (1.0, 0.0, 0.0)),
                _rocket_finlet(3, (1.0, 0.0, 0.0)),
            ]
        ),
        # 1.0's finlet_map, one (force_x, force_y, yaw) mixing row per finlet
        finlet_map=(
            (+0.0, +1.0, +1.0),  # pos_x fin
            (+0.0, +1.0, -1.0),  # neg_x fin
            (+1.0, +0.0, -1.0),  # pos_y fin
            (+1.0, +0.0, +1.0),  # neg_y fin
        ),
        # single throttleable, reignitable booster on link 1, tank on link 0
        boosters=BoostersConfig(
            boosters=[
                BoosterSpec(
                    link_id=1,
                    fueltank_id=0,
                    tau=0.01,
                    total_fuel_mass=410.9,
                    max_fuel_rate=1.451,
                    max_inertia=(1678.0, 1678.0, 7.01),
                    min_thrust=2966.7,
                    max_thrust=7607.0,
                    thrust_unit=(0.0, 0.0, 1.0),
                    reignitable=True,
                    noise_ratio=0.01,
                )
            ]
        ),
        # two-axis booster gimbal, +-5 degrees on each orthogonal axis
        gimbal=GimbalsConfig(
            gimbals=[
                GimbalSpec(
                    gimbal_unit_1=(1.0, 0.0, 0.0),
                    gimbal_unit_2=(0.0, 1.0, 0.0),
                    gimbal_tau=0.01,
                    gimbal_range_degrees=(5.0, 5.0),
                )
            ]
        ),
        starting_fuel_ratio=0.05,
    )


ROCKET_DEFAULT: RocketConfig = rocket_default()
"""The rocket: a Falcon 9 first stage at 1:10 length and 1:1000 mass; the parameters of PyFlyt 1.0's ``rocket``."""
