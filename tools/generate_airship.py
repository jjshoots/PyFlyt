"""Generates the bundled airship URDF for PyFlyt 2.0.

The airship is described here as pure geometry and emitted as a URDF under
``PyFlyt/models/vehicles/airship/airship.urdf``. This script is the *source of
truth* for that geometry: the :data:`AIRSHIP_DEFAULT` preset in
``PyFlyt.core.vehicles.presets`` reads the envelope volume, drag areas, and link
ids printed here back into its ``BuoyancyConfig`` / ``BoringBodiesConfig`` /
``RotorsConfig``. Regenerate with::

    uv run python tools/generate_airship.py

Link layout::

    base_link      (link -1)  gondola: heavy, low, carries the vehicle state
    envelope_link  (link  0)  buoyant cylinder, light, high (pendulum stable)
    nose_link      (link  1)  fore aerodynamic drag station (+x, envelope height)
    tail_link      (link  2)  aft aerodynamic drag station  (-x, envelope height)
    thrusterL_link (link  3)  port thruster mount   (+y), thrust +x
    thrusterR_link (link  4)  starboard thruster mount (-y), thrust +x

Buoyancy attaches to the envelope (link 0); aerodynamic drag is split between a
fore and an aft station (links 1, 2) so the envelope's long body damps pitch and
yaw the way a real airship's does (a single central drag body sits on the
rotation axis and cannot). The two gimballed thrusters attach to links 3 and 4.
Keeping the heavy gondola below the buoyant envelope makes the whole-body centre
of mass sit well below the centre of buoyancy, so the world-vertical buoyant
force passively rights the craft.
"""

from __future__ import annotations

import math
import os

# ---------------------------------------------------------------------------
# geometry (metres, kilograms). The envelope is a cylinder along +x (a blimp
# "cigar"); the gondola is a small box hung below it.
# ---------------------------------------------------------------------------

ENV_RADIUS = 0.5  # envelope cylinder radius
ENV_LENGTH = 2.4  # envelope cylinder length, along +x
ENV_Z = 0.7  # envelope centre height above the gondola
ENV_MASS = 0.25  # envelope (skin/structure) mass; the gas is modelled by buoyancy

GONDOLA_X = 0.4  # gondola box dimensions
GONDOLA_Y = 0.25
GONDOLA_Z = 0.2
GONDOLA_MASS = 2.05  # the bulk of the mass, kept low for pendulum stability

THRUSTER_Y = 0.3  # port/starboard thruster offset from centreline
THRUSTER_X = 0.0
# put the thrusters at the whole-body centre-of-mass height so forward thrust
# passes through the CoM and does not pitch the craft during cruise
THRUSTER_Z = ENV_MASS * ENV_Z / (GONDOLA_MASS + ENV_MASS)

DRAG_STATION_X = 0.9  # fore/aft drag-station offset from the envelope centre


def _envelope_volume() -> float:
    """Displaced-air volume of the envelope cylinder.

    Returns:
        float: volume in cubic metres.
    """
    return math.pi * ENV_RADIUS**2 * ENV_LENGTH


def _cylinder_inertia(
    mass: float, radius: float, length: float
) -> tuple[float, float, float]:
    """Solid-cylinder inertia for an envelope whose axis lies along +x.

    Args:
        mass (float): cylinder mass, kg.
        radius (float): cylinder radius, m.
        length (float): cylinder length along its axis, m.

    Returns:
        tuple[float, float, float]: (ixx, iyy, izz) with x the cylinder axis.
    """
    i_axis = 0.5 * mass * radius**2
    i_perp = mass * (3.0 * radius**2 + length**2) / 12.0
    return (i_axis, i_perp, i_perp)


def _box_inertia(
    mass: float, x: float, y: float, z: float
) -> tuple[float, float, float]:
    """Solid-box inertia diagonal.

    Args:
        mass (float): box mass, kg.
        x (float): box extent along x, m.
        y (float): box extent along y, m.
        z (float): box extent along z, m.

    Returns:
        tuple[float, float, float]: (ixx, iyy, izz).
    """
    ixx = mass * (y**2 + z**2) / 12.0
    iyy = mass * (x**2 + z**2) / 12.0
    izz = mass * (x**2 + y**2) / 12.0
    return (ixx, iyy, izz)


def _marker_link(name: str, x: float, y: float, z: float) -> list[str]:
    """A massless marker link fixed to the gondola (a force-attachment point).

    Args:
        name (str): link/joint base name.
        x (float): x offset, m.
        y (float): y offset, m.
        z (float): z offset, m.

    Returns:
        list[str]: URDF lines for the link and its fixed joint.
    """
    return [
        f'  <link name="{name}_link">',
        "    <inertial>",
        f'      <origin rpy="0 0 0" xyz="{x:.6f} {y:.6f} {z:.6f}"/>',
        '      <mass value="0"/>',
        '      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>',
        "    </inertial>",
        "  </link>",
        f'  <joint name="{name}_joint" type="fixed">',
        '    <parent link="base_link"/>',
        f'    <child link="{name}_link"/>',
        "  </joint>",
        "",
    ]


def _thruster_link(name: str, x: float, y: float, z: float) -> list[str]:
    """A massless thruster marker link fixed to the gondola.

    Args:
        name (str): link/joint base name.
        x (float): mount x offset, m.
        y (float): mount y offset, m.
        z (float): mount z offset, m.

    Returns:
        list[str]: URDF lines for the link and its fixed joint.
    """
    return [
        f'  <link name="{name}_link">',
        "    <inertial>",
        f'      <origin rpy="0 0 0" xyz="{x:.6f} {y:.6f} {z:.6f}"/>',
        '      <mass value="0"/>',
        '      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>',
        "    </inertial>",
        "    <visual>",
        f'      <origin rpy="0 1.5708 0" xyz="{x:.6f} {y:.6f} {z:.6f}"/>',
        '      <geometry><cylinder radius="0.04" length="0.12"/></geometry>',
        '      <material name="dark"/>',
        "    </visual>",
        "  </link>",
        f'  <joint name="{name}_joint" type="fixed">',
        '    <parent link="base_link"/>',
        f'    <child link="{name}_link"/>',
        "  </joint>",
        "",
    ]


def _urdf() -> str:
    """Builds the airship URDF text.

    Returns:
        str: the URDF document.
    """
    g_ixx, g_iyy, g_izz = _box_inertia(GONDOLA_MASS, GONDOLA_X, GONDOLA_Y, GONDOLA_Z)
    e_ixx, e_iyy, e_izz = _cylinder_inertia(ENV_MASS, ENV_RADIUS, ENV_LENGTH)

    lines = [
        '<?xml version="1.0" ?>',
        "",
        "<!-- Generated by tools/generate_airship.py. Do not edit by hand. -->",
        '<robot name="airship">',
        "",
        '  <material name="silver"><color rgba="0.80 0.80 0.85 1.0"/></material>',
        '  <material name="dark"><color rgba="0.20 0.20 0.20 1.0"/></material>',
        "",
        "  <!-- gondola: heavy base link, kept low for pendulum stability -->",
        '  <link name="base_link">',
        "    <inertial>",
        '      <origin rpy="0 0 0" xyz="0 0 0"/>',
        f'      <mass value="{GONDOLA_MASS}"/>',
        f'      <inertia ixx="{g_ixx:.6e}" ixy="0.0" ixz="0.0" '
        f'iyy="{g_iyy:.6e}" iyz="0.0" izz="{g_izz:.6e}"/>',
        "    </inertial>",
        "    <visual>",
        '      <origin rpy="0 0 0" xyz="0 0 0"/>',
        f'      <geometry><box size="{GONDOLA_X} {GONDOLA_Y} {GONDOLA_Z}"/></geometry>',
        '      <material name="dark"/>',
        "    </visual>",
        "    <collision>",
        '      <origin rpy="0 0 0" xyz="0 0 0"/>',
        f'      <geometry><box size="{GONDOLA_X} {GONDOLA_Y} {GONDOLA_Z}"/></geometry>',
        "    </collision>",
        "  </link>",
        "",
        "  <!-- envelope: buoyant cylinder along +x, light, high above the gondola -->",
        '  <link name="envelope_link">',
        "    <inertial>",
        f'      <origin rpy="0 0 0" xyz="0 0 {ENV_Z}"/>',
        f'      <mass value="{ENV_MASS}"/>',
        f'      <inertia ixx="{e_ixx:.6e}" ixy="0.0" ixz="0.0" '
        f'iyy="{e_iyy:.6e}" iyz="0.0" izz="{e_izz:.6e}"/>',
        "    </inertial>",
        "    <visual>",
        f'      <origin rpy="0 1.5708 0" xyz="0 0 {ENV_Z}"/>',
        f'      <geometry><cylinder radius="{ENV_RADIUS}" length="{ENV_LENGTH}"/></geometry>',
        '      <material name="silver"/>',
        "    </visual>",
        "    <collision>",
        f'      <origin rpy="0 1.5708 0" xyz="0 0 {ENV_Z}"/>',
        f'      <geometry><cylinder radius="{ENV_RADIUS}" length="{ENV_LENGTH}"/></geometry>',
        "    </collision>",
        "  </link>",
        '  <joint name="envelope_joint" type="fixed">',
        '    <parent link="base_link"/>',
        '    <child link="envelope_link"/>',
        "  </joint>",
        "",
    ]
    # fore/aft aerodynamic drag stations at envelope height (links 1, 2)
    lines += _marker_link("nose", +DRAG_STATION_X, 0.0, ENV_Z)
    lines += _marker_link("tail", -DRAG_STATION_X, 0.0, ENV_Z)
    # gimballed thrusters at the CoM height (links 3, 4)
    lines += _thruster_link("thrusterL", THRUSTER_X, +THRUSTER_Y, THRUSTER_Z)
    lines += _thruster_link("thrusterR", THRUSTER_X, -THRUSTER_Y, THRUSTER_Z)
    lines += ["</robot>", ""]
    return "\n".join(lines)


def main() -> None:
    """Emits the airship URDF and prints a manifest for cross-checking the preset."""
    models = os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        "PyFlyt",
        "models",
        "vehicles",
    )
    out_dir = os.path.join(models, "airship")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "airship.urdf")
    with open(path, "w") as handle:
        handle.write(_urdf())

    volume = _envelope_volume()
    displaced = 1.225 * volume
    weight = GONDOLA_MASS + ENV_MASS
    # frontal areas of the envelope cylinder (axis along x)
    area_x = math.pi * ENV_RADIUS**2
    area_yz = 2.0 * ENV_RADIUS * ENV_LENGTH
    print(f"airship -> {path}")
    print(
        f"  envelope: cylinder R={ENV_RADIUS} L={ENV_LENGTH}  volume={volume:.4f} m^3"
    )
    print(f"    buoyancy = 1.225 * V * 9.81 = {displaced * 9.81:.3f} N")
    print(
        f"    displaced-air mass = {displaced:.4f} kg   vehicle mass = {weight:.4f} kg"
    )
    print(f"    net static lift = {(displaced - weight) * 9.81:+.3f} N")
    print(
        f"  drag frontal areas (per fore/aft station = half): "
        f"x={area_x / 2:.4f}  y/z={area_yz / 2:.4f} m^2  station_x=+-{DRAG_STATION_X}"
    )
    print("  links: envelope=0  nose=1  tail=2  thrusterL=3 (+y)  thrusterR=4 (-y)")


if __name__ == "__main__":
    main()
