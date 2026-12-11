"""Canonical seeded 2.0 rollouts shared by the capture script and the tests.

Every function here drives *only* the PyFlyt 2.0 stack (``AviaryConfig`` /
``Aviary`` and the config-instance vehicles/components) with fixed seeds and
returns a dict of plain arrays. :mod:`golden.capture_golden` saves these dicts as
``.npz`` fixtures; the tests re-run the identical function and assert equality
against the loaded fixture (floats within ``FLOAT_RTOL``/``FLOAT_ATOL``). Because
both paths call the *same* function, the captured and asserted rollouts can never
drift.

The numbers themselves are meaningful regression anchors: the 2.0 stack was
proven bit-exact to PyFlyt 1.0 (that proof lives in git history), so freezing
its output froze the 1.0-equivalent behaviour without importing 1.0 code. Since
the hover-thrust feedforward of the multirotor height loops, the rollouts that
fly a multirotor or the quadplane in flight modes 1 to 7 (the quadx modes 1-7
and waypoint, the frames, the fidelity effects and the quadplane) no longer
match 1.0; the others still do.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from PyFlyt.core.components.motors import BatterySpec, RotorsConfig
from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneContext
from PyFlyt.core.vehicles.multirotor import MultirotorConfig
from PyFlyt.core.vehicles.presets import (
    AIRSHIP_DEFAULT,
    COAX_X8,
    FIXEDWING_DEFAULT,
    HEX_X,
    OCT_X,
    QUADPLANE_DEFAULT,
    QUADX_CF2X,
    ROCKET_DEFAULT,
    Y6,
)

# the global simulation seed; all rollouts are deterministic under it
SEED = 42

# per-vehicle spawn heights matching the historical 1.0-equivalence tests
_QUADX_POSE = (0.0, 0.0, 1.0)
_FIXEDWING_POSE = (0.0, 0.0, 10.0)
_ROCKET_POSE = (0.0, 0.0, 20.0)
_FRAME_POSE = (0.0, 0.0, 1.0)
_QUADPLANE_HOVER_POSE = (0.0, 0.0, 5.0)
_QUADPLANE_TRANSITION_POSE = (0.0, 0.0, 20.0)
_AIRSHIP_POSE = (0.0, 0.0, 15.0)

# rollout lengths (kept compact but long enough to exercise the dynamics)
QUADX_STEPS = 60
QUADPLANE_STEPS = 60
FIXEDWING_STEPS = 60
ROCKET_STEPS = 60
FRAME_STEPS = 60
AIRSHIP_STEPS = 90
FLEET_STEPS = 40
BRICK_MAX_STEPS = 200
COMPONENT_STEPS = 60
FIDELITY_STEPS = 60

# every fidelity rollout hovers the same quadx in mode 6 (vx, vy, vr, vz) with a
# zero setpoint, so the recorded trajectory isolates the opt-in rotor effect
_FIDELITY_SETPOINT = np.array([0.0, 0.0, 0.0, 0.0])
# the drag rollout kicks the airframe sideways so the in-plane rotor drag bites
_FIDELITY_DRAG_VELOCITY = [5.0, 0.0, 0.0]

# ===========================================================================
# per-mode / per-phase setpoints
# ===========================================================================

# one nonzero, controllable setpoint per multirotor flight mode (QuadXCascade
# channel semantics noted); values are deliberately small to stay controllable.
QUADX_SETPOINTS: dict[int, np.ndarray] = {
    -1: np.array([0.1, 0.1, 0.1, 0.1]),  # raw pwm
    0: np.array([0.02, 0.02, 0.02, 0.5]),  # vp, vq, vr, T
    1: np.array([0.02, 0.02, 0.02, 0.1]),  # p, q, r, vz
    2: np.array([0.02, 0.02, 0.02, 1.1]),  # vp, vq, vr, z
    3: np.array([0.02, 0.02, 0.02, 1.1]),  # p, q, r, z
    4: np.array([0.05, 0.05, 0.02, 1.1]),  # u, v, vr, z
    5: np.array([0.05, 0.05, 0.02, 0.1]),  # u, v, vr, vz
    6: np.array([0.05, 0.05, 0.02, 0.1]),  # vx, vy, vr, vz
    7: np.array([0.05, -0.05, 0.1, 1.1]),  # x, y, r, z
}
QUADX_MODES = (-1, 0, 1, 2, 3, 4, 5, 6, 7)

# mode-7 mid-flight waypoint change
_QUADX_WP_FIRST = np.array([0.2, 0.2, 0.3, 1.2])
_QUADX_WP_SECOND = np.array([-0.3, 0.1, -0.2, 0.8])
_QUADX_WP_CHANGE = 30

# quadplane rollouts fly the preset with rotor noise zeroed so the trajectory is
# deterministic and exact; the preset's lift/cruise rotors carry noise_ratio=0.02


def _quiet(rotors: RotorsConfig) -> RotorsConfig:
    """Returns a rotor array with every rotor's noise zeroed.

    Args:
        rotors (RotorsConfig): the rotor array to silence.

    Returns:
        RotorsConfig: the same array with ``noise_ratio=0`` on every rotor.
    """
    return rotors.replace(
        {"rotors": [r.replace({"noise_ratio": 0.0}) for r in rotors.rotors]}
    )


_QUADPLANE_QUIET = QUADPLANE_DEFAULT.replace(
    {
        "lift_rotors": _quiet(QUADPLANE_DEFAULT.lift_rotors),
        "cruise_rotors": _quiet(QUADPLANE_DEFAULT.cruise_rotors),
    }
)

# hover: mode 3 (level attitude, hold z); transition: mode 3 then a raw command
# that spins the lift rotors down to a hover-ish idle while the cruise pusher
# runs full and the surfaces stay neutral.
_QUADPLANE_HOVER_SETPOINT = np.array([0.0, 0.0, 0.0, 5.0])
_QUADPLANE_TRANSITION_HOVER_SETPOINT = np.array([0.0, 0.0, 0.0, 20.0])
_QUADPLANE_TRANSITION_RAW = np.concatenate(
    [np.full(4, 0.55), np.full(1, 1.0), np.zeros(5)]
)
_QUADPLANE_TRANSITION_SWITCH = 30

# fixed-wing setpoints:
#   mode -1: raw [LeftAil, RightAil, HorTail, VertTail, MainWing, Motor]
#   mode 0 : compact [roll, pitch, yaw, thrust]
FIXEDWING_SETPOINTS: dict[int, np.ndarray] = {
    -1: np.array([0.1, -0.1, 0.05, -0.05, 0.02, 0.5]),
    0: np.array([0.1, 0.2, -0.15, 0.6]),
}
FIXEDWING_MODES = (-1, 0)

# mode-0 mid-flight setpoint change
_FIXEDWING_SC_FIRST = np.array([0.15, 0.1, -0.1, 0.7])
_FIXEDWING_SC_SECOND = np.array([-0.2, -0.15, 0.2, 0.3])
_FIXEDWING_SC_CHANGE = 30

# rocket mode-0 setpoints, 7 channels each:
#   [finlet_x, finlet_y, finlet_yaw, ignition, throttle, gimbal_1, gimbal_2]
# three phases exercise the ignition transition (on -> off), a throttle sweep
# (0.3 -> 0.9 -> 0.5), and both gimbal axes with opposing signs.
_ROCKET_PHASE_A = np.array([0.3, -0.2, 0.5, 1.0, 0.3, 0.2, -0.3])
_ROCKET_PHASE_B = np.array([-0.4, 0.3, -0.6, 1.0, 0.9, -0.5, 0.4])
_ROCKET_PHASE_C = np.array([0.1, 0.1, 0.2, 0.0, 0.5, 0.3, 0.3])
_ROCKET_CHANGE_B = 20
_ROCKET_CHANGE_C = 40

# heterogeneous fleet setpoints (quadx, fixedwing, rocket), all mode 0
_FLEET_SETPOINTS = (
    np.array([0.1, -0.1, 0.05, 0.5]),
    np.array([0.05, -0.05, 0.02, 0.6]),
    np.array([0.1, -0.1, 0.0, 1.0, 0.6, 0.1, -0.1]),
)

# per-component drive seeds (kept from the historical component tests)
_LIFTING_SURFACE_SEED = 123
_BORING_BODY_SEED = 7
_MOTOR_SEED = 99
_COMPONENT_CTX_SEED = 0


# ===========================================================================
# helpers
# ===========================================================================


def _f64(array: Any) -> np.ndarray:
    """Coerces an array to a contiguous float64 array.

    Args:
        array (Any): the array-like to coerce.

    Returns:
        np.ndarray: a float64 copy.
    """
    return np.ascontiguousarray(array, dtype=np.float64)


def _rocket_brick_config():
    """Imports and returns the out-of-tree ``ROCKET_BRICK`` custom-UAV config.

    The custom UAV lives in ``examples/core/custom_uavs`` and is imported exactly
    as a user would import their own vehicle module.

    Returns:
        RocketBrickConfig: the flying-brick config.
    """
    examples = os.path.abspath(
        os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "..",
            "examples",
            "core",
            "custom_uavs",
        )
    )
    if examples not in sys.path:
        sys.path.insert(0, examples)
    from rocket_brick_v2 import ROCKET_BRICK

    return ROCKET_BRICK


def _record_forces(env: Aviary) -> list[tuple[str, int, np.ndarray]]:
    """Monkeypatches force/torque application on ``env`` to record calls.

    Args:
        env (Aviary): the physics client (2.0 aviary) to patch.

    Returns:
        list[tuple[str, int, np.ndarray]]: the mutable record list, filled with
            ``("F"|"T", link_id, vector)`` entries as forces are applied.
    """
    records: list[tuple[str, int, np.ndarray]] = []

    def _force(uav_id, link, force, position, frame):  # noqa: ANN001, ANN202
        records.append(("F", int(link), np.asarray(force, dtype=float).copy()))

    def _torque(uav_id, link, torque, frame):  # noqa: ANN001, ANN202
        records.append(("T", int(link), np.asarray(torque, dtype=float).copy()))

    env.applyExternalForce = _force  # pyright: ignore[reportAttributeAccessIssue]
    env.applyExternalTorque = _torque  # pyright: ignore[reportAttributeAccessIssue]
    return records


def _component_ctx(env: Aviary, uav_id: int) -> DroneContext:
    """Builds a DroneContext bound to a live 2.0 vehicle body.

    Args:
        env (Aviary): the running 2.0 aviary / physics client.
        uav_id (int): the spawned vehicle's body id.

    Returns:
        DroneContext: a runtime context for a standalone component.
    """
    return DroneContext(
        p=env,
        uav_id=uav_id,
        physics_period=1.0 / env.physics_hz,
        np_random=np.random.default_rng(_COMPONENT_CTX_SEED),
    )


# ===========================================================================
# vehicle full-trajectory rollouts
# ===========================================================================


def rollout_quadx_mode(mode: int) -> dict[str, np.ndarray]:
    """Rolls out ``QUADX_CF2X`` in ``mode`` and records state and aux_state.

    Args:
        mode (int): the flight mode to drive.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(drones=[QUADX_CF2X.with_pose(_QUADX_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        env.set_mode(mode)
        env.set_setpoint(0, QUADX_SETPOINTS[mode].copy())

        states, aux = [], []
        for _ in range(QUADX_STEPS):
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_quadx_waypoint() -> dict[str, np.ndarray]:
    """Rolls out ``QUADX_CF2X`` in mode 7 with a mid-flight waypoint change.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(drones=[QUADX_CF2X.with_pose(_QUADX_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        env.set_mode(7)
        env.set_setpoint(0, _QUADX_WP_FIRST.copy())

        states, aux = [], []
        for step in range(QUADX_STEPS):
            if step == _QUADX_WP_CHANGE:
                env.set_setpoint(0, _QUADX_WP_SECOND.copy())
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_quadplane_hover() -> dict[str, np.ndarray]:
    """Rolls out the quadplane holding a hover in mode 3, recording state/aux_state.

    The noise-zeroed preset is spawned at 5 m and commanded to hold a level
    attitude at z = 5 m on the lift-rotor hover autopilot.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(
        drones=[_QUADPLANE_QUIET.with_pose(_QUADPLANE_HOVER_POSE)]
    ).instantiate(np_random=np.random.default_rng(SEED))
    try:
        env.set_mode(3)
        env.set_setpoint(0, _QUADPLANE_HOVER_SETPOINT.copy())

        states, aux = [], []
        for _ in range(QUADPLANE_STEPS):
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_quadplane_transition() -> dict[str, np.ndarray]:
    """Rolls out the quadplane hovering, then transitioning on the raw interface.

    The noise-zeroed preset is spawned at 20 m and hovers in mode 3 (hold
    z = 20 m) for the first 30 steps, then switches to mode -1 with a raw command
    that runs the cruise pusher full while the lift rotors idle and the surfaces
    stay neutral, so the airframe accelerates into wing-borne forward flight.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(
        drones=[_QUADPLANE_QUIET.with_pose(_QUADPLANE_TRANSITION_POSE)]
    ).instantiate(np_random=np.random.default_rng(SEED))
    try:
        env.set_mode(3)
        env.set_setpoint(0, _QUADPLANE_TRANSITION_HOVER_SETPOINT.copy())

        states, aux = [], []
        for step in range(QUADPLANE_STEPS):
            if step == _QUADPLANE_TRANSITION_SWITCH:
                env.set_mode(-1)
                env.set_setpoint(0, _QUADPLANE_TRANSITION_RAW.copy())
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def _rollout_frame(config):
    """Rolls out a geometry-mixed multirotor frame in mode 6, holding a gentle command.

    Args:
        config (MultirotorConfig): the frame preset to fly.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(drones=[config.with_pose(_FRAME_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        env.set_mode(6)
        # mode 6 = vx, vy, vr, vz: gentle forward + yaw while holding height
        env.set_setpoint(0, np.array([0.02, 0.0, 0.02, 0.0]))

        states, aux = [], []
        for _ in range(FRAME_STEPS):
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_fixedwing_mode(mode: int) -> dict[str, np.ndarray]:
    """Rolls out ``FIXEDWING_DEFAULT`` in ``mode`` recording state/aux_state.

    Args:
        mode (int): the flight mode to drive (-1 or 0).

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(
        drones=[FIXEDWING_DEFAULT.with_pose(_FIXEDWING_POSE)]
    ).instantiate(np_random=np.random.default_rng(SEED))
    try:
        env.set_mode(mode)
        env.set_setpoint(0, FIXEDWING_SETPOINTS[mode].copy())

        states, aux = [], []
        for _ in range(FIXEDWING_STEPS):
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_fixedwing_setpoint_change() -> dict[str, np.ndarray]:
    """Rolls out ``FIXEDWING_DEFAULT`` in mode 0 with a mid-flight command change.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(
        drones=[FIXEDWING_DEFAULT.with_pose(_FIXEDWING_POSE)]
    ).instantiate(np_random=np.random.default_rng(SEED))
    try:
        env.set_mode(0)
        env.set_setpoint(0, _FIXEDWING_SC_FIRST.copy())

        states, aux = [], []
        for step in range(FIXEDWING_STEPS):
            if step == _FIXEDWING_SC_CHANGE:
                env.set_setpoint(0, _FIXEDWING_SC_SECOND.copy())
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_rocket() -> dict[str, np.ndarray]:
    """Rolls out ``ROCKET_DEFAULT`` in mode 0 across three setpoint phases.

    Exercises the finlets, the ignition on->off transition, a throttle sweep,
    and both gimbal axes, recording state and aux_state each step.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, 9).
    """
    env = AviaryConfig(drones=[ROCKET_DEFAULT.with_pose(_ROCKET_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        env.set_mode(0)
        env.set_setpoint(0, _ROCKET_PHASE_A.copy())

        states, aux = [], []
        for step in range(ROCKET_STEPS):
            if step == _ROCKET_CHANGE_B:
                env.set_setpoint(0, _ROCKET_PHASE_B.copy())
            elif step == _ROCKET_CHANGE_C:
                env.set_setpoint(0, _ROCKET_PHASE_C.copy())
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_rocket_brick() -> dict[str, np.ndarray]:
    """Rolls out the custom ``ROCKET_BRICK`` UAV, ignited, to its last finite step.

    The flying brick's fuel tank *is* its body, so once the fuel burns out the
    body mass collapses and the pose diverges to non-finite. Only the finite
    prefix is captured, along with its length.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3), ``aux_state`` (n, 3), and
            ``n_finite`` (a 0-d int array with the finite prefix length).
    """
    rocket_brick = _rocket_brick_config()
    env = AviaryConfig(drones=[rocket_brick.with_pose((0.0, 0.0, 1.0))]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        env.set_mode(0)
        # light the booster immediately: setpoint = [ignition, throttle]
        env.set_all_setpoints(np.array([[1.0, 1.0]]))

        states, aux = [], []
        for _ in range(BRICK_MAX_STEPS):
            env.step()
            state = env.state(0)
            aux_state = env.aux_state(0)
            if not (np.all(np.isfinite(state)) and np.all(np.isfinite(aux_state))):
                break
            states.append(state.copy())
            aux.append(aux_state.copy())
        return {
            "state": _f64(states),
            "aux_state": _f64(aux),
            "n_finite": np.array(len(states), dtype=np.int64),
        }
    finally:
        env.disconnect()


def rollout_fleet() -> dict[str, np.ndarray]:
    """Rolls out a heterogeneous quadx/fixedwing/rocket fleet in mode 0.

    Returns:
        dict[str, np.ndarray]: ``state_i`` (n, 4, 3) and ``aux_state_i`` (n, k)
            for each drone ``i`` in ``{0, 1, 2}``.
    """
    env = AviaryConfig(
        drones=[
            QUADX_CF2X.with_pose(_QUADX_POSE),
            FIXEDWING_DEFAULT.with_pose((15.0, 0.0, 5.0)),
            ROCKET_DEFAULT.with_pose((-15.0, 0.0, 1.0)),
        ]
    ).instantiate(np_random=np.random.default_rng(SEED))
    try:
        env.set_mode([0, 0, 0])
        for i, setpoint in enumerate(_FLEET_SETPOINTS):
            env.set_setpoint(i, setpoint.copy())

        states: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}
        aux: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}
        for _ in range(FLEET_STEPS):
            env.step()
            for i in range(3):
                states[i].append(env.state(i).copy())
                aux[i].append(env.aux_state(i).copy())

        out: dict[str, np.ndarray] = {}
        for i in range(3):
            out[f"state_{i}"] = _f64(states[i])
            out[f"aux_state_{i}"] = _f64(aux[i])
        return out
    finally:
        env.disconnect()


# ===========================================================================
# component-level rollouts
# ===========================================================================


def _drive_force_component(
    env: Aviary,
    component: Any,
    n_units: int,
    per_step: Callable[[np.random.Generator], None],
    physics_update: Callable[[np.random.Generator], None],
    records_per_step: int,
    read_states: bool,
) -> dict[str, np.ndarray]:
    """Drives a force-applying component and records applied forces and states.

    Args:
        env (Aviary): the running aviary whose force application is recorded.
        component (Any): the live 2.0 component to drive.
        n_units (int): number of surfaces/bodies/motors the component holds.
        per_step (Callable): sets the component's per-step runtime inputs.
        physics_update (Callable): calls the component's ``physics_update``.
        records_per_step (int): number of applied force/torque records per step.
        read_states (bool): whether to capture ``get_states`` each step.

    Returns:
        dict[str, np.ndarray]: ``kinds`` (m,), ``links`` (m,), ``forces``
            (steps, m, 3), and, if requested, ``states`` (steps, n_units).
    """
    records = _record_forces(env)
    component.reset()
    rng = np.random.default_rng(_seed_for(component))

    all_forces: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    kinds: list[int] = []
    links: list[int] = []
    for step in range(COMPONENT_STEPS):
        per_step(rng)
        records.clear()
        physics_update(rng)
        assert len(records) == records_per_step, (
            f"expected {records_per_step} records, got {len(records)}"
        )
        if step == 0:
            kinds = [0 if k == "F" else 1 for k, _, _ in records]
            links = [link for _, link, _ in records]
        all_forces.append(np.array([vec for _, _, vec in records]))
        if read_states:
            all_states.append(component.get_states().copy())

    out: dict[str, np.ndarray] = {
        "kinds": np.array(kinds, dtype=np.int64),
        "links": np.array(links, dtype=np.int64),
        "forces": _f64(all_forces),
    }
    if read_states:
        out["states"] = _f64(all_states)
    return out


# each component reads its own per-step drive rng; keyed by identity of the call
_ACTIVE_SEED: dict[int, int] = {}


def _seed_for(component: Any) -> int:
    """Returns the drive-loop seed registered for a component instance.

    Args:
        component (Any): the component being driven.

    Returns:
        int: the seed to use for the per-step input rng.
    """
    return _ACTIVE_SEED.get(id(component), 0)


def rollout_lifting_surfaces() -> dict[str, np.ndarray]:
    """Drives the fixed-wing lifting surfaces with seeded velocities/commands.

    Returns:
        dict[str, np.ndarray]: recorded ``kinds``/``links``/``forces``/``states``.
    """
    env = AviaryConfig(drones=[FIXEDWING_DEFAULT.with_pose(_QUADX_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        drone: Any = env.drones[0]
        surfaces = FIXEDWING_DEFAULT.surfaces.instantiate(_component_ctx(env, drone.Id))
        _ACTIVE_SEED[id(surfaces)] = _LIFTING_SURFACE_SEED
        n = len(surfaces.surfaces)

        # per-step runtime inputs: local velocities on every surface, plus a cmd
        pending_cmd: dict[str, np.ndarray] = {}

        def _per_step(rng: np.random.Generator) -> None:
            vel = rng.uniform(-30.0, 30.0, size=(n, 3))
            for surface, v in zip(surfaces.surfaces, vel):
                surface.local_surface_velocity = v
            pending_cmd["cmd"] = rng.uniform(-1.0, 1.0, size=(n,))

        def _physics_update(rng: np.random.Generator) -> None:
            surfaces.physics_update(pending_cmd["cmd"])

        return _drive_force_component(
            env, surfaces, n, _per_step, _physics_update, 2 * n, read_states=True
        )
    finally:
        env.disconnect()


def rollout_lifting_surfaces_state_update() -> dict[str, np.ndarray]:
    """Records the fixed-wing surfaces' local velocities after a fixed base twist.

    Returns:
        dict[str, np.ndarray]: ``local_velocity`` (num_surfaces, 3).
    """
    env = AviaryConfig(drones=[FIXEDWING_DEFAULT.with_pose(_QUADX_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        drone: Any = env.drones[0]
        surfaces = FIXEDWING_DEFAULT.surfaces.instantiate(_component_ctx(env, drone.Id))

        env.client.resetBaseVelocity(drone.Id, [12.0, 3.0, -4.0], [0.2, -0.1, 0.05])
        orn = env.getBasePositionAndOrientation(drone.Id)[1]
        rotation = np.array(env.getMatrixFromQuaternion(orn)).reshape(3, 3).T
        surfaces.state_update(rotation)

        local = np.array([s.local_surface_velocity for s in surfaces.surfaces])
        return {"local_velocity": _f64(local)}
    finally:
        env.disconnect()


def rollout_boring_bodies() -> dict[str, np.ndarray]:
    """Drives the quadx drag body with seeded local velocities.

    Returns:
        dict[str, np.ndarray]: recorded ``kinds``/``links``/``forces`` and the
            precomputed ``drag_consts``.
    """
    env = AviaryConfig(drones=[QUADX_CF2X.with_pose(_QUADX_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        drone: Any = env.drones[0]
        assert QUADX_CF2X.body is not None
        bodies = QUADX_CF2X.body.instantiate(_component_ctx(env, drone.Id))
        _ACTIVE_SEED[id(bodies)] = _BORING_BODY_SEED
        n = len(bodies.body_ids)

        def _per_step(rng: np.random.Generator) -> None:
            bodies.local_body_velocities = rng.uniform(-20.0, 20.0, size=(n, 3))

        def _physics_update(rng: np.random.Generator) -> None:
            bodies.physics_update()

        out = _drive_force_component(
            env, bodies, n, _per_step, _physics_update, n, read_states=False
        )
        out["drag_consts"] = _f64(bodies.drag_consts)
        return out
    finally:
        env.disconnect()


def rollout_boring_bodies_state_update() -> dict[str, np.ndarray]:
    """Records the quadx body's local velocities after a fixed base twist.

    Returns:
        dict[str, np.ndarray]: ``local_velocity`` (num_bodies, 3).
    """
    env = AviaryConfig(drones=[QUADX_CF2X.with_pose(_QUADX_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        drone: Any = env.drones[0]
        assert QUADX_CF2X.body is not None
        bodies = QUADX_CF2X.body.instantiate(_component_ctx(env, drone.Id))

        env.client.resetBaseVelocity(drone.Id, [6.0, -2.0, 1.5], [0.1, 0.2, -0.3])
        orn = env.getBasePositionAndOrientation(drone.Id)[1]
        rotation = np.array(env.getMatrixFromQuaternion(orn)).reshape(3, 3).T
        bodies.state_update(rotation)

        return {"local_velocity": _f64(bodies.local_body_velocities)}
    finally:
        env.disconnect()


def rollout_motors() -> dict[str, np.ndarray]:
    """Drives the quadx motors (noise zeroed) with a seeded pwm sequence.

    Returns:
        dict[str, np.ndarray]: recorded ``kinds``/``links``/``forces``/``states``.
    """
    env = AviaryConfig(drones=[QUADX_CF2X.with_pose(_QUADX_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        drone: Any = env.drones[0]
        motors = QUADX_CF2X.rotors.instantiate(_component_ctx(env, drone.Id))
        # zero motor noise so the comparison is deterministic and exact
        motors.noise_ratio = np.zeros_like(motors.noise_ratio)
        _ACTIVE_SEED[id(motors)] = _MOTOR_SEED
        n = motors.num_motors

        pending: dict[str, np.ndarray] = {}

        def _per_step(rng: np.random.Generator) -> None:
            pending["pwm"] = rng.uniform(0.05, 1.0, size=(n,))

        def _physics_update(rng: np.random.Generator) -> None:
            motors.physics_update(pending["pwm"].copy())

        return _drive_force_component(
            env, motors, n, _per_step, _physics_update, 2 * n, read_states=True
        )
    finally:
        env.disconnect()


def rollout_rocket_components() -> dict[str, np.ndarray]:
    """Drives the rocket boosters and gimbal (booster noise zeroed) in lockstep.

    Mirrors the historical numerical-equivalence drive: ignition on/off/reignite,
    a sinusoidal throttle, and a two-axis gimbal sweep, from a low fuel load so
    depletion and hard-cutoff are exercised.

    Returns:
        dict[str, np.ndarray]: ``rotation`` (steps, 1, 3, 3), ``gimbal_states``
            (steps, 2), ``booster_states`` (steps, 3), ``fuel_remaining``
            (steps, 1), and ``ignition_state`` (steps, 1).
    """
    env = AviaryConfig(drones=[ROCKET_DEFAULT.with_pose(_ROCKET_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        drone: Any = env.drones[0]
        boosters = ROCKET_DEFAULT.boosters.instantiate(_component_ctx(env, drone.Id))
        gimbal = ROCKET_DEFAULT.gimbal.instantiate(_component_ctx(env, drone.Id))

        # zero booster noise so the rng cannot desync the trajectory
        boosters.noise_ratio = np.zeros_like(boosters.noise_ratio)

        starting_fuel_ratio = 0.0008
        boosters.reset(starting_fuel_ratio=starting_fuel_ratio)
        gimbal.reset()

        rotations, gimbal_states, booster_states = [], [], []
        fuel_remaining, ignition_states = [], []
        for i in range(COMPONENT_STEPS):
            # ignition on, then off, then a reignition attempt, then off again
            ignition_on = (i < 20) or (30 <= i < 45)
            ignition = np.array([1.0 if ignition_on else 0.0])
            pwm = np.array([0.5 + 0.5 * np.sin(i * 0.2)])
            gimbal_cmd = np.array([np.sin(i * 0.3), np.cos(i * 0.25)])

            rotation = gimbal.compute_rotation(gimbal_cmd)
            boosters.physics_update(ignition=ignition, pwm=pwm, rotation=rotation)

            rotations.append(rotation.copy())
            gimbal_states.append(gimbal.get_states().copy())
            booster_states.append(boosters.get_states().copy())
            fuel_remaining.append(boosters.ratio_fuel_remaining.copy())
            ignition_states.append(boosters.ignition_state.astype(np.float64).copy())

        return {
            "rotation": _f64(rotations),
            "gimbal_states": _f64(gimbal_states),
            "booster_states": _f64(booster_states),
            "fuel_remaining": _f64(fuel_remaining),
            "ignition_state": _f64(ignition_states),
        }
    finally:
        env.disconnect()


# ===========================================================================
# opt-in rotor fidelity rollouts
# ===========================================================================
# The three fidelity effects (ground effect, rotor drag, battery sag) are opt-in
# fields of the ``RotorsConfig`` nested in ``MultirotorConfig``, so a preset
# enables them by config alone. Each rollout flies a ``QUADX_CF2X`` variant with
# one effect on, in mode 6 with a zero setpoint. Motor noise is zeroed so the
# trajectory is deterministic and exact.


def _quadx_fidelity(effect: dict[str, object]) -> MultirotorConfig:
    """Builds a quadx with one rotor fidelity effect on, radius set, noise zeroed.

    The radius is needed by ground effect and is harmless to the other effects;
    zeroing ``noise_ratio`` makes every fidelity rollout deterministic and exact.

    Args:
        effect (dict[str, object]): the ``RotorsConfig`` fields enabling the
            effect under test.

    Returns:
        MultirotorConfig: the quadx preset with the effect enabled.
    """
    rotors = [
        r.replace({"radius": 0.05, "noise_ratio": 0.0})
        for r in QUADX_CF2X.rotors.rotors
    ]
    return QUADX_CF2X.replace(
        {"rotors": QUADX_CF2X.rotors.replace({"rotors": rotors, **effect})}
    )


def _rollout_fidelity(
    config: MultirotorConfig,
    pose: tuple[float, float, float],
    base_velocity: None | list[float] = None,
) -> dict[str, np.ndarray]:
    """Flies a fidelity-enabled quadx config in mode 6 with a zero setpoint.

    Args:
        config (MultirotorConfig): the quadx with a fidelity effect enabled.
        pose (tuple[float, float, float]): the spawn position.
        base_velocity (None | list[float]): optional initial base linear
            velocity applied before the loop; ``None`` leaves the drone at rest.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(drones=[config.with_pose(pose)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        drone: Any = env.drones[0]
        if base_velocity is not None:
            env.client.resetBaseVelocity(drone.Id, base_velocity, [0.0, 0.0, 0.0])

        env.set_mode(6)
        env.set_setpoint(0, _FIDELITY_SETPOINT.copy())

        states, aux = [], []
        for _ in range(FIDELITY_STEPS):
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_fidelity_ground_effect() -> dict[str, np.ndarray]:
    """Flies a low-spawned quadx with Cheeseman-Bennett ground effect enabled.

    Spawning low keeps the rotors close enough to the ground for the thrust
    augmentation to be active throughout the rollout.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    config = _quadx_fidelity({"ground_effect": True})
    return _rollout_fidelity(config, (0.0, 0.0, 0.25))


def rollout_fidelity_rotor_drag() -> dict[str, np.ndarray]:
    """Flies a quadx given a lateral kick with Faessler linear rotor drag on.

    The initial sideways base velocity gives the in-plane rotor drag a hub
    velocity to oppose, so the effect is exercised from the first step.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    config = _quadx_fidelity({"rotor_drag_coef": 0.2})
    return _rollout_fidelity(config, _QUADX_POSE, base_velocity=_FIDELITY_DRAG_VELOCITY)


def rollout_fidelity_battery_sag() -> dict[str, np.ndarray]:
    """Flies a quadx on a sagging, depleting shared battery bus.

    The battery droops the effective max RPM under load and as its state of
    charge falls, so the achievable thrust drifts over the rollout.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    config = _quadx_fidelity(
        {
            "battery": BatterySpec(
                internal_resistance=0.2, discharge_rate=0.1, min_voltage_ratio=0.4
            )
        }
    )
    return _rollout_fidelity(config, _QUADX_POSE)


# ===========================================================================
# airship rollouts
# ===========================================================================
# The airship adds one new physics primitive: static buoyancy. Its thrusters
# carry no noise (noise_ratio=0), so these rollouts are deterministic and exact
# with no noise-zeroing. Mode 0 takes the compact [forward, yaw, climb] command.

# maneuver: cruise straight, then simultaneously bank into a turn and vector
# thrust upward to climb, exercising buoyancy + drag + thrust + gimbal together.
_AIRSHIP_CRUISE = np.array([0.6, 0.0, 0.0])
_AIRSHIP_TURN_CLIMB = np.array([0.5, 0.25, 0.4])
_AIRSHIP_MANEUVER_SWITCH = 45


def rollout_airship_float() -> dict[str, np.ndarray]:
    """Rolls out the airship floating on buoyancy alone (zero command, mode 0).

    With a near-neutrally-buoyant envelope and no thrust, the craft simply hangs
    in the air; the rollout anchors the buoyancy force and passive stability.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(drones=[AIRSHIP_DEFAULT.with_pose(_AIRSHIP_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        env.set_mode(0)
        env.set_setpoint(0, np.zeros(3))

        states, aux = [], []
        for _ in range(AIRSHIP_STEPS):
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


def rollout_airship_maneuver() -> dict[str, np.ndarray]:
    """Rolls out the airship cruising, then banking into a climbing turn.

    Cruises straight on common thrust for the first phase, then switches to a
    combined differential-thrust turn and thrust-vectored climb, so buoyancy,
    fore/aft drag, thrust, and the gimbals are all exercised together.

    Returns:
        dict[str, np.ndarray]: ``state`` (n, 4, 3) and ``aux_state`` (n, k).
    """
    env = AviaryConfig(drones=[AIRSHIP_DEFAULT.with_pose(_AIRSHIP_POSE)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        env.set_mode(0)
        env.set_setpoint(0, _AIRSHIP_CRUISE.copy())

        states, aux = [], []
        for step in range(AIRSHIP_STEPS):
            if step == _AIRSHIP_MANEUVER_SWITCH:
                env.set_setpoint(0, _AIRSHIP_TURN_CLIMB.copy())
            env.step()
            states.append(env.state(0).copy())
            aux.append(env.aux_state(0).copy())
        return {"state": _f64(states), "aux_state": _f64(aux)}
    finally:
        env.disconnect()


# ===========================================================================
# manifest: fixture name -> zero-arg rollout producing its arrays
# ===========================================================================

MANIFEST: dict[str, Callable[[], dict[str, np.ndarray]]] = {
    **{
        f"quadx_mode_{mode}": (lambda m=mode: rollout_quadx_mode(m))
        for mode in QUADX_MODES
    },
    "quadx_waypoint": rollout_quadx_waypoint,
    "quadplane_hover": rollout_quadplane_hover,
    "quadplane_transition": rollout_quadplane_transition,
    "frame_hex_x": (lambda: _rollout_frame(HEX_X)),
    "frame_oct_x": (lambda: _rollout_frame(OCT_X)),
    "frame_coax_x8": (lambda: _rollout_frame(COAX_X8)),
    "frame_y6": (lambda: _rollout_frame(Y6)),
    "airship_float": rollout_airship_float,
    "airship_maneuver": rollout_airship_maneuver,
    **{
        f"fixedwing_mode_{mode}": (lambda m=mode: rollout_fixedwing_mode(m))
        for mode in FIXEDWING_MODES
    },
    "fixedwing_setpoint_change": rollout_fixedwing_setpoint_change,
    "rocket": rollout_rocket,
    "rocket_brick": rollout_rocket_brick,
    "fleet": rollout_fleet,
    "comp_lifting_surfaces": rollout_lifting_surfaces,
    "comp_lifting_surfaces_state": rollout_lifting_surfaces_state_update,
    "comp_boring_bodies": rollout_boring_bodies,
    "comp_boring_bodies_state": rollout_boring_bodies_state_update,
    "comp_motors": rollout_motors,
    "comp_rocket": rollout_rocket_components,
    "fidelity_ground_effect": rollout_fidelity_ground_effect,
    "fidelity_rotor_drag": rollout_fidelity_rotor_drag,
    "fidelity_battery_sag": rollout_fidelity_battery_sag,
}
