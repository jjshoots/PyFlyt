"""Tests the opt-in rotor faults of :class:`~PyFlyt.core.components.motors.Motors`.

A :class:`~PyFlyt.core.components.motors.RotorFaultSpec` on a ``RotorSpec``
schedules a fault of that rotor: from ``onset`` on, the rotor's thrust, torque
and rotor drag are scaled by ``effectiveness``, and a ``stuck_pwm`` makes the
rotor ignore its command.

Covers:

- config validation and the JSON round trip of a faulted rotor array;
- the default path: a healthy rotor array, and a fault whose onset is never
  reached, give the preset trajectory bit for bit;
- a full loss zeroes the rotor's force after the onset and leaves the others;
- a partial loss scales the rotor's force and torque;
- a stuck rotor holds its pwm whatever its command;
- the onset is deterministic and falls on physics step ``ceil(onset * hz)``;
- the stock cascade loses a hexrotor after a full rotor loss (slow).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from PyFlyt.core.components.base import DroneContext
from PyFlyt.core.components.motors import (
    Motors,
    RotorFaultSpec,
    RotorsConfig,
    RotorSpec,
)
from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.multirotor import MultirotorConfig
from PyFlyt.core.vehicles.presets import HEX_X

SEED = 42
_PHYSICS_HZ = 240


def _make_env(config: MultirotorConfig) -> Aviary:
    """Spawns a headless single-drone 2.0 Aviary seeded deterministically.

    Args:
        config (MultirotorConfig): the vehicle config to spawn.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[config], physics_hz=_PHYSICS_HZ).instantiate(
        np_random=np.random.default_rng(SEED)
    )


def _hex_with_fault(rotor: int, fault: None | RotorFaultSpec) -> MultirotorConfig:
    """Builds ``HEX_X`` with one rotor carrying ``fault``.

    Args:
        rotor (int): the index of the faulted rotor.
        fault (None | RotorFaultSpec): the fault of that rotor.

    Returns:
        MultirotorConfig: the faulted hexrotor.
    """
    rotors = list(HEX_X.rotors.rotors)
    rotors[rotor] = rotors[rotor].replace({"fault": fault})
    return HEX_X.replace({"rotors": HEX_X.rotors.replace({"rotors": rotors})})


def _ctx(env: Aviary, uav_id: int) -> DroneContext:
    """Builds a DroneContext bound to a live body, as ``_component_ctx`` does.

    Args:
        env (Aviary): the running aviary.
        uav_id (int): the spawned vehicle's body id.

    Returns:
        DroneContext: a runtime context for a standalone component.
    """
    return DroneContext(
        p=env,
        uav_id=uav_id,
        physics_period=1.0 / env.physics_hz,
        np_random=np.random.default_rng(0),
    )


def _motors(env: Aviary, faults: list[None | RotorFaultSpec]) -> Motors:
    """Builds a noise-free standalone rotor array on the spawned drone's links.

    Args:
        env (Aviary): the running aviary.
        faults (list[None | RotorFaultSpec]): one fault (or none) per rotor.

    Returns:
        Motors: the reset rotor array, one rotor per entry of ``faults``.
    """
    rotors = [
        RotorSpec(
            link_id=i,
            thrust_coef=3.16e-10,
            torque_coef=7.94e-12 * (1 if i % 2 else -1),
            max_rpm=21702.0,
            tau=0.01,
            fault=fault,
        )
        for i, fault in enumerate(faults)
    ]
    motors = RotorsConfig(rotors=rotors).instantiate(_ctx(env, env.drones[0].Id))
    motors.reset()
    return motors


def _record(env: Aviary) -> list[tuple[str, int, int, np.ndarray]]:
    """Records every force and torque applied on ``env``, forwarding each call.

    Args:
        env (Aviary): the aviary whose force application is recorded.

    Returns:
        list: the mutable record list, filled with
            ``(kind, physics_step, link, vector)`` entries.
    """
    records: list[tuple[str, int, int, np.ndarray]] = []
    apply_force = env.applyExternalForce
    apply_torque = env.applyExternalTorque

    def _force(uav_id: int, link: int, force: object, pos: object, frame: int) -> None:
        records.append(("force", env.physics_steps, int(link), np.array(force)))
        apply_force(uav_id, link, force, pos, frame)

    def _torque(uav_id: int, link: int, torque: object, frame: int) -> None:
        records.append(("torque", env.physics_steps, int(link), np.array(torque)))
        apply_torque(uav_id, link, torque, frame)

    env.applyExternalForce = _force
    env.applyExternalTorque = _torque
    return records


def _last(
    records: list[tuple[str, int, int, np.ndarray]], kind: str, link: int
) -> np.ndarray:
    """The last recorded vector of one kind on one link.

    Args:
        records (list): the records of ``_record``.
        kind (str): ``"force"`` or ``"torque"``.
        link (int): the link id.

    Returns:
        np.ndarray: the vector.
    """
    return [r[3] for r in records if r[0] == kind and r[2] == link][-1]


# ===========================================================================
# 1. config validation and round trip
# ===========================================================================


def test_rotor_fault_spec_round_trips():
    """A rotor array with one fault survives JSON with the same hash."""
    config = _hex_with_fault(0, RotorFaultSpec(onset=1.5, effectiveness=0.25))

    restored = DroneConfig.resolve(config.model_dump())
    assert type(restored) is MultirotorConfig
    assert restored == config
    assert restored.hash == config.hash

    rotors = config.rotors
    from_json = RotorsConfig.model_validate_json(rotors.model_dump_json())
    assert from_json == rotors
    assert from_json.hash == rotors.hash
    assert from_json.rotors[0].fault == RotorFaultSpec(onset=1.5, effectiveness=0.25)


def test_rotor_fault_spec_rejects_a_fault_with_no_effect():
    """A fault at full effectiveness and with no stuck pwm is rejected."""
    with pytest.raises(ValidationError, match="effectiveness"):
        RotorFaultSpec(onset=1.0, effectiveness=1.0)
    # a stuck rotor at full effectiveness does change something
    RotorFaultSpec(onset=1.0, effectiveness=1.0, stuck_pwm=0.3)


@pytest.mark.parametrize(
    ("fields", "name"),
    [
        ({"onset": 1.0, "effectiveness": 1.5}, "effectiveness"),
        ({"onset": 1.0, "effectiveness": -0.1}, "effectiveness"),
        ({"onset": 1.0, "stuck_pwm": -0.1}, "stuck_pwm"),
        ({"onset": 1.0, "stuck_pwm": 1.1}, "stuck_pwm"),
        ({"onset": -1.0}, "onset"),
    ],
)
def test_rotor_fault_spec_rejects_out_of_range_values(
    fields: dict[str, float], name: str
):
    """Each field outside its range raises, naming the field.

    Args:
        fields (dict[str, float]): the spec fields.
        name (str): the field that is out of range.
    """
    with pytest.raises(ValidationError, match=name):
        RotorFaultSpec.model_validate(fields)


# ===========================================================================
# 2. the default path is unchanged
# ===========================================================================


def _hover_states(config: MultirotorConfig, steps: int = 120) -> np.ndarray:
    """Flies ``config`` in mode 7 and stacks its states.

    Args:
        config (MultirotorConfig): the vehicle to fly.
        steps (int): the number of aviary steps.

    Returns:
        np.ndarray: (steps, 4, 3) states.
    """
    env = _make_env(config)
    try:
        env.set_mode(7)
        states = []
        for _ in range(steps):
            env.step()
            states.append(env.state(0).copy())
        return np.stack(states)
    finally:
        env.disconnect()


def test_healthy_rotors_match_the_preset_trajectory():
    """``fault=None`` and a fault never reached both give the preset's states."""
    preset = _hover_states(HEX_X)
    np.testing.assert_array_equal(_hover_states(_hex_with_fault(0, None)), preset)
    late = _hex_with_fault(0, RotorFaultSpec(onset=100.0))
    np.testing.assert_array_equal(_hover_states(late), preset)


# ===========================================================================
# 3. the fault acts on the rotor
# ===========================================================================


def test_full_loss_zeroes_thrust_after_onset():
    """Before the onset the rotor pushes; after it, it does not; others are unchanged."""
    env = _make_env(HEX_X)
    try:
        motors = _motors(env, [RotorFaultSpec(onset=1.0), None])
        twin = _motors(env, [None, None])
        records = _record(env)
        pwm = np.array([0.5, 0.5])

        for elapsed_time in (0.5, 1.0):
            env.elapsed_time = elapsed_time
            motors.physics_update(pwm)
            twin.physics_update(pwm)
            forces = [r[3] for r in records if r[0] == "force"][-4:]
            faulted, healthy = forces[:2], forces[2:]
            # the healthy rotor is unchanged, and the twin's rotor 0 pushes
            np.testing.assert_array_equal(faulted[1], healthy[1])
            assert np.linalg.norm(healthy[0]) > 0.0
            if elapsed_time < 1.0:
                np.testing.assert_array_equal(faulted[0], healthy[0])
            else:
                np.testing.assert_array_equal(faulted[0], np.zeros(3))
    finally:
        env.disconnect()


def test_partial_loss_scales_thrust_and_torque():
    """``effectiveness=0.5`` halves the rotor's force and torque against a twin."""
    env = _make_env(HEX_X)
    try:
        motors = _motors(env, [RotorFaultSpec(onset=0.0, effectiveness=0.5)])
        twin = _motors(env, [None])
        records = _record(env)
        pwm = np.array([0.6])

        motors.physics_update(pwm)
        force, torque = _last(records, "force", 0), _last(records, "torque", 0)
        twin.physics_update(pwm)
        twin_force, twin_torque = (
            _last(records, "force", 0),
            _last(records, "torque", 0),
        )

        assert np.linalg.norm(twin_force) > 0.0
        np.testing.assert_allclose(force, 0.5 * twin_force, rtol=1e-12)
        np.testing.assert_allclose(torque, 0.5 * twin_torque, rtol=1e-12)
    finally:
        env.disconnect()


def test_stuck_rotor_ignores_its_command():
    """A rotor stuck at 0.3 tends to 0.3 while the others follow a 0.7 command."""
    env = _make_env(HEX_X)
    try:
        motors = _motors(
            env, [RotorFaultSpec(onset=0.0, effectiveness=1.0, stuck_pwm=0.3), None]
        )
        for _ in range(240):
            motors.physics_update(np.array([0.7, 0.7]))
        np.testing.assert_allclose(motors.get_states(), [0.3, 0.7], atol=1e-6)
    finally:
        env.disconnect()


# ===========================================================================
# 4. timing
# ===========================================================================


def _faulted_run(onset: float) -> tuple[np.ndarray, int]:
    """Flies a hexrotor whose rotor 0 is lost at ``onset``, in mode -1.

    Args:
        onset (float): the fault onset, s.

    Returns:
        tuple[np.ndarray, int]: the stacked states, and the first physics step
            at which rotor 0 applied no force.
    """
    env = _make_env(_hex_with_fault(0, RotorFaultSpec(onset=onset)))
    try:
        records = _record(env)
        env.set_mode(-1)
        env.set_setpoint(0, np.full(6, 0.4))
        states = []
        for _ in range(int(2 * onset * 120)):
            env.step()
            states.append(env.state(0).copy())
        first = min(
            step
            for kind, step, link, vec in records
            if kind == "force" and link == 0 and not vec.any()
        )
        return np.stack(states), first
    finally:
        env.disconnect()


def test_fault_onset_is_deterministic():
    """Two seeded runs agree, and the fault starts at physics step ``ceil(onset * hz)``."""
    onset = 0.5
    states_a, first_a = _faulted_run(onset)
    states_b, first_b = _faulted_run(onset)
    np.testing.assert_array_equal(states_a, states_b)
    assert first_a == first_b == math.ceil(onset * _PHYSICS_HZ)


@pytest.mark.slow
def test_stock_cascade_loses_a_hexa_after_a_full_rotor_loss():
    """The stock position cascade cannot keep a hexrotor up after losing rotor 0."""
    env = _make_env(_hex_with_fault(0, RotorFaultSpec(onset=2.0)))
    try:
        env.set_mode(7)
        drone_id = env.drones[0].Id
        crashed_at = None
        while env.elapsed_time < 3.0:
            env.step()
            if env.contact_array[drone_id, env.planeId]:
                crashed_at = env.elapsed_time
                break
        assert crashed_at is not None
        assert crashed_at > 2.0
    finally:
        env.disconnect()
