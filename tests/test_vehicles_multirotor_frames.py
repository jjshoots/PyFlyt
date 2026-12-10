"""Tests the four bundled geometry-mixed multirotor frame presets.

Covers :data:`HEX_X`, :data:`OCT_X`, :data:`COAX_X8`, and :data:`Y6` — one
:class:`~PyFlyt.core.vehicles.multirotor.Multirotor` class flown on four
airframes that differ only in data (the URDF geometry and rotor count/spin).
Each frame uses a :class:`~PyFlyt.core.vehicles.multirotor.GeometryMixerConfig`,
so its control allocation is *derived* from the URDF rotor positions rather than
hand-written.

Covers:

- config round-trips (``model_dump`` -> ``resolve``), stable hashing, and the
  auto-derived ``multirotor`` / ``geometry_mixer`` variant names;
- the geometry-derived mixer's shape and full-rank (controllable) allocation;
- flight sanity: each frame stays finite under a gentle mode-6 velocity command
  and holds its spawn altitude under a mode-3 z-position command — flown on the
  unmodified cf2x cascade gains, so the geometry-derived mixer alone makes a
  novel airframe controllable;
- full-trajectory regression against captured GOLDEN fixtures, driven by the
  same :func:`~golden.rollouts._rollout_frame` the fixtures were captured with,
  so the test and capture can never drift;
- rejection of a provably-uncontrollable airframe (a flat tricopter) purely from
  its config geometry.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import _rollout_frame

from PyFlyt.core.components.motors import RotorsConfig, RotorSpec
from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.multirotor import GeometryMixerConfig, MultirotorConfig
from PyFlyt.core.vehicles.presets import COAX_X8, HEX_X, OCT_X, Y6

SEED = 42

# (fixture/name suffix, preset) pairs for every bundled geometry-mixed frame
FRAMES: list[tuple[str, MultirotorConfig]] = [
    ("hex_x", HEX_X),
    ("oct_x", OCT_X),
    ("coax_x8", COAX_X8),
    ("y6", Y6),
]

# cf2x rotor model constants, shared by all frames (from the PyFlyt 1.0 cf2x.yaml motor_params)
_THRUST_COEF = 3.16e-10
_TORQUE_COEF = 7.94e-12
_MAX_RPM = math.sqrt(2.0 / (4 * _THRUST_COEF))


def _make_env(config: MultirotorConfig) -> Aviary:
    """Spawns a headless single-drone 2.0 Aviary seeded deterministically.

    Args:
        config (MultirotorConfig): the vehicle config to spawn.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[config]).instantiate(
        np_random=np.random.default_rng(SEED)
    )


# ===========================================================================
# 1. config round-trip, hashing, and variant derivation
# ===========================================================================


@pytest.mark.parametrize("name,preset", FRAMES)
def test_frame_variant_and_round_trip(name: str, preset: MultirotorConfig):
    """Each frame derives its variants and round-trips via DroneConfig.resolve.

    The preset must report the ``multirotor`` vehicle variant and a
    ``geometry_mixer`` mixer variant, and rebuilding it from its own
    ``model_dump`` through :meth:`DroneConfig.resolve` must reproduce an equal
    config with an identical stable hash.

    Args:
        name (str): the frame's short name, used only for parametrize ids.
        preset (MultirotorConfig): the frame preset under test.
    """
    assert preset.variant == "multirotor"
    assert preset.mixer.variant == "geometry_mixer"

    restored = DroneConfig.resolve(preset.model_dump())
    assert type(restored) is MultirotorConfig
    assert restored == preset
    assert restored.hash == preset.hash


# ===========================================================================
# 2. geometry mixer shape and controllability
# ===========================================================================


@pytest.mark.parametrize("name,preset", FRAMES)
def test_frame_mixer_shape_and_full_rank(name: str, preset: MultirotorConfig):
    """Each frame's geometry mixer is (n_rotors, 4) and full column rank.

    The allocation matrix derived from the URDF rotor geometry must have one row
    per rotor and four command columns (roll, pitch, yaw, thrust), and it must be
    rank 4 — otherwise the airframe could not span all four command axes and
    would be uncontrollable.

    Args:
        name (str): the frame's short name, used only for parametrize ids.
        preset (MultirotorConfig): the frame preset under test.
    """
    env = _make_env(preset)
    try:
        drone: Any = env.drones[0]
        matrix = drone.mixer.matrix
        assert matrix.shape == (len(preset.rotors.rotors), 4)
        assert np.linalg.matrix_rank(matrix, tol=1e-9) == 4
    finally:
        env.disconnect()


# ===========================================================================
# 3. flight sanity: stays finite, and holds altitude on the shared controller
# ===========================================================================


def _fly_frame(preset: MultirotorConfig, mode: int, setpoint: np.ndarray, steps: int):
    """Flies a frame in ``mode`` under a fixed setpoint, returning the height track.

    Args:
        preset (MultirotorConfig): the frame preset to fly.
        mode (int): the flight mode to hold.
        setpoint (np.ndarray): the (4,) setpoint for that mode.
        steps (int): number of physics/control steps to run.

    Returns:
        tuple[np.ndarray, np.ndarray]: the final ``(4, 3)`` state, and the
            per-step height (world z) track of shape ``(steps,)``.
    """
    env = _make_env(preset)
    try:
        drone: Any = env.drones[0]
        env.set_mode(mode)
        env.set_setpoint(0, setpoint.copy())
        heights = np.empty(steps)
        for i in range(steps):
            env.step()
            heights[i] = np.asarray(drone.state)[3, 2]
        return np.asarray(drone.state).copy(), heights
    finally:
        env.disconnect()


@pytest.mark.parametrize("name,preset", FRAMES)
def test_frame_stays_finite(name: str, preset: MultirotorConfig):
    """Each frame's state remains finite across a 200-step mode-6 flight.

    Flown for 200 steps under a gentle ``[0.02, 0.0, 0.02, 0.0]`` mode-6 command
    (vx, vy, vr, vz), the vehicle state must never diverge to NaN/inf — the
    integration stays numerically well-behaved.

    Args:
        name (str): the frame's short name, used only for parametrize ids.
        preset (MultirotorConfig): the frame preset under test.
    """
    state, _ = _fly_frame(preset, 6, np.array([0.02, 0.0, 0.02, 0.0]), steps=200)
    assert np.all(np.isfinite(state))


@pytest.mark.parametrize("name,preset", FRAMES)
def test_frame_holds_altitude(name: str, preset: MultirotorConfig):
    """Each frame holds its 1.0 m spawn height in mode 3, on the cf2x gains.

    Under the mode-3 command ``[0.0, 0.0, 0.0, 1.0]`` (level attitude, hold
    z = 1.0 m) the frame must stay finite and settle near its spawn altitude —
    the final height within 0.35 m of 1.0 m, and it must never sink below 0.6 m
    across the whole 400-step flight. The controller is the *unmodified* cf2x
    cascade; only the geometry-derived mixer differs per airframe, so a passing
    hold shows the mixer alone makes each novel frame controllable. (The small
    steady-state droop is the z-position loop's proportional-only offset, which
    the reference cf2x shows too.)

    Args:
        name (str): the frame's short name, used only for parametrize ids.
        preset (MultirotorConfig): the frame preset under test.
    """
    state, heights = _fly_frame(preset, 3, np.array([0.0, 0.0, 0.0, 1.0]), steps=400)
    assert np.all(np.isfinite(state))
    assert abs(state[3, 2] - 1.0) < 0.35
    assert heights.min() > 0.6


# ===========================================================================
# 4. full-trajectory regression vs captured golden fixtures
# ===========================================================================


@pytest.mark.parametrize("name,preset", FRAMES)
def test_frame_trajectory_matches_golden(name: str, preset: MultirotorConfig):
    """Each frame bit-matches its captured golden mode-6 trajectory.

    The frame is driven through the shared :func:`_rollout_frame` — the exact
    function the fixture was captured with — and every ``state`` / ``aux_state``
    array must be exactly equal to the stored ``.npz`` golden (bit-exact,
    ``atol == 0``), so the capture script and this test can never drift.

    Args:
        name (str): the frame's short name, selecting the ``frame_<name>``
            fixture.
        preset (MultirotorConfig): the frame preset under test.
    """
    assert_matches_golden(f"frame_{name}", _rollout_frame(preset))


# ===========================================================================
# 5. a provably-uncontrollable airframe is rejected from geometry alone
# ===========================================================================


def test_flat_tricopter_rejected():
    """A flat 3-rotor airframe is rejected at instantiation as uncontrollable.

    Three coplanar rotors pointing straight up cannot span the four command axes
    (roll, pitch, yaw, thrust), so the geometry-derived allocation matrix is at
    most rank 3. The framework must detect this from the config geometry alone
    and refuse to instantiate the vehicle, raising a ``ValueError`` mentioning
    the deficient ``rank`` — no simulation or hand analysis required.
    """
    flat_tri = MultirotorConfig(
        urdf_path="vehicles/tri_flat/tri_flat.urdf",
        control_hz=120,
        rotors=RotorsConfig(
            rotors=[
                RotorSpec(
                    link_id=i,
                    thrust_coef=_THRUST_COEF,
                    torque_coef=(-1) ** i * _TORQUE_COEF,
                    max_rpm=_MAX_RPM,
                    tau=0.01,
                    thrust_unit=(0.0, 0.0, 1.0),
                )
                for i in range(3)
            ]
        ),
        mixer=GeometryMixerConfig(),
        controller=None,
    )
    with pytest.raises(ValueError, match="rank"):
        _make_env(flat_tri)
