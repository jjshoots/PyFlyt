"""Tests for the 2.0 config-driven Aviary."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import rollout_fleet, rollout_quadx_mode
from pybullet_utils import bullet_client

from PyFlyt.base import ClassInstance
from PyFlyt.core.components.base import SimulationHandle
from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X

SEED = 42


@pytest.mark.parametrize("mode", [-1, 0, 7])
def test_new_aviary_matches_golden(mode: int) -> None:
    """The 2.0 Aviary reproduces the captured golden QuadX trajectory.

    The golden fixtures were captured from the current 2.0 stack, which is proven
    bit-exact to PyFlyt 1.0 in git history for modes -1 and 0; asserting against
    them freezes the 1.0-equivalent behaviour without importing any 1.0 code.
    Mode 7 adds the hover-thrust feedforward, which 1.0 lacks.

    Args:
        mode (int): the flight mode driven during the trajectory.
    """
    assert_matches_golden(f"quadx_mode_{mode}", rollout_quadx_mode(mode))


def test_aviary_config_round_trip() -> None:
    """The full aviary config tree round-trips with a stable hash."""
    config = AviaryConfig(drones=[QUADX_CF2X], physics_hz=240)
    restored = AviaryConfig.model_validate(config.model_dump())
    assert restored == config
    assert restored.hash == config.hash

    moved = AviaryConfig(drones=[QUADX_CF2X.with_pose((1.0, 2.0, 3.0))])
    assert moved.hash != config.hash


def test_aviary_is_a_class_instance_owning_its_client() -> None:
    """The Aviary is a ClassInstance built from its config, and owns a client."""
    config = AviaryConfig(drones=[QUADX_CF2X])
    aviary = config.instantiate(np_random=np.random.default_rng(SEED))
    assert isinstance(aviary, ClassInstance)
    assert aviary.config is config
    assert not isinstance(aviary, bullet_client.BulletClient)
    assert isinstance(aviary.client, bullet_client.BulletClient)
    assert aviary.wind_field is None
    aviary.disconnect()


def test_aviary_connect_prints_nothing(capfd: pytest.CaptureFixture[str]) -> None:
    """Making an Aviary prints no ``argv[0]=`` line from PyBullet's C code.

    PyBullet prints with C stdio, which buffers when stdout is not a terminal,
    so the C buffers are flushed before the file descriptors are read.

    Args:
        capfd (pytest.CaptureFixture[str]): captures file descriptors 1 and 2.
    """
    libc = ctypes.CDLL(None)
    libc.fflush(None)
    capfd.readouterr()

    aviary = AviaryConfig(drones=[QUADX_CF2X]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    aviary.disconnect()

    libc.fflush(None)
    captured = capfd.readouterr()
    assert "argv[" not in captured.out + captured.err


def test_aviary_satisfies_simulation_handle() -> None:
    """The Aviary is a valid ``DroneContext.p``: pyright checks the assignment.

    At runtime, the handle's PyBullet subset reaches the owned client.
    """
    aviary = AviaryConfig(drones=[QUADX_CF2X]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    handle: SimulationHandle = aviary
    uav_id = aviary.drones[0].Id

    position, orientation = handle.getBasePositionAndOrientation(uav_id)
    expected = aviary.client.getBasePositionAndOrientation(uav_id)
    assert (position, orientation) == expected
    assert handle.getNumJoints(uav_id) == aviary.client.getNumJoints(uav_id)
    assert handle.LINK_FRAME == aviary.client.LINK_FRAME
    assert handle.WORLD_FRAME == aviary.client.WORLD_FRAME

    # the calls the onboard camera renders through
    assert handle.getQuaternionFromEuler((0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0, 1.0)
    assert handle.getEulerFromQuaternion((0.0, 0.0, 0.0, 1.0)) == (0.0, 0.0, 0.0)
    projection = handle.computeProjectionMatrixFOV(
        fov=90.0, aspect=1.0, nearVal=0.1, farVal=255.0
    )
    view = handle.computeViewMatrix(
        cameraEyePosition=(0.0, 0.0, 1.0),
        cameraTargetPosition=(1.0, 0.0, 1.0),
        cameraUpVector=(0.0, 0.0, 1.0),
    )
    assert len(projection) == len(view) == 16
    width, height, rgba, depth, segmentation = handle.getCameraImage(
        width=8, height=4, viewMatrix=view, projectionMatrix=projection
    )
    assert (width, height) == (8, 4)
    assert np.asarray(rgba).size == 8 * 4 * 4
    assert np.asarray(depth).size == np.asarray(segmentation).size == 8 * 4

    assert handle.elapsed_time == 0.0
    assert handle.wind_field is None

    aviary.step()
    assert handle.elapsed_time == aviary.physics_steps / aviary.physics_hz
    aviary.disconnect()


def test_pybullet_names_are_not_forwarded_to_the_client() -> None:
    """The aviary forwards nothing: raw pybullet is reached through `aviary.client`.

    Regression guard: `Aviary.__getattr__` used to delegate every unknown
    attribute to the client, which hid typos and leaked the pybullet API.
    """
    aviary = AviaryConfig(drones=[QUADX_CF2X]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    try:
        assert "__getattr__" not in vars(type(aviary))
        assert aviary.client.getNumBodies() == 2
        with pytest.raises(AttributeError, match="getNumBodies"):
            aviary.getNumBodies()  # pyright: ignore[reportAttributeAccessIssue]
        with pytest.raises(AttributeError, match="loadURDF"):
            aviary.loadURDF  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        aviary.disconnect()


def test_heterogeneous_fleet_matches_golden() -> None:
    """A mixed quadx/fixedwing/rocket fleet reproduces its golden rollout.

    The golden fleet trajectory was captured from the current 2.0 stack (proven
    bit-exact to PyFlyt 1.0 in git history), covering per-drone state and
    aux_state over a mode-0 rollout of all three vehicle types at once.
    """
    assert_matches_golden("fleet", rollout_fleet())


def test_fleet_config_serializes_polymorphically() -> None:
    """A mixed-fleet config round-trips through JSON with variants intact."""
    from PyFlyt.core.vehicles.fixedwing import FixedwingConfig
    from PyFlyt.core.vehicles.multirotor import MultirotorConfig
    from PyFlyt.core.vehicles.presets import FIXEDWING_DEFAULT, ROCKET_DEFAULT
    from PyFlyt.core.vehicles.rocket import RocketConfig

    config = AviaryConfig(drones=[QUADX_CF2X, FIXEDWING_DEFAULT, ROCKET_DEFAULT])
    restored = AviaryConfig.model_validate_json(config.model_dump_json())
    assert restored == config
    assert isinstance(restored.drones[0], MultirotorConfig)
    assert isinstance(restored.drones[1], FixedwingConfig)
    assert isinstance(restored.drones[2], RocketConfig)
    assert restored.hash == config.hash


def test_camera_capture() -> None:
    """A drone with a CameraConfig captures rgba/depth/seg images each step."""
    from PyFlyt.core.vehicles.camera import CameraConfig

    drone = QUADX_CF2X.replace({"camera": CameraConfig()})
    env = AviaryConfig(drones=[drone]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    env.set_mode(6)
    for _ in range(20):
        env.step()
        d = env.drones[0]
        assert isinstance(d.rgbaImg, np.ndarray) and d.rgbaImg.shape[-1] == 4
        assert isinstance(d.depthImg, np.ndarray) and d.depthImg.shape[-1] == 1
        assert isinstance(d.segImg, np.ndarray) and d.segImg.shape[-1] == 1
    env.disconnect()


def test_camera_resolution_is_height_then_width() -> None:
    """`CameraConfig.resolution` is (height, width): the images come out in that shape."""
    from PyFlyt.core.vehicles.camera import CameraConfig

    drone = QUADX_CF2X.replace({"camera": CameraConfig(resolution=(24, 48))})
    env = AviaryConfig(drones=[drone]).instantiate(
        np_random=np.random.default_rng(SEED)
    )
    env.step()
    d = env.drones[0]
    assert d.rgbaImg.shape == (24, 48, 4)
    assert d.depthImg.shape == (24, 48, 1)
    assert d.segImg.shape == (24, 48, 1)
    env.disconnect()
    assert "(height, width)" in str(CameraConfig.__doc__)


@pytest.mark.parametrize("numpy_enabled", [True, False])
def test_check_numpy_warns_only_when_pybullet_lacks_numpy(
    monkeypatch: pytest.MonkeyPatch, numpy_enabled: bool
) -> None:
    """`check_numpy` warns when PyBullet was built without numpy, and only then."""
    import warnings

    from PyFlyt.core.utils import compile_helpers

    monkeypatch.setattr(compile_helpers.p, "isNumpyEnabled", lambda: numpy_enabled)
    if numpy_enabled:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile_helpers.check_numpy()
    else:
        with pytest.warns(RuntimeWarning, match="Numpy functionality"):
            compile_helpers.check_numpy()


# ==================================================================== #
# Aviary command input: checked up front, before any drone changes
# ==================================================================== #


def _two_quadx() -> Aviary:
    """Builds a seeded Aviary with two QuadX drones side by side.

    Returns:
        Aviary: the live simulation; the caller disconnects it.
    """
    return AviaryConfig(
        drones=[
            QUADX_CF2X.with_pose((0.0, 0.0, 1.0)),
            QUADX_CF2X.with_pose((1.0, 0.0, 1.0)),
        ]
    ).instantiate(np_random=np.random.default_rng(SEED))


def test_set_armed_takes_any_sequence() -> None:
    """A tuple or array of settings arms drone by drone, as a list does."""
    env = _two_quadx()
    try:
        env.set_armed((False, True))
        assert env.armed_drones == [env.drones[1]]
        env.set_armed(np.array([True, False]))
        assert env.armed_drones == [env.drones[0]]
        env.set_armed([1, 1])
        assert env.armed_drones == env.drones
        env.set_armed(False)
        assert env.armed_drones == []
        with pytest.raises(ValueError, match="one value per drone"):
            env.set_armed((True,))
        with pytest.raises(TypeError, match="drone 1"):
            env.set_armed([True, "yes"])  # pyright: ignore[reportArgumentType]
    finally:
        env.disconnect()


def test_set_mode_checks_every_drone_before_changing_any() -> None:
    """A bad mode names its drone and leaves every drone in its current mode."""
    env = _two_quadx()
    try:
        env.set_mode(0)
        with pytest.raises(ValueError, match="drone 1 must be one of"):
            env.set_mode([7, 99])
        assert [drone.mode for drone in env.drones] == [0, 0]
        with pytest.raises(TypeError, match="drone 0 must be an int"):
            env.set_mode([1.5, 0])  # pyright: ignore[reportArgumentType]

        env.set_mode((7, 6))
        assert [drone.mode for drone in env.drones] == [7, 6]
        env.set_mode(np.array([0, 0]))
        assert [drone.mode for drone in env.drones] == [0, 0]
    finally:
        env.disconnect()


def test_set_setpoint_checks_the_shape_for_the_mode() -> None:
    """A wrong-length setpoint is rejected; a list is stored as a float array."""
    env = _two_quadx()
    try:
        env.set_mode(0)
        with pytest.raises(
            ValueError, match=r"drone 1 in mode 0 must have shape \(4,\)"
        ):
            env.set_setpoint(1, np.zeros(3))
        with pytest.raises(TypeError, match="drone 0 must be a numeric sequence"):
            env.set_setpoint(0, "fast")  # pyright: ignore[reportArgumentType]
        with pytest.raises(IndexError, match="out of range"):
            env.set_setpoint(2, np.zeros(4))

        env.set_setpoint(0, [0.0, 0.0, 0.0, 1.0])
        assert isinstance(env.drones[0].setpoint, np.ndarray)
        assert env.drones[0].setpoint.dtype == np.float64
        env.step()

        setpoint = np.array([0.0, 0.0, 0.0, 1.0])
        env.set_setpoint(1, setpoint)
        assert env.drones[1].setpoint is setpoint
    finally:
        env.disconnect()


def test_set_all_setpoints_checks_every_drone_before_changing_any() -> None:
    """One bad setpoint names its drone and leaves every setpoint as it was."""
    env = _two_quadx()
    try:
        env.set_mode(0)
        before = [drone.setpoint for drone in env.drones]
        with pytest.raises(ValueError, match=r"drone 1 in mode 0 must have shape"):
            env.set_all_setpoints([np.ones(4), np.ones(3)])
        assert all(d.setpoint is b for d, b in zip(env.drones, before))
        with pytest.raises(ValueError, match="one setpoint per drone"):
            env.set_all_setpoints(np.ones((3, 4)))

        env.set_all_setpoints(([0.0, 0.0, 0.0, 1.0], (0.0, 0.0, 0.0, 2.0)))
        assert env.drones[1].setpoint[3] == 2.0
        env.step()
    finally:
        env.disconnect()
