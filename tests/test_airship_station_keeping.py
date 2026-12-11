"""Tests the airship family base and the airship station-keeping env.

Covers:
- the Gymnasium API: spaces, ``check_env``, seeded determinism, rendering
  (section 1)
- the config: JSON round-trip, rejection of bad fields, reset options
  (section 2)
- the reward and the end of an episode: the failure penalty, the on-station
  bonus, the distance shaping, the heading gate (section 3)
- the task: the wind, the spawn box, a passive airship drifts away, a scripted
  controller holds the station (section 4)
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pydantic
import pytest
from gymnasium import spaces
from gymnasium.error import Error
from gymnasium.utils.env_checker import check_env, data_equivalence

from PyFlyt.base.types import FloatArray, Vec3
from PyFlyt.core.wind import PowerLawWindConfig
from PyFlyt.env_base.env_config import FAILURE_PENALTY
from PyFlyt.gymnasium_envs.airship_envs.airship_base_env import airship_action_bounds
from PyFlyt.gymnasium_envs.airship_envs.airship_station_keeping_env import (
    AirshipStationKeepingEnv,
    AirshipStationKeepingEnvConfig,
)

SEED = 42

_IGNORED_CHECK_ENV_WARNINGS = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is -infinity. This is probably too high.",
        "A Box observation space minimum value is infinity. This is probably too low.",
        "A Box observation space maximum value is infinity. This is probably too high.",
    ]
]

_TILT_LIMIT = math.pi / 3.0


def _config(**overrides: object) -> AirshipStationKeepingEnvConfig:
    """The default config with some fields changed.

    Args:
        **overrides (object): the fields to change.

    Returns:
        AirshipStationKeepingEnvConfig: the derived config.
    """
    return AirshipStationKeepingEnvConfig().replace(overrides)


def _teleport(env: AirshipStationKeepingEnv, position: Vec3) -> None:
    """Moves the airship to a position, keeps its orientation, stops it.

    Args:
        env (AirshipStationKeepingEnv): a reset env.
        position (Vec3): the new position, m.
    """
    client = env.aviary.client
    drone_id = env.aviary.drones[0].Id
    _, orientation = client.getBasePositionAndOrientation(drone_id)
    client.resetBasePositionAndOrientation(drone_id, position, orientation)
    client.resetBaseVelocity(drone_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])


def _wrap(angle: float) -> float:
    """Wraps an angle to [-pi, pi).

    Args:
        angle (float): the angle, rad.

    Returns:
        float: the wrapped angle, rad.
    """
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class _StationKeeper:
    """A scripted force-vectoring controller for flight mode 0.

    A PD law on the position gives a desired force; the airship yaws to point
    its nose along the horizontal force and tilts its thrusters to split the
    force between forward and up. Two hysteresis rules stop chatter.
    """

    def __init__(self) -> None:
        """Starts with forward thrust and no heading target."""
        self.thrust_sign: float = 1.0
        self.heading: None | float = None

    def action(self, env: AirshipStationKeepingEnv) -> FloatArray:
        """The `[forward, yaw, climb]` command for the current state.

        Args:
            env (AirshipStationKeepingEnv): the env, read through its aviary.

        Returns:
            FloatArray: the action.
        """
        ang_vel, ang_pos, lin_vel_body, lin_pos = env.aviary.state(0)
        client = env.aviary.client
        rotation = np.array(
            client.getMatrixFromQuaternion(client.getQuaternionFromEuler(ang_pos))
        ).reshape(3, 3)
        lin_vel = rotation @ lin_vel_body
        error = env.station - lin_pos

        force_h = 0.6 * error[:2] - 2.0 * lin_vel[:2]
        force_z = 1.0 * error[2] - 2.0 * lin_vel[2]
        yaw = float(ang_pos[2])
        if self.heading is None:
            self.heading = yaw
        if np.linalg.norm(force_h) > 0.15:
            self.heading = math.atan2(force_h[1], force_h[0])

        force_x = float(force_h[0] * math.cos(yaw) + force_h[1] * math.sin(yaw))
        yaw_cmd = float(
            np.clip(0.8 * _wrap(self.heading - yaw) - 0.6 * ang_vel[2], -1.0, 1.0)
        )
        if abs(force_x) > 0.2:
            self.thrust_sign = 1.0 if force_x > 0.0 else -1.0
        sign = self.thrust_sign
        tilt = float(
            np.clip(
                math.atan2(sign * force_z, sign * force_x), -_TILT_LIMIT, _TILT_LIMIT
            )
        )
        pwm = sign * math.sqrt(min(math.hypot(force_x, force_z), 10.0) / 10.0)
        return np.array([pwm, yaw_cmd, tilt / _TILT_LIMIT])


# ===================================================================== #
# 1. the Gymnasium API
# ===================================================================== #


def test_default_env_spaces() -> None:
    """The default env observes 25 values and acts with 3 finite values."""
    env = AirshipStationKeepingEnvConfig().instantiate()
    try:
        assert env.observation_space.shape == (25,)
        assert env.observation_space.dtype == np.float64
        action_space = env.action_space
        assert isinstance(action_space, spaces.Box)
        assert action_space.shape == (3,)
        np.testing.assert_array_equal(action_space.low, -np.ones(3))
        np.testing.assert_array_equal(action_space.high, np.ones(3))
    finally:
        env.close()


def test_check_env() -> None:
    """Gymnasium's ``check_env`` passes with only the infinite-bound warnings."""
    env = AirshipStationKeepingEnvConfig().instantiate()
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            check_env(env, skip_render_check=True)
        for warning_message in caught_warnings:
            assert isinstance(warning_message.message, Warning)
            if warning_message.message.args[0] not in _IGNORED_CHECK_ENV_WARNINGS:
                raise Error(f"Unexpected warning: {warning_message.message}")
    finally:
        env.close()


def test_seeded_episodes_are_identical() -> None:
    """Two envs reset with one seed give the same episode; another seed differs."""
    envs = [AirshipStationKeepingEnvConfig().instantiate() for _ in range(3)]
    try:
        first = [env.reset(seed=SEED) for env in envs[:2]]
        assert data_equivalence(first[0], first[1])
        for env in envs[:2]:
            env.action_space.seed(SEED)
        for _ in range(100):
            results = [env.step(env.action_space.sample()) for env in envs[:2]]
            assert data_equivalence(results[0], results[1])

        other_obs, _ = envs[2].reset(seed=SEED + 1)
        assert not np.array_equal(other_obs, first[0][0])
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize(
    ("angle_representation", "station_yaw", "size"),
    [("quaternion", None, 25), ("euler", None, 24), ("quaternion", 0.5, 27)],
)
def test_observation_is_inside_its_space(
    angle_representation: str, station_yaw: None | float, size: int
) -> None:
    """The observation has its documented size and stays inside its space."""
    config = _config(angle_representation=angle_representation, station_yaw=station_yaw)
    env = config.instantiate()
    try:
        obs, _ = env.reset(seed=SEED)
        assert obs.shape == (size,)
        assert env.observation_space.contains(obs)
        env.action_space.seed(SEED)
        for _ in range(50):
            obs, *_ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_raw_mode_action_space() -> None:
    """Flight mode -1 acts with 2 pwms and 2 tilts, each in [-1, 1]."""
    env = _config(flight_mode=-1).instantiate()
    try:
        action_space = env.action_space
        assert isinstance(action_space, spaces.Box)
        assert action_space.shape == (4,)
        np.testing.assert_array_equal(action_space.low, -np.ones(4))
        np.testing.assert_array_equal(action_space.high, np.ones(4))
        obs, _ = env.reset(seed=SEED)
        assert obs.shape == (26,)
        obs, *_ = env.step(np.zeros(4))
        assert obs.shape == (26,)
    finally:
        env.close()


def test_mode_zero_needs_two_thrusters() -> None:
    """The [forward, yaw, climb] action is refused for another thruster count."""
    with pytest.raises(ValueError, match="flight_mode"):
        airship_action_bounds(0, 3, ())
    assert len(airship_action_bounds(-1, 3, ()).low) == 6


def test_rgb_array_render() -> None:
    """An ``rgb_array`` env shows the station marker and returns RGB frames."""
    env = _config(render_resolution=(32, 48)).instantiate(render_mode="rgb_array")
    try:
        env.reset(seed=SEED)
        assert env.station_visual is not None
        frame = env.render()
        assert frame.shape == (32, 48, 3)
        assert frame.dtype == np.uint8
    finally:
        env.close()


# ===================================================================== #
# 2. the config
# ===================================================================== #


def test_config_json_round_trip() -> None:
    """The config survives JSON with its value, its hash and its wind class."""
    config = _config(
        wind=PowerLawWindConfig(reference_velocity=(0.0, 1.0, 0.0)),
        station_yaw=0.5,
        agent_hz=60,
    )
    restored = AirshipStationKeepingEnvConfig.model_validate_json(
        config.model_dump_json()
    )
    assert restored == config
    assert restored.hash == config.hash
    assert type(restored.wind) is PowerLawWindConfig

    still = _config(wind=None)
    restored_still = AirshipStationKeepingEnvConfig.model_validate_json(
        still.model_dump_json()
    )
    assert restored_still == still
    assert restored_still.wind is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"station_tolerance": 10.0}, "station_tolerance"),
        ({"spawn_offset": (9.0, 9.0, 0.0)}, "max_station_distance"),
        ({"start_pos": (0.0, 0.0, 1.2)}, "MIN_SPAWN_HEIGHT"),
        ({"flight_mode": 7}, "flight_mode"),
        ({"sparse_reward": 1}, "sparse_reward"),
    ],
)
def test_config_rejects_bad_fields(overrides: dict[str, object], match: str) -> None:
    """A bad field fails at construction, with a message that names it."""
    with pytest.raises(pydantic.ValidationError, match=match):
        AirshipStationKeepingEnvConfig.model_validate(overrides)


def test_reset_rejects_an_unknown_option() -> None:
    """The env takes no reset option; an unknown key raises."""
    env = AirshipStationKeepingEnvConfig().instantiate()
    try:
        with pytest.raises(pydantic.ValidationError, match="x"):
            env.reset(seed=SEED, options={"x": 1})
    finally:
        env.close()


# ===================================================================== #
# 3. reward and end of episode
# ===================================================================== #


@pytest.mark.parametrize(
    ("offset", "flag"),
    [((11.0, 0.0, 0.0), "out_of_bounds"), (None, "collision")],
)
def test_failure_step_reward_is_the_failure_penalty(
    offset: None | Vec3, flag: str
) -> None:
    """Drifting off the station or touching the floor ends the step at the penalty."""
    env = AirshipStationKeepingEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        if offset is None:
            target: Vec3 = (0.0, 0.0, -0.1)
        else:
            x, y, z = env.station + np.array(offset)
            target = (float(x), float(y), float(z))
        _teleport(env, target)
        _, reward, termination, _, info = env.step(np.zeros(3))
        assert termination
        assert info[flag]
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_on_station_step_reward() -> None:
    """A sparse step on station earns 1.0 for each of its 4 control steps."""
    config = _config(sparse_reward=True, spawn_offset=(0.0, 0.0, 0.0), wind=None)
    env = config.instantiate()
    try:
        env.reset(seed=SEED)
        _, reward, termination, truncation, info = env.step(np.zeros(3))
        assert not (termination or truncation)
        assert reward == pytest.approx(-0.1 + 4 * 1.0)
        assert info["on_station"]
        assert info["time_on_station"] == pytest.approx(4 / 120)
    finally:
        env.close()


def test_dense_reward_penalizes_distance() -> None:
    """At 3 m from the station, each control step costs 3 / 10 of a point."""
    env = _config(wind=None).instantiate()
    try:
        env.reset(seed=SEED)
        x, y, z = env.station + np.array([3.0, 0.0, 0.0])
        _teleport(env, (float(x), float(y), float(z)))
        _, reward, _, _, info = env.step(np.zeros(3))
        assert -0.1 - 4 * 0.31 <= reward <= -0.1 - 4 * 0.29
        assert not info["on_station"]
    finally:
        env.close()


def test_heading_target_gates_on_station() -> None:
    """With a heading target, the airship is not on station at the wrong heading."""
    config = _config(
        station_yaw=math.pi / 2,
        spawn_offset=(0.0, 0.0, 0.0),
        spawn_yaw_range=0.0,
        wind=None,
    )
    env = config.instantiate()
    try:
        _, info = env.reset(seed=SEED)
        assert info["distance_to_station"] < 0.1
        assert info["on_station"] is False
        assert info["heading_error"] == pytest.approx(math.pi / 2, abs=0.05)
    finally:
        env.close()


# ===================================================================== #
# 4. the task
# ===================================================================== #


def test_env_flies_in_its_configured_wind() -> None:
    """The aviary flies in the config's wind; ``wind=None`` is still air."""
    config = AirshipStationKeepingEnvConfig()
    env = config.instantiate()
    still = _config(wind=None).instantiate()
    try:
        env.reset(seed=SEED)
        assert env.aviary.config.wind == config.wind
        assert env.aviary.wind_field is not None
        still.reset(seed=SEED)
        assert still.aviary.wind_field is None
    finally:
        env.close()
        still.close()


def test_spawn_is_random_within_the_box() -> None:
    """Each seed spawns the airship at a new pose inside the spawn box."""
    config = AirshipStationKeepingEnvConfig()
    env = config.instantiate()
    try:
        poses = []
        for seed in range(5):
            env.reset(seed=seed)
            drone = env.aviary.config.drones[0]
            offset = np.subtract(drone.start_pos, config.start_pos)
            assert np.all(np.abs(offset) <= np.array(config.spawn_offset))
            assert abs(drone.start_orn_euler[2]) <= math.pi
            poses.append((*drone.start_pos, drone.start_orn_euler[2]))
        assert len(set(poses)) == 5
    finally:
        env.close()


def test_zero_action_drifts_off_station() -> None:
    """With no command, the wind pushes the airship out: the task is not passive."""
    env = AirshipStationKeepingEnvConfig().instantiate()
    try:
        env.reset(seed=0)
        termination, truncation = False, False
        info: dict[str, bool | int | float] = {}
        while not (termination or truncation):
            _, _, termination, truncation, info = env.step(np.zeros(3))
        assert termination
        assert not truncation
        assert info["out_of_bounds"]
    finally:
        env.close()


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scripted_controller_holds_station(seed: int) -> None:
    """A scripted controller holds the station for 40 s or more of 60 s."""
    env = AirshipStationKeepingEnvConfig().instantiate()
    try:
        env.reset(seed=seed)
        pilot = _StationKeeper()
        termination, truncation = False, False
        info: dict[str, bool | int | float] = {}
        while not (termination or truncation):
            _, _, termination, truncation, info = env.step(pilot.action(env))
        assert not termination
        assert truncation
        assert info["time_on_station"] >= 40.0
    finally:
        env.close()
