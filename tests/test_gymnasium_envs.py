"""Tests the PyFlyt Gymnasium envs: the Gymnasium API, the configs and the payloads.

Covers:
- every registered env passes Gymnasium's ``check_env``, is deterministic under
  a seed, and renders (sections 1 and 2)
- the waypoint envs flatten through ``FlattenWaypointEnv`` (section 2)
- one config per env: default construction, ``instantiate``, round-trip, and
  rejection of bad fields (section 3)
- typed payloads: the keys of the dumped info, and the parsing of reset
  options (section 4)
- behaviours the owner ruled on (2026-12-10), one regression test each
  (section 5)
- the shared hooks and sizes of the env bases: env wind, scene obstacles, the
  QuadX bases for any rotor count, the fixed-wing bases for any actuator
  count (section 6)
- the hooks that return config write no task state, R21 (section 7)
"""

from __future__ import annotations

import itertools
import math
import warnings

import gymnasium as gym
import numpy as np
import pydantic
import pytest
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
from gymnasium.error import Error
from gymnasium.utils.env_checker import check_env, data_equivalence
from tiers import slow_except

from PyFlyt.base import Randomizer, ScaledConfig
from PyFlyt.base.types import FloatArray
from PyFlyt.core.simulation import AnyWindFieldConfig, ObstacleSpec
from PyFlyt.core.vehicles import (
    CameraConfig,
    DroneConfig,
    FixedwingConfig,
    ModeController,
    ModeControllerConfig,
    MultirotorConfig,
    SetpointBounds,
)
from PyFlyt.core.vehicles.presets import (
    FIXEDWING_DEFAULT,
    GLIDER,
    HEX_X,
    OCT_X,
    QUADX_CF2X,
    Y6,
)
from PyFlyt.core.vehicles.rocket import Rocket
from PyFlyt.core.wind import ConstantWindConfig, GustWindConfig
from PyFlyt.env_base import (
    FAILURE_PENALTY,
    QUADX_SETPOINT_KINDS,
    EnvConfig,
    RenderMode,
    WaypointHandlerConfig,
    parse_reset_options,
    quadx_action_bounds,
)
from PyFlyt.gymnasium_envs import (
    AirshipStationKeepingEnv,
    AirshipStationKeepingEnvConfig,
    FixedwingThermalSoaringEnv,
    FixedwingThermalSoaringEnvConfig,
    FixedwingWaypointsEnv,
    FixedwingWaypointsEnvConfig,
    FlattenWaypointEnv,
    MultirotorRotorFaultEnv,
    MultirotorRotorFaultEnvConfig,
    MultirotorWaypointsEnv,
    MultirotorWaypointsEnvConfig,
    QuadplaneTransitionEnv,
    QuadplaneTransitionEnvConfig,
    QuadXBallInCupEnv,
    QuadXBallInCupEnvConfig,
    QuadXEnvConfig,
    QuadXGatesEnv,
    QuadXGatesEnvConfig,
    QuadXHoverEnv,
    QuadXHoverEnvConfig,
    QuadXObstacleAvoidanceEnv,
    QuadXObstacleAvoidanceEnvConfig,
    QuadXPlatformLandingEnv,
    QuadXPlatformLandingEnvConfig,
    QuadXPoleBalanceEnv,
    QuadXPoleBalanceEnvConfig,
    QuadXPoleWaypointsEnv,
    QuadXPoleWaypointsEnvConfig,
    QuadXWaypointsEnv,
    QuadXWaypointsEnvConfig,
    RocketLandingEnv,
    RocketLandingEnvConfig,
    RocketResetOptions,
    _rocket_landing_wind_config,
)
from PyFlyt.gymnasium_envs.base_env import PyFlytBaseEnv

SEED = 42


# the default config, the env class and the info keys of every registered env
_BASE_INFO_KEYS = {"out_of_bounds", "env_complete", "collision"}
_ENVS: dict[str, tuple[EnvConfig[DroneConfig], type[PyFlytBaseEnv], set[str]]] = {
    "PyFlyt/QuadX-Hover-v5": (QuadXHoverEnvConfig(), QuadXHoverEnv, _BASE_INFO_KEYS),
    "PyFlyt/QuadX-Pole-Balance-v5": (
        QuadXPoleBalanceEnvConfig(),
        QuadXPoleBalanceEnv,
        _BASE_INFO_KEYS,
    ),
    "PyFlyt/QuadX-Ball-In-Cup-v5": (
        QuadXBallInCupEnvConfig(),
        QuadXBallInCupEnv,
        _BASE_INFO_KEYS | {"self_collision"},
    ),
    "PyFlyt/Rocket-Landing-v5": (
        RocketLandingEnvConfig(),
        RocketLandingEnv,
        {"out_of_bounds", "env_complete", "fatal_collision"},
    ),
    "PyFlyt/QuadX-Waypoints-v5": (
        QuadXWaypointsEnvConfig(),
        QuadXWaypointsEnv,
        _BASE_INFO_KEYS | {"num_targets_reached"},
    ),
    "PyFlyt/QuadX-Pole-Waypoints-v5": (
        QuadXPoleWaypointsEnvConfig(),
        QuadXPoleWaypointsEnv,
        _BASE_INFO_KEYS | {"num_targets_reached"},
    ),
    "PyFlyt/Fixedwing-Waypoints-v5": (
        FixedwingWaypointsEnvConfig(),
        FixedwingWaypointsEnv,
        _BASE_INFO_KEYS | {"num_targets_reached"},
    ),
    "PyFlyt/QuadX-Gates-v4": (QuadXGatesEnvConfig(), QuadXGatesEnv, _BASE_INFO_KEYS),
    # the unverified envs (`UNVERIFIED_ENV_IDS`)
    "PyFlyt/QuadX-Obstacle-Avoidance-v0": (
        QuadXObstacleAvoidanceEnvConfig(),
        QuadXObstacleAvoidanceEnv,
        _BASE_INFO_KEYS | {"obstacle_collision", "distance_to_goal"},
    ),
    "PyFlyt/QuadX-Platform-Landing-v0": (
        QuadXPlatformLandingEnvConfig(),
        QuadXPlatformLandingEnv,
        _BASE_INFO_KEYS | {"platform_contact", "hard_landing"},
    ),
    "PyFlyt/Multirotor-Waypoints-v0": (
        MultirotorWaypointsEnvConfig(),
        MultirotorWaypointsEnv,
        _BASE_INFO_KEYS | {"num_targets_reached", "frame_index"},
    ),
    "PyFlyt/Multirotor-Rotor-Fault-v0": (
        MultirotorRotorFaultEnvConfig(),
        MultirotorRotorFaultEnv,
        _BASE_INFO_KEYS | {"fault_active", "num_faults_active"},
    ),
    "PyFlyt/Fixedwing-Thermal-Soaring-v0": (
        FixedwingThermalSoaringEnvConfig(),
        FixedwingThermalSoaringEnv,
        _BASE_INFO_KEYS | {"ground_strike", "altitude_gain"},
    ),
    "PyFlyt/Quadplane-Transition-v0": (
        QuadplaneTransitionEnvConfig(),
        QuadplaneTransitionEnv,
        _BASE_INFO_KEYS | {"num_targets_reached", "transitioned", "wing_borne"},
    ),
    "PyFlyt/Rocket-Landing-Wind-v0": (
        _rocket_landing_wind_config(),
        RocketLandingEnv,
        {"out_of_bounds", "env_complete", "fatal_collision"},
    ),
    "PyFlyt/Airship-Station-Keeping-v0": (
        AirshipStationKeepingEnvConfig(),
        AirshipStationKeepingEnv,
        _BASE_INFO_KEYS
        | {"distance_to_station", "heading_error", "on_station", "time_on_station"},
    ),
}
_WAYPOINT_ENV_IDS = [
    "PyFlyt/QuadX-Waypoints-v5",
    "PyFlyt/QuadX-Pole-Waypoints-v5",
    "PyFlyt/Fixedwing-Waypoints-v5",
    "PyFlyt/Multirotor-Waypoints-v0",
]
_NORMAL_ENV_IDS = [
    "PyFlyt/QuadX-Hover-v5",
    "PyFlyt/QuadX-Pole-Balance-v5",
    "PyFlyt/QuadX-Ball-In-Cup-v5",
    "PyFlyt/Rocket-Landing-v5",
    "PyFlyt/QuadX-Platform-Landing-v0",
    "PyFlyt/Rocket-Landing-Wind-v0",
    "PyFlyt/Airship-Station-Keeping-v0",
]


def _sweep(env_ids: list[str]) -> list[tuple[str, EnvConfig[DroneConfig]]]:
    """Builds the angle representation by reward sparsity sweep of some envs.

    Args:
        env_ids (list[str]): the ids of the envs to sweep.

    Returns:
        list[tuple[str, EnvConfig[DroneConfig]]]: one (env id, config) pair
            per combination, four per env.
    """
    return [
        (
            env_id,
            _ENVS[env_id][0].replace(
                {
                    "angle_representation": angle_representation,
                    "sparse_reward": sparse_reward,
                }
            ),
        )
        for env_id, angle_representation, sparse_reward in itertools.product(
            env_ids, ["euler", "quaternion"], [True, False]
        )
    ]


_WAYPOINT_ENV_CONFIGS = _sweep(_WAYPOINT_ENV_IDS)
_ALL_ENV_CONFIGS = _sweep(_NORMAL_ENV_IDS) + _WAYPOINT_ENV_CONFIGS

# fast tier: the first config (euler, sparse reward) of each environment
_FAST_ALL = range(0, len(_ALL_ENV_CONFIGS), 4)
_FAST_WAYPOINT = range(0, len(_WAYPOINT_ENV_CONFIGS), 4)
_ALL_ENV_PARAMS = slow_except(_ALL_ENV_CONFIGS, _FAST_ALL)
# fast tier of `check_env`: also one quaternion observation (hover, sparse)
_CHECK_ENV_PARAMS = slow_except(_ALL_ENV_CONFIGS, [*_FAST_ALL, 2])
_WAYPOINT_ENV_PARAMS = slow_except(_WAYPOINT_ENV_CONFIGS, _FAST_WAYPOINT)

# fast tier: one env per vehicle family
_ENV_ID_PARAMS = slow_except(
    list(_ENVS),
    [
        list(_ENVS).index(env_id)
        for env_id in (
            "PyFlyt/QuadX-Hover-v5",
            "PyFlyt/Rocket-Landing-v5",
            "PyFlyt/Fixedwing-Waypoints-v5",
            "PyFlyt/Airship-Station-Keeping-v0",
        )
    ],
)

# can be edited depending on gymnasium version
CHECK_ENV_IGNORE_WARNINGS = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "For Box action spaces, we recommend using a symmetric and normalized space (range=[-1, 1] or [0, 1]). See https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html for more information.",
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is -infinity. This is probably too high.",
        "A Box observation space minimum value is infinity. This is probably too low.",
        "A Box observation space maximum value is infinity. This is probably too high.",
        "Human rendering should return `None`, got <class 'numpy.ndarray'>",
        "RGB-array rendering should return a numpy array in which the last axis has three dimensions, got 4",
    ]
]


def _make_env(
    env_id: str,
    config: None | EnvConfig[DroneConfig] = None,
    render_mode: None | RenderMode = None,
) -> gym.Env:
    """Makes a registered env through Gymnasium.

    Args:
        env_id (str): the registered id.
        config (None | EnvConfig[DroneConfig]): the env config; ``None`` is
            the default config of the id.
        render_mode (None | RenderMode): the render mode.

    Returns:
        gym.Env: the wrapped env.
    """
    return gym.make(env_id, config=config, render_mode=render_mode)


def _unwrapped(env: gym.Env) -> PyFlytBaseEnv:
    """Returns the PyFlyt env under Gymnasium's wrappers.

    Args:
        env (gym.Env): a made env.

    Returns:
        PyFlytBaseEnv: the unwrapped env.
    """
    unwrapped = env.unwrapped
    assert isinstance(unwrapped, PyFlytBaseEnv)
    return unwrapped


def _check_env(env: gym.Env, request: pytest.FixtureRequest) -> None:
    """Runs Gymnasium's ``check_env`` and fails on any unexpected warning.

    Args:
        env (gym.Env): the env to check.
        request (pytest.FixtureRequest): the test's request, for ``--gui``.
    """
    with warnings.catch_warnings(record=True) as caught_warnings:
        # the render check re-makes the env in every render mode, including the
        # "human" GUI window, so it only runs when `--gui` is passed
        check_env(
            env.unwrapped, skip_render_check=not request.config.getoption("--gui")
        )

    for warning_message in caught_warnings:
        assert isinstance(warning_message.message, Warning)
        if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
            raise Error(f"Unexpected warning: {warning_message.message}")


# ===================================================================== #
# 1. the Gymnasium API
# ===================================================================== #


@pytest.mark.parametrize("env_config", _CHECK_ENV_PARAMS)
def test_check_env(
    env_config: tuple[str, EnvConfig[DroneConfig]], request: pytest.FixtureRequest
) -> None:
    """Check that environment pass the gymnasium check_env."""
    env = _make_env(*env_config)
    try:
        _check_env(env, request)
    finally:
        env.close()


@pytest.mark.parametrize("env_config", _ALL_ENV_PARAMS)
def test_seeding(env_config: tuple[str, EnvConfig[DroneConfig]]) -> None:
    """Test that pyflyt seeding works."""
    env_1 = _make_env(*env_config)
    env_2 = _make_env(*env_config)
    try:
        obs_1, info_1 = env_1.reset(seed=SEED)
        obs_2, info_2 = env_2.reset(seed=SEED)
        assert data_equivalence(obs_1, obs_2)
        assert data_equivalence(info_1, info_2)
        env_1.action_space.seed(SEED)
        for _ in range(100):
            actions = env_1.action_space.sample()
            obs_1, reward_1, term_1, trunc_1, info_1 = env_1.step(actions)
            obs_2, reward_2, term_2, trunc_2, info_2 = env_2.step(actions)
            assert data_equivalence(obs_1, obs_2)
            assert reward_1 == reward_2
            assert term_1 == term_2 and trunc_1 == trunc_2
            assert data_equivalence(info_1, info_2)
    finally:
        env_1.close()
        env_2.close()


@pytest.mark.parametrize("env_config", _ALL_ENV_PARAMS)
@pytest.mark.parametrize(
    "render_mode", [pytest.param("human", marks=pytest.mark.gui), "rgb_array"]
)
def test_render(
    env_config: tuple[str, EnvConfig[DroneConfig]], render_mode: RenderMode
) -> None:
    """Test that pyflyt rendering works."""
    env = _make_env(*env_config, render_mode=render_mode)
    try:
        env.reset(seed=SEED)
        env.action_space.seed(SEED)
        frames = []
        for _ in range(10):
            frames.append(env.render())
            env.step(env.action_space.sample())
    finally:
        env.close()

    for frame in frames:
        assert isinstance(frame, np.ndarray), (
            f"Expected render frames to be of type `np.ndarray`, got {type(frame)}."
        )
        assert frame.shape == (480, 480, 3), (
            f"Expected a (480, 480, 3) rendered image, got {frame.shape}."
        )


def test_invalid_render_mode_is_rejected() -> None:
    """A render mode outside the env's metadata raises at construction."""
    with pytest.raises(ValueError, match="Invalid render mode"):
        QuadXHoverEnv(render_mode="ansi")  # pyright: ignore[reportArgumentType]


def test_step_before_reset_is_rejected() -> None:
    """An env that was never reset has no simulation, and says so."""
    env = QuadXHoverEnvConfig().instantiate()
    with pytest.raises(RuntimeError, match="call `reset\\(\\)` first"):
        env.step(env.action_space.sample())
    env.close()


# ===================================================================== #
# 2. task envs
# ===================================================================== #


@pytest.mark.parametrize("env_config", _WAYPOINT_ENV_PARAMS)
@pytest.mark.parametrize("context_length", [2, pytest.param(8, marks=pytest.mark.slow)])
def test_flatten_env(
    env_config: tuple[str, EnvConfig[DroneConfig]],
    context_length: int,
    request: pytest.FixtureRequest,
) -> None:
    """Test that waypoint environments flatten properly."""
    env = FlattenWaypointEnv(env=_make_env(*env_config), context_length=context_length)
    try:
        _check_env(env, request)

        obs, _ = env.reset(seed=SEED)
        assert obs.shape == env.observation_space.shape
        waypoint_env = env.unwrapped
        assert isinstance(
            waypoint_env,
            (
                QuadXWaypointsEnv,
                QuadXPoleWaypointsEnv,
                FixedwingWaypointsEnv,
                MultirotorWaypointsEnv,
            ),
        )
        num_present = min(context_length, len(waypoint_env.waypoints.targets))
        attitude_dim = obs.shape[0] - 3 * context_length
        deltas = obs[attitude_dim:].reshape(context_length, 3)
        # the waypoints that exist are observed, the rows past them zero-padded
        assert np.all(np.any(deltas[:num_present] != 0.0, axis=-1))
        assert np.all(deltas[num_present:] == 0.0)
    finally:
        env.close()


def test_flatten_env_zero_pads_missing_waypoints() -> None:
    """With fewer waypoints than the context, the rows past them are zeros."""
    config = QuadXWaypointsEnvConfig(waypoints=WaypointHandlerConfig(num_targets=1))
    env = FlattenWaypointEnv(env=config.instantiate(), context_length=3)
    try:
        obs, _ = env.reset(seed=SEED)
        deltas = obs[-3 * 3 :].reshape(3, 3)
        assert np.any(deltas[0] != 0.0)
        np.testing.assert_array_equal(deltas[1:], np.zeros((2, 3)))
    finally:
        env.close()


def test_flatten_env_rejects_a_non_waypoint_env() -> None:
    """The flatten wrapper only accepts the observation space of a waypoint env."""
    for env_id in ("PyFlyt/QuadX-Hover-v5", "PyFlyt/QuadX-Gates-v4"):
        env = _make_env(env_id)
        try:
            with pytest.raises(ValueError, match="Only a waypoints environment"):
                FlattenWaypointEnv(env=env)
        finally:
            env.close()


def test_waypoints_env_yaw_targets_widen_the_deltas() -> None:
    """With yaw targets every target delta carries a fourth value, the yaw error."""
    config = QuadXWaypointsEnvConfig(
        waypoints=WaypointHandlerConfig(num_targets=3, use_yaw_targets=True)
    )
    env = config.instantiate()
    try:
        obs, _ = env.reset(seed=SEED)
        assert obs["target_deltas"].shape == (3, 4)
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_gates_env_vision_and_determinism() -> None:
    """The QuadX-Gates vision env spawns gates, produces camera obs, and is deterministic.

    Regression guard: the gate URDF path and the onboard camera of the vision
    env were both broken before the 2.0 env migration.
    """
    env = _make_env("PyFlyt/QuadX-Gates-v4")
    try:
        obs, _ = env.reset(seed=0)
        assert set(obs) == {"rgba_cam", "attitude", "target_deltas"}
        assert obs["rgba_cam"].shape == (4, 128, 128)
        assert obs["rgba_cam"].dtype == np.uint8
        env.action_space.seed(0)
        for _ in range(10):
            obs, _, _, _, _ = env.step(env.action_space.sample())
    finally:
        env.close()

    def rollout(seed: int) -> np.ndarray:
        """Rolls out a fixed seeded trajectory of attitude observations.

        Args:
            seed (int): the seed for the env and action sampler.

        Returns:
            np.ndarray: concatenated attitude observations.
        """
        env = _make_env("PyFlyt/QuadX-Gates-v4")
        try:
            obs, _ = env.reset(seed=seed)
            env.action_space.seed(seed)
            acc = [obs["attitude"].copy()]
            for _ in range(8):
                obs, _, _, _, _ = env.step(env.action_space.sample())
                acc.append(obs["attitude"].copy())
        finally:
            env.close()
        return np.concatenate(acc)

    assert np.array_equal(rollout(5), rollout(5))


def test_gates_env_camera_resolution_sets_the_image_space() -> None:
    """The gates env observes through `camera`, whose resolution shapes the image."""
    base = QuadXGatesEnvConfig()
    config = base.replace({"camera": base.camera.replace({"resolution": (32, 48)})})
    env = config.instantiate()
    try:
        obs, _ = env.reset(seed=SEED)
        assert obs["rgba_cam"].shape == (4, 32, 48)
        assert isinstance(env.observation_space, spaces.Dict)
        assert env.observation_space["rgba_cam"].contains(obs["rgba_cam"])
    finally:
        env.close()


def test_gates_env_passing_the_last_gate_completes_the_episode() -> None:
    """Flying through the last gate ends the episode instead of crashing.

    Regression guard: recolouring the next gate after the last one raised an
    `IndexError`.
    """
    config = QuadXGatesEnvConfig(
        num_targets=1, camera=CameraConfig(resolution=(16, 16))
    )
    env = config.instantiate()
    try:
        env.reset(seed=SEED)
        drone_id = env.aviary.drones[0].Id
        target = env.targets[0].tolist()
        env.aviary.client.resetBasePositionAndOrientation(
            drone_id, target, [0.0, 0.0, 0.0, 1.0]
        )
        _, _, termination, _, info = env.step(np.zeros(4))
        assert termination
        assert info["env_complete"]
        assert env.gates == []
    finally:
        env.close()


# ===================================================================== #
# 3. configs
# ===================================================================== #


@pytest.mark.parametrize("env_id", _ENV_ID_PARAMS)
def test_default_config_construction(env_id: str) -> None:
    """With no config, or ``config=None``, an id builds its env from its default config."""
    default, env_type, _ = _ENVS[env_id]
    for env in (gym.make(env_id), gym.make(env_id, config=None)):
        try:
            assert type(env.unwrapped) is env_type
            assert _unwrapped(env).config == default
            assert _unwrapped(env).config.hash == default.hash
            assert _unwrapped(env).config is not default
            assert env.unwrapped.render_mode is None
        finally:
            env.close()


@pytest.mark.parametrize("env_id", list(_ENVS))
def test_registration_is_plain_data(env_id: str) -> None:
    """A registration holds no config, so its spec converts to JSON and back."""
    spec = gym.spec(env_id)
    assert "config" not in spec.kwargs
    assert EnvSpec.from_json(spec.to_json()) == spec


@pytest.mark.parametrize("env_id", _ENV_ID_PARAMS)
def test_config_instantiate(env_id: str) -> None:
    """`config.instantiate(render_mode)` returns the env the id is registered to."""
    default, env_type, _ = _ENVS[env_id]
    config = default.replace(
        # 5 s: longer than the latest rotor fault onset of the fault env
        {"angle_representation": "euler", "max_duration_seconds": 5.0}
    )
    env = config.instantiate(render_mode="rgb_array")
    try:
        assert type(env) is env_type
        assert env.config is config
        assert env.render_mode == "rgb_array"

        made = _make_env(env_id, config=config)
        try:
            assert made.observation_space == env.observation_space
            assert made.action_space == env.action_space
        finally:
            made.close()

        env.reset(seed=SEED)
        assert env.render().shape == (480, 480, 3)
    finally:
        env.close()


@pytest.mark.parametrize("env_id", list(_ENVS))
def test_config_round_trip(env_id: str) -> None:
    """An env config survives a dump and a reload, hash included."""
    default = _ENVS[env_id][0]
    config = default.replace({"agent_hz": 60, "angle_representation": "euler"})

    restored = type(default).model_validate(config.model_dump())

    assert type(restored) is type(default)
    assert restored == config
    assert restored.hash == config.hash
    assert restored.hash != default.hash


@pytest.mark.parametrize("env_id", list(_ENVS))
def test_config_rejects_an_unknown_field(env_id: str) -> None:
    """A field the config does not declare raises instead of being dropped."""
    with pytest.raises(pydantic.ValidationError, match="flight_mod\\b"):
        _ENVS[env_id][0].replace({"flight_mod": 0})


@pytest.mark.parametrize("env_id", list(_ENVS))
def test_config_rejects_a_bad_literal(env_id: str) -> None:
    """An angle representation outside the two supported ones is rejected."""
    with pytest.raises(pydantic.ValidationError, match="angle_representation"):
        _ENVS[env_id][0].replace({"angle_representation": "axis_angle"})


def test_config_rejects_a_lax_bool() -> None:
    """A flag is a strict bool: an int is not coerced."""
    with pytest.raises(pydantic.ValidationError, match="sparse_reward"):
        QuadXHoverEnvConfig(sparse_reward=1)  # pyright: ignore[reportArgumentType]


def test_config_rejects_an_agent_hz_that_does_not_divide_control_hz() -> None:
    """The agent rate must roundly divide the vehicle's control rate."""
    with pytest.raises(pydantic.ValidationError, match="`agent_hz` \\(50\\)"):
        QuadXHoverEnvConfig(agent_hz=50)
    with pytest.raises(pydantic.ValidationError, match="`agent_hz` \\(240\\)"):
        RocketLandingEnvConfig(agent_hz=240)


def test_config_step_ratio_follows_the_vehicle_control_hz() -> None:
    """The sim steps per agent step come from the vehicle, not from a constant."""
    slow_vehicle = QuadXHoverEnvConfig().vehicle.replace({"control_hz": 60})

    assert QuadXHoverEnvConfig(agent_hz=40).env_step_ratio == 3
    assert (
        QuadXHoverEnvConfig(vehicle_pool=(slow_vehicle,), agent_hz=30).env_step_ratio
        == 2
    )
    with pytest.raises(pydantic.ValidationError, match="`control_hz` \\(60\\)"):
        QuadXHoverEnvConfig(vehicle_pool=(slow_vehicle,), agent_hz=40)


def test_config_rejects_a_camera_fps() -> None:
    """The env derives the camera rate from `agent_hz`; setting it is an error."""
    with pytest.raises(pydantic.ValidationError, match="camera.fps"):
        QuadXHoverEnvConfig(camera=CameraConfig(fps=30))


def test_gates_config_rejects_inverted_gate_distances() -> None:
    """The smallest gate distance must not exceed the largest."""
    with pytest.raises(pydantic.ValidationError, match="min_gate_distance"):
        QuadXGatesEnvConfig(min_gate_distance=5.0, max_gate_distance=4.0)


def test_rocket_config_rejects_a_start_above_the_ceiling() -> None:
    """Lowering the ceiling below the spawn height is rejected, not silently fatal."""
    with pytest.raises(pydantic.ValidationError, match="start_pos"):
        RocketLandingEnvConfig(ceiling=20.0)
    assert RocketLandingEnvConfig(ceiling=20.0, start_pos=(0.0, 0.0, 18.0))


@pytest.mark.parametrize(
    "config_type", [QuadXPoleWaypointsEnvConfig, FixedwingWaypointsEnvConfig]
)
def test_waypoint_configs_reject_unsupported_yaw_targets(
    config_type: type[QuadXPoleWaypointsEnvConfig | FixedwingWaypointsEnvConfig],
) -> None:
    """Only the QuadX waypoints task observes yaw targets."""
    with pytest.raises(pydantic.ValidationError, match="use_yaw_targets"):
        config_type(waypoints=WaypointHandlerConfig(use_yaw_targets=True))


@pytest.mark.parametrize(
    "config",
    [{"sparse_reward": True}, QuadXWaypointsEnvConfig()],
    ids=["dict", "other"],
)
def test_env_rejects_a_config_of_the_wrong_type(config: object) -> None:
    """A dict or another env's config raises a TypeError naming the config class."""
    with pytest.raises(TypeError, match=r"`config` must be a QuadXHoverEnvConfig"):
        QuadXHoverEnv(config=config)  # pyright: ignore[reportArgumentType]


def test_env_config_rejects_a_pose_on_the_vehicle() -> None:
    """A spawn pose on a pool vehicle raises, pointing to the env's own pose."""
    moved = QUADX_CF2X.with_pose((1.0, 2.0, 3.0))
    with pytest.raises(
        pydantic.ValidationError,
        match=r"`start_pos` of `vehicle_pool\[0\]`.*`start_pos`",
    ):
        QuadXHoverEnvConfig(vehicle_pool=(moved,))
    with pytest.raises(
        pydantic.ValidationError, match=r"`start_orn_euler` of `vehicle_pool\[0\]`"
    ):
        QuadXHoverEnvConfig(
            vehicle_pool=(QUADX_CF2X.with_pose((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),)
        )


@pytest.mark.parametrize(
    "config_type", [QuadXHoverEnvConfig, FixedwingWaypointsEnvConfig]
)
def test_env_config_rejects_an_unsupported_flight_mode(
    config_type: type[QuadXHoverEnvConfig | FixedwingWaypointsEnvConfig],
) -> None:
    """A flight mode the vehicle lacks fails at construction, naming `flight_mode`."""
    with pytest.raises(pydantic.ValidationError, match="`flight_mode` \\(42\\)"):
        config_type(flight_mode=42)


def test_render_fps_follows_agent_hz() -> None:
    """`metadata["render_fps"]` is the env's `agent_hz`; the class value is untouched."""
    env = QuadXHoverEnv(QuadXHoverEnvConfig(agent_hz=40))
    try:
        assert env.metadata["render_fps"] == 40
        assert QuadXHoverEnv.metadata["render_fps"] == 30
    finally:
        env.close()


@pytest.mark.parametrize("context_length", [0, -1, "many"])
def test_flatten_env_validates_context_length(context_length: object) -> None:
    """`FlattenWaypointEnv` rejects a `context_length` that is not a positive int."""
    env = QuadXWaypointsEnv()
    try:
        with pytest.raises(pydantic.ValidationError):
            FlattenWaypointEnv(env=env, context_length=context_length)  # pyright: ignore[reportArgumentType]
    finally:
        env.close()


def test_packages_export_the_configs_a_user_edits() -> None:
    """Every config and spec a user needs is exported, and listed in `__all__`."""
    import PyFlyt.core.components as components
    import PyFlyt.core.vehicles as vehicles
    import PyFlyt.core.wind as wind
    import PyFlyt.env_base as env_base
    import PyFlyt.gymnasium_envs as gymnasium_envs
    import PyFlyt.pettingzoo_envs as pettingzoo_envs

    expected = {
        components: [
            "BuoyancyConfig",
            "BuoyancySpec",
            "BatterySpec",
            "RotorSpec",
            "RotorFaultSpec",
        ],
        vehicles: [
            "PIDConfig",
            "QuadXCascadeConfig",
            "CameraConfig",
            "SignMixerConfig",
            "ModeControllerConfig",
        ],
        wind: [
            "ConstantWindConfig",
            "GustWindConfig",
            "PowerLawWindConfig",
            "ThermalWindConfig",
        ],
        env_base: [
            "WaypointHandlerConfig",
            "BaseEnvConfig",
            "EnvConfig",
            "RotorFaultSampler",
            "MovingPlatformHandlerConfig",
            "TetherHandlerConfig",
        ],
        gymnasium_envs: ["QuadXHoverEnvConfig", "MultirotorRotorFaultEnvConfig"],
        pettingzoo_envs: ["MAQuadXHoverEnvConfig", "MAFixedwingDogfightEnvConfig"],
    }
    for package, names in expected.items():
        for name in names:
            assert name in package.__all__, (package.__name__, name)
            assert hasattr(package, name), (package.__name__, name)


# ===================================================================== #
# 4. typed payloads: info and reset options
# ===================================================================== #


@pytest.mark.parametrize("env_id", _ENV_ID_PARAMS)
def test_info_dump_keys(env_id: str) -> None:
    """`reset` and `step` return the env's info model dumped to a plain dict."""
    _, _, info_keys = _ENVS[env_id]
    env = _make_env(env_id)
    try:
        _, reset_info = env.reset(seed=SEED)
        env.action_space.seed(SEED)
        _, _, _, _, step_info = env.step(env.action_space.sample())

        assert type(reset_info) is dict and type(step_info) is dict
        assert set(reset_info) == set(step_info) == info_keys
        # no flag is up at reset; a task may measure a distance at reset
        assert not any(v for v in reset_info.values() if type(v) is bool)
        # each call dumps a new dict: a caller's copy is never mutated later
        assert step_info is not reset_info
        assert set(_unwrapped(env).info.to_info()) == info_keys
    finally:
        env.close()


@pytest.mark.parametrize("env_id", _ENV_ID_PARAMS)
def test_reset_info_is_measured_not_default(env_id: str) -> None:
    """The info of `reset` holds the measures of the settled state, not the defaults.

    `compute_term_trunc_reward` runs in `step` only; run once more on the reset
    state, it reports the same info as `reset` did.
    """
    env = _make_env(env_id)
    try:
        _, reset_info = env.reset(seed=SEED)
        task = _unwrapped(env)
        task.compute_term_trunc_reward()
        assert task.info.to_info() == reset_info
    finally:
        env.close()


def test_info_reports_a_collision() -> None:
    """Cutting the motors drops the QuadX: `collision` flips and the episode ends."""
    env = QuadXHoverEnvConfig(flight_mode=-1, sparse_reward=True).instantiate()
    try:
        env.reset(seed=SEED)
        reward, terminated, info = 0.0, False, env.info.to_info()
        for _ in range(200):
            _, reward, terminated, _, info = env.step(np.zeros((4,)))
            if terminated:
                break
        assert terminated
        assert info == {
            "out_of_bounds": False,
            "env_complete": False,
            "collision": True,
        }
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_info_rejects_an_unknown_field() -> None:
    """The info model has a fixed set of fields: a new key cannot be written."""
    env = QuadXHoverEnvConfig().instantiate()
    with pytest.raises(pydantic.ValidationError, match="crashed"):
        env.info.crashed = True  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(pydantic.ValidationError, match="collision"):
        env.info.collision = 1  # pyright: ignore[reportAttributeAccessIssue]
    env.close()


@pytest.mark.parametrize("env_id", _ENV_ID_PARAMS)
def test_reset_rejects_an_unknown_option(env_id: str) -> None:
    """A reset option the env does not declare raises instead of being ignored."""
    env = _make_env(env_id)
    try:
        with pytest.raises(pydantic.ValidationError, match="randoimize_drop"):
            env.reset(seed=SEED, options={"randoimize_drop": True})
        # an empty dict is always valid
        env.reset(seed=SEED, options={})
    finally:
        env.close()


def test_parse_reset_options() -> None:
    """Options parse into the typed model; `None` stays `None`."""
    assert parse_reset_options(RocketResetOptions, None) is None
    assert parse_reset_options(RocketResetOptions, {}) == RocketResetOptions(
        randomize_drop=False, accelerate_drop=False
    )
    assert parse_reset_options(
        RocketResetOptions, {"accelerate_drop": True}
    ) == RocketResetOptions(randomize_drop=False, accelerate_drop=True)
    with pytest.raises(pydantic.ValidationError, match="randomize_drop"):
        parse_reset_options(RocketResetOptions, {"randomize_drop": "yes"})


def test_rocket_reset_options() -> None:
    """The rocket's reset options select where and how fast it drops."""
    env = RocketLandingEnvConfig().instantiate()
    try:
        # an empty dict: the configured pose, at rest
        env.reset(seed=SEED, options={})
        state = env.aviary.state(0)
        np.testing.assert_allclose(state[3, :2], 0.0, atol=1e-6)
        assert 449.0 < state[3, 2] <= 450.0
        assert abs(state[2, 2]) < 1.0

        # accelerated: the configured pose, falling fast
        env.reset(seed=SEED, options={"accelerate_drop": True})
        state = env.aviary.state(0)
        np.testing.assert_allclose(state[3, :2], 0.0, atol=1e-3)
        assert state[2, 2] < -90.0

        # randomized: a random pose near the ceiling, deterministic under a seed
        env.reset(seed=SEED, options={"randomize_drop": True})
        randomized = env.aviary.state(0).copy()
        assert np.all(np.abs(randomized[3, :2]) <= 20.0)
        assert np.any(np.abs(randomized[3, :2]) > 1e-3)
        assert 390.0 < randomized[3, 2] < 450.0
        env.reset(seed=SEED, options={"randomize_drop": True})
        np.testing.assert_array_equal(env.aviary.state(0), randomized)

        # the randomized pose does not leak into the next, plain reset
        env.reset(seed=SEED, options={})
        np.testing.assert_allclose(env.aviary.state(0)[3, :2], 0.0, atol=1e-6)

        # no options at all: the landing task randomizes and accelerates
        assert env.default_reset_options == RocketResetOptions(
            randomize_drop=True, accelerate_drop=True
        )
        env.reset(seed=SEED)
        state = env.aviary.state(0)
        np.testing.assert_allclose(state[3, :2], randomized[3, :2], atol=1.0)
        assert state[2, 2] < -90.0
    finally:
        env.close()


# ===================================================================== #
# 5. behaviours the owner ruled on (2026-12-10)
# ===================================================================== #


def test_rocket_throttle_state_tracks_the_booster_throttle() -> None:
    """The throttle the rocket env tracks is the throttle of its booster."""
    env = RocketLandingEnvConfig().instantiate()
    try:
        env.reset(seed=SEED, options={})
        # finlets neutral, ignition on, full throttle, gimbal neutral
        action = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        for _ in range(5):
            env.step(action)
        rocket = env.aviary.drones[0]
        assert isinstance(rocket, Rocket)
        boosters = rocket.boosters
        # the two quantities are far apart here: the tank drains, the throttle is up
        assert abs(boosters.throttle[0] - boosters.ratio_fuel_remaining[0]) > 0.1
        assert env.throttle_state == pytest.approx(boosters.throttle[0])
    finally:
        env.close()


def test_gates_observation_is_inside_its_space() -> None:
    """The observation of the gates env is a member of its observation space."""
    env = QuadXGatesEnvConfig(camera=CameraConfig(resolution=(16, 16))).instantiate()
    try:
        obs, _ = env.reset(seed=SEED)
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_quadx_action_bounds_follow_the_flight_mode() -> None:
    """Each mode takes its bounds from the dome, the velocity limit and pi."""
    config = QuadXHoverEnvConfig(flight_dome_size=3.0, max_setpoint_velocity=2.0)
    rate_mode = config.replace({"flight_mode": 0}).instantiate()
    velocity_mode = config.replace({"flight_mode": 6}).instantiate()
    position_mode = config.replace({"flight_mode": 7}).instantiate()
    try:
        # mode 0 is (roll rate, pitch rate, yaw rate, thrust)
        assert isinstance(rate_mode.action_space, spaces.Box)
        np.testing.assert_array_equal(
            rate_mode.action_space.high, [math.pi, math.pi, math.pi, 0.8]
        )
        # mode 6 is (vx, vy, yaw rate, vz)
        assert isinstance(velocity_mode.action_space, spaces.Box)
        np.testing.assert_array_equal(
            velocity_mode.action_space.low, [-2.0, -2.0, -math.pi, -2.0]
        )
        # mode 7 is (x, y, yaw, z): x and y in the dome, z between floor and dome
        assert isinstance(position_mode.action_space, spaces.Box)
        np.testing.assert_array_equal(
            position_mode.action_space.low, [-3.0, -3.0, -math.pi, 0.0]
        )
        np.testing.assert_array_equal(
            position_mode.action_space.high, [3.0, 3.0, math.pi, 3.0]
        )
    finally:
        rate_mode.close()
        velocity_mode.close()
        position_mode.close()


_QUADX_ENV_IDS = [env_id for env_id in _ENVS if env_id.startswith("PyFlyt/QuadX")]


@pytest.mark.parametrize("env_id", _QUADX_ENV_IDS)
@pytest.mark.parametrize("flight_mode", list(QUADX_SETPOINT_KINDS))
def test_quadx_action_space_is_finite(env_id: str, flight_mode: int) -> None:
    """Every built-in mode of every QuadX env has a finite action space.

    A config with an infinite dome (the gates env) gets a finite one, which a
    position mode needs.
    """
    config = _ENVS[env_id][0]
    assert isinstance(config, QuadXEnvConfig)
    dome = config.flight_dome_size if math.isfinite(config.flight_dome_size) else 10.0
    env = config.replace({"flight_mode": flight_mode, "flight_dome_size": dome})
    env = env.instantiate()
    try:
        assert isinstance(env.action_space, spaces.Box)
        assert np.isfinite(env.action_space.low).all()
        assert np.isfinite(env.action_space.high).all()
    finally:
        env.close()


@pytest.mark.parametrize("flight_mode", [2, 3, 4, 7])
def test_quadx_position_mode_needs_a_finite_dome(flight_mode: int) -> None:
    """A mode that commands a position or a height is refused with no dome."""
    with pytest.raises(ValueError, match="Set `flight_dome_size`"):
        QuadXGatesEnvConfig(flight_mode=flight_mode)


@pytest.mark.parametrize("flight_mode", [-1, 0, 1, 5, 6])
def test_quadx_mode_without_a_position_needs_no_dome(flight_mode: int) -> None:
    """A mode that commands no position builds with an infinite dome."""
    config = QuadXGatesEnvConfig(flight_mode=flight_mode)
    assert math.isinf(config.flight_dome_size)
    assert all(math.isfinite(v) for v in config.action_bounds.high)


@pytest.mark.parametrize(
    "value, match",
    [
        (0.0, "greater than 0"),
        (-1.0, "greater than 0"),
        (math.inf, "`max_setpoint_velocity` .* must be finite"),
    ],
)
def test_quadx_config_validates_max_setpoint_velocity(value: float, match: str) -> None:
    """The velocity limit is a finite positive speed."""
    with pytest.raises(ValueError, match=match):
        QuadXHoverEnvConfig(max_setpoint_velocity=value)


class _SpinConfig(ModeControllerConfig):
    """Config of a custom mode that declares no action bounds."""

    def instantiate(self, control_period: float) -> _Spin:
        """Instantiates the live controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            _Spin: the live controller.
        """
        return _Spin(self, control_period)


class _BoundedSpinConfig(_SpinConfig):
    """Config of a custom mode that declares its action bounds."""

    def setpoint_bounds(self) -> SetpointBounds:
        """The bounds of the yaw-rate setpoint of this mode.

        Returns:
            SetpointBounds: one value in [-1, 1].
        """
        return SetpointBounds(low=[-1.0], high=[1.0])


class _Spin(ModeController):
    """A custom mode that turns one yaw-rate setpoint into a mode-0 setpoint."""

    def reset(self) -> None:
        """Holds no state."""

    def step(self, state: FloatArray, setpoint: FloatArray) -> FloatArray:
        """Spins at the yaw rate of the setpoint with no thrust.

        Args:
            state (FloatArray): the vehicle state, unused.
            setpoint (FloatArray): (1,) the yaw rate.

        Returns:
            FloatArray: the mode-0 setpoint.
        """
        return np.array([0.0, 0.0, setpoint[0], 0.0])


def test_quadx_custom_mode_takes_the_bounds_its_controller_declares() -> None:
    """A custom mode gets the bounds of `setpoint_bounds()`, or is refused."""
    unbounded = QUADX_CF2X.replace(
        {"mode_controllers": [_SpinConfig(mode=8, base_mode=0)]}
    )
    with pytest.raises(ValueError, match=r"Override `setpoint_bounds\(\)`"):
        QuadXHoverEnvConfig(vehicle_pool=(unbounded,), flight_mode=8)

    bounded = QUADX_CF2X.replace(
        {"mode_controllers": [_BoundedSpinConfig(mode=8, base_mode=0)]}
    )
    env = QuadXHoverEnvConfig(vehicle_pool=(bounded,), flight_mode=8).instantiate()
    try:
        assert env.action_space == spaces.Box(-1.0, 1.0, (1,), np.float64)
    finally:
        env.close()


def test_setpoint_bounds_must_be_finite_and_ordered() -> None:
    """Bounds are paired, finite, and each low is at most its high."""
    with pytest.raises(ValueError, match="one value per setpoint value"):
        SetpointBounds(low=[0.0], high=[1.0, 1.0])
    with pytest.raises(ValueError, match="must be finite"):
        SetpointBounds(low=[-math.inf], high=[1.0])
    with pytest.raises(ValueError, match="must not exceed"):
        SetpointBounds(low=[2.0], high=[1.0])


def test_ball_in_cup_mounts_no_camera_without_rendering() -> None:
    """An env that neither renders nor observes images carries no camera."""
    env = QuadXBallInCupEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        assert isinstance(env.observation_space, spaces.Box)
        assert env.aviary.drones[0].camera is None
    finally:
        env.close()


def test_ball_in_cup_goal_error_is_a_distance() -> None:
    """The error checked against `goal_reach_distance` is a distance, in metres.

    The vehicle spawns 3 m above the goal position (0, 0, 1), at rest.
    """
    env = QuadXBallInCupEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        position = env.aviary.state(0)[-1]
        distance = float(np.linalg.norm(position - np.array([0.0, 0.0, 1.0])))
        assert distance == pytest.approx(3.0, abs=0.1)
        assert env.drone_state_error[-1] == pytest.approx(distance)
    finally:
        env.close()


def test_waypoints_crash_penalty_survives_a_reached_waypoint() -> None:
    """A crash keeps its penalty even when a waypoint is reached in the same step.

    The waypoint counts in the info, but not in the reward.
    """
    env = QuadXWaypointsEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        # put the vehicle on the floor, on top of its next waypoint
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]
        )
        env.waypoints.targets[0] = np.zeros(3)
        _, reward, termination, _, info = env.step(np.zeros(4))
        assert termination and info["collision"]
        assert info["num_targets_reached"] == 1
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


@pytest.mark.parametrize("env_id", list(_ENVS))
def test_failure_step_reward_is_the_failure_penalty(env_id: str) -> None:
    """A step that ends in a crash returns exactly the failure penalty.

    The vehicle is put into the floor, so the first simulation step of the
    agent step ends the episode as a failure.
    """
    env = _ENVS[env_id][0].instantiate()
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
        )
        _, reward, termination, _, _ = env.step(np.zeros(env.action_space.shape))
        assert termination
        assert env.failure_penalty == FAILURE_PENALTY
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


@pytest.mark.parametrize("env_id", _ENV_ID_PARAMS)
def test_episode_truncates_on_the_max_steps_th_step(env_id: str) -> None:
    """An episode that does not end earlier truncates on step `max_steps` exactly.

    The episode lasts `max_duration_seconds` times `agent_hz` agent steps: the
    `max_steps`-th call to ``step`` is the first that returns ``truncated``.
    """
    config = _ENVS[env_id][0]
    updates: dict[str, object] = {"max_duration_seconds": 3.5 / config.agent_hz}
    if isinstance(config, MultirotorRotorFaultEnvConfig):
        # the fault onset must fall inside the episode
        updates["faults"] = config.faults.replace({"onset_range": (0.0, 0.05)})
    env = config.replace(updates).instantiate()
    try:
        assert env.max_steps == 3
        env.reset(seed=SEED)
        assert isinstance(env.action_space, spaces.Box)
        action = np.zeros(env.action_space.shape)
        truncations = [env.step(action)[3] for _ in range(env.max_steps)]
        assert truncations == [False] * (env.max_steps - 1) + [True]
        assert not env.termination
    finally:
        env.close()


def test_rgb_array_render_is_rgb() -> None:
    """An `rgb_array` frame is a (height, width, 3) uint8 RGB image."""
    env = QuadXHoverEnvConfig(render_resolution=(32, 48)).instantiate(
        render_mode="rgb_array"
    )
    try:
        env.reset(seed=SEED)
        frame = env.render()
        assert frame.dtype == np.uint8
        assert frame.shape == (32, 48, 3)
    finally:
        env.close()


# ===================================================================== #
# 6. shared hooks and sizes of the env bases
# ===================================================================== #


def _gust_randomizer() -> Randomizer[AnyWindFieldConfig]:
    """Builds a wind randomizer over a gust.

    Returns:
        Randomizer[AnyWindFieldConfig]: a gust whose x intensity is scaled.
    """
    return Randomizer[AnyWindFieldConfig](
        base=GustWindConfig(intensity=(1.0, 1.0, 0.0)),
        rules={"intensity.0": ScaledConfig(low=0.5, high=1.5)},
    )


def _episode_wind(config: QuadXHoverEnvConfig, seed: int) -> object:
    """Resets a hover env once and returns the wind its simulation got.

    Args:
        config (QuadXHoverEnvConfig): the env config.
        seed (int): the reset seed.

    Returns:
        object: the `wind` of the episode's `AviaryConfig`.
    """
    env = config.instantiate()
    try:
        env.reset(seed=seed)
        return env.aviary.config.wind
    finally:
        env.close()


def test_env_config_defaults_to_still_air() -> None:
    """With no wind configured, the simulation has no wind field."""
    env = QuadXHoverEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        assert env.aviary.config.wind is None
        assert env.aviary.wind_field is None
    finally:
        env.close()


def test_env_config_wind_reaches_the_aviary() -> None:
    """A fixed `wind` is the wind of every episode."""
    wind = ConstantWindConfig(velocity=(1.0, 0.0, 0.0))
    env = QuadXHoverEnvConfig(wind=wind).instantiate()
    try:
        for seed in (0, 1):
            env.reset(seed=seed)
            assert env.aviary.config.wind == wind
            assert env.aviary.wind_field is not None
    finally:
        env.close()


def test_env_config_wind_randomizer_draws_per_episode() -> None:
    """A wind randomizer draws a new wind per seed, the same wind per seed."""
    config = QuadXHoverEnvConfig(wind_randomizer=_gust_randomizer())
    first = _episode_wind(config, 0)
    assert isinstance(first, GustWindConfig)
    assert first != _episode_wind(config, 1)
    assert first == _episode_wind(config, 0)


def test_env_config_rejects_wind_beside_wind_randomizer() -> None:
    """Only one wind source may be set."""
    with pytest.raises(pydantic.ValidationError, match="wind_randomizer"):
        QuadXHoverEnvConfig(
            wind=ConstantWindConfig(velocity=(1.0, 0.0, 0.0)),
            wind_randomizer=_gust_randomizer(),
        )


def test_task_wind_hook_sets_the_aviary_wind() -> None:
    """A task that overrides `sample_wind_config` sets the episode's wind."""
    wind = ConstantWindConfig(velocity=(0.0, 2.0, 0.0))

    class _WindyHover(QuadXHoverEnv):
        """A hover task in a fixed crosswind."""

        def sample_wind_config(self) -> ConstantWindConfig:
            """The crosswind.

            Returns:
                ConstantWindConfig: the wind.
            """
            return wind

    env = _WindyHover()
    try:
        env.reset(seed=SEED)
        assert env.aviary.config.wind == wind
        assert env.aviary.wind_field is not None
    finally:
        env.close()


def test_task_obstacle_hook_spawns_obstacles() -> None:
    """A task that overrides `scene_obstacles` spawns them after the vehicle."""
    obstacle = ObstacleSpec(
        shape="box", position=(3.0, 0.0, 1.0), half_extents=(0.2, 0.2, 1.0)
    )

    class _PillarHover(QuadXHoverEnv):
        """A hover task beside one pillar."""

        def scene_obstacles(self) -> tuple[ObstacleSpec, ...]:
            """The pillar.

            Returns:
                tuple[ObstacleSpec, ...]: one box.
            """
            return (obstacle,)

    env = _PillarHover()
    try:
        env.reset(seed=SEED)
        assert env.aviary.config.obstacles == (obstacle,)
        assert env.aviary.drones[0].Id == 1
        assert len(env.aviary.obstacle_ids) == 1
    finally:
        env.close()


@pytest.mark.parametrize(
    ("frame", "num_rotors"), [(QUADX_CF2X, 4), (HEX_X, 6), (OCT_X, 8)]
)
def test_quadx_auxiliary_dim_follows_the_rotor_count(
    frame: MultirotorConfig, num_rotors: int
) -> None:
    """The auxiliary size and the rotor count come from the vehicle."""
    config = QuadXHoverEnvConfig(vehicle_pool=(frame,))
    assert config.num_rotors == num_rotors
    assert config.auxiliary_dim == num_rotors


def test_quadx_mode_minus_one_bounds_have_one_pwm_per_rotor() -> None:
    """Flight mode -1 has one pwm bound per rotor."""
    bounds = quadx_action_bounds(-1, 5.0, 3.0, (), 6)
    assert tuple(bounds.low) == (0.0,) * 6
    assert tuple(bounds.high) == (0.8,) * 6


@pytest.mark.parametrize(
    ("frame", "flight_mode"),
    [
        pytest.param(frame, mode, marks=() if frame is HEX_X else pytest.mark.slow)
        for frame, mode in itertools.product([HEX_X, OCT_X, Y6], [0, -1])
    ],
)
def test_quadx_env_takes_any_multirotor(
    frame: MultirotorConfig, flight_mode: int
) -> None:
    """A non-quad frame has its own action and observation sizes, and flies."""
    num_rotors = len(frame.rotors.rotors)
    env = QuadXHoverEnvConfig(
        vehicle_pool=(frame,), flight_mode=flight_mode
    ).instantiate()
    try:
        obs, _ = env.reset(seed=SEED)
        expected = num_rotors if flight_mode == -1 else 4
        assert env.action_space.shape == (expected,)
        assert env.observation_space.contains(obs)
        obs, *_ = env.step(np.zeros(expected))
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_fixedwing_env_with_glider_has_three_actions() -> None:
    """An unpowered vehicle flies roll, pitch and yaw, with five actuators."""
    env = FixedwingWaypointsEnvConfig(vehicle_pool=(GLIDER,)).instantiate()
    try:
        obs, _ = env.reset(seed=SEED)
        assert env.action_space.shape == (3,)
        assert env.auxiliary_space.shape == (5,)
        assert env.observation_space.contains(obs)
        obs, *_ = env.step(np.zeros(3))
        assert env.observation_space.contains(obs)
        np.testing.assert_array_equal(env.aviary.drones[0].setpoint[-1], 0.0)
    finally:
        env.close()


def test_fixedwing_env_default_keeps_four_actions() -> None:
    """The powered default keeps its four actions and six auxiliary values."""
    env = FixedwingWaypointsEnvConfig().instantiate()
    try:
        assert env.action_space.shape == (4,)
        assert env.auxiliary_space.shape == (6,)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("vehicle", "num_actuators", "num_rotors"),
    [(FIXEDWING_DEFAULT, 6, 1), (GLIDER, 5, 0)],
    ids=["powered", "glider"],
)
def test_fixedwing_env_mode_minus_one_has_one_action_per_actuator(
    vehicle: FixedwingConfig, num_actuators: int, num_rotors: int
) -> None:
    """Flight mode -1 takes one command per actuator; each rotor command maps to [0, 1].

    Regression guard: the env used to give mode -1 the 4-value action of mode
    0, which the vehicle rejected on the first control step.
    """
    env = FixedwingWaypointsEnvConfig(
        vehicle_pool=(vehicle,), flight_mode=-1
    ).instantiate()
    try:
        obs, _ = env.reset(seed=SEED)
        assert env.action_space.shape == (num_actuators,)
        obs, *_ = env.step(-np.ones(num_actuators))
        assert env.observation_space.contains(obs)
        setpoint = env.aviary.drones[0].setpoint
        assert setpoint.shape == (num_actuators,)
        surfaces = num_actuators - num_rotors
        np.testing.assert_array_equal(setpoint[:surfaces], -1.0)
        np.testing.assert_array_equal(setpoint[surfaces:], 0.0)
    finally:
        env.close()


# ===================================================================== #
# 7. the config hooks are pure (owner ruling R21, 2026-12-11)
# ===================================================================== #

# fast tier: the two former sites and the env that overrides `draw_pool_index`
_PURE_HOOK_PARAMS = slow_except(
    list(_ENVS),
    [
        list(_ENVS).index(env_id)
        for env_id in (
            "PyFlyt/QuadX-Obstacle-Avoidance-v0",
            "PyFlyt/Multirotor-Rotor-Fault-v0",
            "PyFlyt/Multirotor-Waypoints-v0",
        )
    ],
)


@pytest.mark.parametrize("env_id", _PURE_HOOK_PARAMS)
def test_config_hooks_write_no_task_state(env_id: str) -> None:
    """A hook that returns config writes no env attribute and no info field.

    Task state is set in `reset_task`; the hooks only return their value.
    """
    env = _make_env(env_id)
    try:
        env.reset(seed=SEED)
        unwrapped = _unwrapped(env)
        attributes = dict(vars(unwrapped))
        info = unwrapped.info.model_dump()

        unwrapped.draw_pool_index()
        unwrapped.sample_drone_config()
        unwrapped.sample_wind_config()
        unwrapped.scene_obstacles()

        assert vars(unwrapped).keys() == attributes.keys()
        for name, value in attributes.items():
            assert vars(unwrapped)[name] is value, name
        assert unwrapped.info.model_dump() == info
    finally:
        env.close()
