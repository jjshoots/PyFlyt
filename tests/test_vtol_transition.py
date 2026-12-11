"""Tests the quadplane transition environment, `QuadplaneTransitionEnv`.

The vehicle takes off from a landing pad, passes its waypoints while
wing-borne, and lands back on the pad, flown in flight mode -1.

Covers:

- construction from ``None`` and from the config, the finite 10-value action
  space and the observation space;
- Gymnasium's ``check_env``, seeded determinism and observations inside the
  space, in both angle representations;
- the config JSON round trip and every config validator, including the family
  base's `_check_cruise_rotors_aligned`;
- the end-of-episode rules: a hard contact and leaving the dome end the step at
  exactly the failure penalty, resting on the pad is neither failure nor
  success, and a soft touchdown after the last waypoint completes the episode;
- that a waypoint counts only when wing-borne, and the wing-borne info flags;
- the fixed info keys, the rejected reset option and config type, the
  ``rgb_array`` frames and the ``FlattenWaypointEnv`` wrapper.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pytest
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env, data_equivalence
from pydantic import ValidationError

from PyFlyt.base.types import FloatArray
from PyFlyt.core.vehicles.presets import QUADPLANE_DEFAULT
from PyFlyt.core.vehicles.quadplane import QuadplaneConfig
from PyFlyt.env_base.env_config import (
    FAILURE_PENALTY,
    AngleRepresentation,
    RenderMode,
)
from PyFlyt.env_base.env_payloads import InfoValue
from PyFlyt.env_base.utils.waypoint_handler import WaypointHandlerConfig
from PyFlyt.gymnasium_envs.fixedwing_envs.fixedwing_waypoints_env import (
    FixedwingWaypointsEnvConfig,
)
from PyFlyt.gymnasium_envs.quadplane_envs.quadplane_transition_env import (
    QuadplaneTransitionEnv,
    QuadplaneTransitionEnvConfig,
)
from PyFlyt.gymnasium_envs.utils.flatten_waypoint_env import FlattenWaypointEnv

SEED = 42

INFO_KEYS = {
    "out_of_bounds",
    "env_complete",
    "collision",
    "num_targets_reached",
    "wing_borne",
    "transitioned",
}

CHECK_ENV_IGNORE_WARNINGS = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "For Box action spaces, we recommend using a symmetric and normalized space (range=[-1, 1] or [0, 1]). See https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html for more information.",
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is -infinity. This is probably too high.",
        "A Box observation space minimum value is infinity. This is probably too low.",
        "A Box observation space maximum value is infinity. This is probably too high.",
    ]
]


def _make_env(
    config: None | QuadplaneTransitionEnvConfig = None,
    render_mode: None | RenderMode = None,
) -> QuadplaneTransitionEnv:
    """Builds the env through its class, not through ``gymnasium.make``.

    Args:
        config (None | QuadplaneTransitionEnvConfig): the config; ``None`` is
            the default.
        render_mode (None | RenderMode): how to render; tests use only
            ``None`` and ``"rgb_array"``.

    Returns:
        QuadplaneTransitionEnv: the env, not yet reset.
    """
    return QuadplaneTransitionEnv(config, render_mode=render_mode)


def _clear_waypoints(env: QuadplaneTransitionEnv) -> None:
    """Drops every waypoint left, so the next goal is the landing pad.

    Args:
        env (QuadplaneTransitionEnv): a reset env.
    """
    while not env.waypoints.all_targets_reached:
        env.waypoints.advance_targets()


def _action(lift: float, cruise: float) -> FloatArray:
    """An action with every lift rotor at `lift`, the cruise rotor at `cruise`.

    Args:
        lift (float): the pwm of each of the 4 lift rotors.
        cruise (float): the pwm of the cruise rotor.

    Returns:
        FloatArray: the (10,) action, surfaces at 0.
    """
    return np.concatenate([np.full(4, lift), [cruise], np.zeros(5)])


def _run_to_end(
    env: QuadplaneTransitionEnv, action: FloatArray, max_steps: int
) -> tuple[float, bool, dict[str, InfoValue]]:
    """Steps a reset env with one fixed action until the episode ends.

    Args:
        env (QuadplaneTransitionEnv): a reset env.
        action (FloatArray): the action of every step.
        max_steps (int): the most agent steps to take.

    Returns:
        tuple[float, bool, dict[str, InfoValue]]: the reward, the termination
            and the info of the last step.
    """
    reward, term, info = 0.0, False, {}
    for _ in range(max_steps):
        _, reward, term, trunc, info = env.step(action)
        if term or trunc:
            break
    return reward, term, info


# ===================================================================== #
# 1. construction and spaces
# ===================================================================== #


def test_default_env_builds_from_none_and_from_instantiate() -> None:
    """Both entry points build the env; the action space is the 10 finite actuator bounds."""
    for env in (QuadplaneTransitionEnv(), QuadplaneTransitionEnvConfig().instantiate()):
        try:
            action_space = env.action_space
            assert isinstance(action_space, spaces.Box)
            assert action_space.shape == (10,)
            np.testing.assert_array_equal(action_space.low, [0.0] * 5 + [-1.0] * 5)
            np.testing.assert_array_equal(action_space.high, [1.0] * 10)
            assert np.all(np.isfinite(action_space.low))
            assert np.all(np.isfinite(action_space.high))
            observation_space = env.observation_space
            assert isinstance(observation_space, spaces.Dict)
            assert observation_space["attitude"].shape == (33,)
        finally:
            env.close()


def test_check_env() -> None:
    """Gymnasium's env checker passes, with only the known space warnings."""
    env = _make_env()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env, skip_render_check=True)
        for warning in caught:
            assert isinstance(warning.message, Warning)
            assert warning.message.args[0] in CHECK_ENV_IGNORE_WARNINGS, (
                f"Unexpected warning: {warning.message}"
            )
    finally:
        env.close()


def test_seeded_episodes_are_identical() -> None:
    """Two envs reset with the same seed and given the same actions agree exactly."""
    env_1, env_2 = _make_env(), _make_env()
    try:
        obs_1, info_1 = env_1.reset(seed=SEED)
        obs_2, info_2 = env_2.reset(seed=SEED)
        assert data_equivalence(obs_1, obs_2)
        assert info_1 == info_2
        env_1.action_space.seed(SEED)
        for _ in range(100):
            action = env_1.action_space.sample()
            result_1 = env_1.step(action)
            result_2 = env_2.step(action)
            assert data_equivalence(result_1, result_2)
            if result_1[2] or result_1[3]:
                break
    finally:
        env_1.close()
        env_2.close()


_ANGLE_REPRESENTATIONS: list[AngleRepresentation] = ["quaternion", "euler"]


@pytest.mark.parametrize("angle_representation", _ANGLE_REPRESENTATIONS)
def test_observation_is_in_the_space(angle_representation: AngleRepresentation) -> None:
    """Each observation after a reset and after random steps is in the space."""
    config = QuadplaneTransitionEnvConfig(angle_representation=angle_representation)
    env = _make_env(config)
    try:
        obs, _ = env.reset(seed=SEED)
        assert env.observation_space.contains(obs)
        env.action_space.seed(SEED)
        for _ in range(30):
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
            if term or trunc:
                break
    finally:
        env.close()


# ===================================================================== #
# 2. config
# ===================================================================== #


@pytest.mark.parametrize(
    "config",
    [
        QuadplaneTransitionEnvConfig(),
        QuadplaneTransitionEnvConfig(cruise_speed=14.0, sparse_reward=True),
    ],
)
def test_config_json_round_trip(config: QuadplaneTransitionEnvConfig) -> None:
    """The config survives a JSON round trip with its type, value and hash."""
    restored = QuadplaneTransitionEnvConfig.model_validate_json(
        config.model_dump_json()
    )
    assert type(restored) is QuadplaneTransitionEnvConfig
    assert restored == config
    assert restored.hash == config.hash


def _misaligned_cruise_rotors() -> QuadplaneConfig:
    """The default quadplane with a second cruise rotor that pushes sideways.

    Returns:
        QuadplaneConfig: the vehicle config.
    """
    rotor = QUADPLANE_DEFAULT.cruise_rotors.rotors[0]
    sideways = rotor.replace({"thrust_unit": (1.0, 0.0, 0.0)})
    cruise = QUADPLANE_DEFAULT.cruise_rotors.replace({"rotors": (rotor, sideways)})
    return QUADPLANE_DEFAULT.replace({"cruise_rotors": cruise})


_Config = QuadplaneTransitionEnvConfig

_BAD_CONFIGS: list[tuple[Callable[[], object], str]] = [
    (
        lambda: _Config(waypoints=WaypointHandlerConfig(use_yaw_targets=True)),
        "use_yaw_targets",
    ),
    (lambda: _Config(flight_dome_size=float("inf")), "must be finite"),
    (lambda: _Config(flight_dome_size=250.0), "world_scale"),
    (lambda: _Config(waypoints=WaypointHandlerConfig(min_height=140.0)), "min_height"),
    (lambda: _Config(start_pos=(5.0, 0.0, 0.11)), "start_pos"),
    (lambda: _Config(cruise_lift_limit=1.5), "cruise_lift_limit"),
    (lambda: _Config(vehicle_pool=(_misaligned_cruise_rotors(),)), "cruise_rotors"),
]


@pytest.mark.parametrize(("build", "match"), _BAD_CONFIGS)
def test_config_rejects_bad_fields(build: Callable[[], object], match: str) -> None:
    """Each validator rejects its bad value with a message naming the field."""
    with pytest.raises(ValidationError, match=match):
        build()


def test_env_rejects_a_config_of_the_wrong_type() -> None:
    """The config of another env is a `TypeError` naming the expected class."""
    with pytest.raises(TypeError, match="QuadplaneTransitionEnvConfig"):
        QuadplaneTransitionEnv(config=FixedwingWaypointsEnvConfig())  # pyright: ignore[reportArgumentType]


# ===================================================================== #
# 3. episode end and reward
# ===================================================================== #


def test_hard_contact_ends_the_step_at_the_failure_penalty() -> None:
    """A drop from 3 m onto the pad is a crash at exactly the failure penalty."""
    env = _make_env(QuadplaneTransitionEnvConfig(start_pos=(0.0, 0.0, 3.0)))
    try:
        env.reset(seed=SEED)
        reward, term, info = _run_to_end(env, np.zeros(10), max_steps=60)
        assert term
        assert reward == FAILURE_PENALTY
        assert info["collision"]
        assert not info["env_complete"]
    finally:
        env.close()


def test_leaving_the_dome_ends_the_step_at_the_failure_penalty() -> None:
    """Climbing out of a 3 m dome is a failure at exactly the failure penalty."""
    config = QuadplaneTransitionEnvConfig(
        flight_dome_size=3.0,
        waypoints=WaypointHandlerConfig(
            num_targets=2, goal_reach_distance=4.0, min_height=1.0
        ),
    )
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        reward, term, info = _run_to_end(env, _action(1.0, 0.0), max_steps=300)
        assert term
        assert reward == FAILURE_PENALTY
        assert info["out_of_bounds"]
    finally:
        env.close()


def test_resting_on_the_pad_is_neither_failure_nor_success() -> None:
    """At rest on the pad each step ends nothing and returns the step reward."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        for _ in range(10):
            _, reward, term, trunc, info = env.step(np.zeros(10))
            assert not term and not trunc
            assert not info["collision"]
            assert reward == pytest.approx(-0.01, abs=1e-3)
    finally:
        env.close()


def test_soft_touchdown_after_the_last_waypoint_completes_the_episode() -> None:
    """With no waypoint left, a soft contact with the pad ends the episode as a success."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        _clear_waypoints(env)
        obs, reward, term, _, info = env.step(np.zeros(10))
        assert term
        assert info["env_complete"]
        assert not info["collision"]
        assert reward == 100.0
        assert obs["target_deltas"].shape == (0, 3)
    finally:
        env.close()


def test_a_waypoint_counts_only_when_wing_borne() -> None:
    """A waypoint reached at rest does not count; cruise flight sets the wing-borne flags."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        target = env.waypoints.targets[0]
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, target.tolist(), [0.0, 0.0, 0.0, 1.0]
        )
        _, _, _, _, info = env.step(np.zeros(10))
        assert env.waypoints.distance_to_next_target < 4.0
        assert info["num_targets_reached"] == 0
        assert not info["wing_borne"]
    finally:
        env.close()

    cruising = QUADPLANE_DEFAULT.replace({"starting_velocity": (0.0, 15.0, 0.0)})
    env = _make_env(
        QuadplaneTransitionEnvConfig(
            vehicle_pool=(cruising,), start_pos=(0.0, 0.0, 30.0)
        )
    )
    try:
        env.reset(seed=SEED)
        _, _, _, _, info = env.step(_action(0.0, 1.0))
        assert info["wing_borne"]
        assert info["transitioned"]
    finally:
        env.close()


# ===================================================================== #
# 4. interface
# ===================================================================== #


def test_info_keys_are_fixed() -> None:
    """The info has the same keys after a reset and after a step."""
    env = _make_env()
    try:
        _, info = env.reset(seed=SEED)
        assert set(info) == INFO_KEYS
        _, _, _, _, info = env.step(np.zeros(10))
        assert set(info) == INFO_KEYS
    finally:
        env.close()


def test_unknown_reset_option_is_rejected() -> None:
    """The env takes no reset option, so any key raises."""
    env = _make_env()
    try:
        with pytest.raises(ValidationError, match="foo"):
            env.reset(seed=SEED, options={"foo": 1})
    finally:
        env.close()


def test_rgb_array_render_returns_rgb_frames() -> None:
    """``rgb_array`` frames are RGB `uint8` images of the render resolution."""
    env = _make_env(render_mode="rgb_array")
    try:
        env.reset(seed=SEED)
        for _ in range(3):
            env.step(np.zeros(10))
            frame = env.render()
            assert frame.dtype == np.uint8
            assert frame.shape == (480, 480, 3)
    finally:
        env.close()


def test_flatten_waypoint_env_wraps_the_env() -> None:
    """The flattening wrapper resets and steps, also once every waypoint is reached."""
    env = FlattenWaypointEnv(_make_env(), context_length=2)
    try:
        obs, _ = env.reset(seed=SEED)
        assert obs.shape == env.observation_space.shape
        obs, *_ = env.step(np.zeros(10))
        assert obs.shape == env.observation_space.shape
        inner = env.unwrapped
        assert isinstance(inner, QuadplaneTransitionEnv)
        assert np.any(obs[-6:] != 0.0)
        _clear_waypoints(inner)
        obs, *_ = env.step(np.zeros(10))
        assert obs.shape == env.observation_space.shape
        # no waypoint left: both rows of the context are zero-padded
        np.testing.assert_array_equal(obs[-6:], np.zeros(6))
    finally:
        env.close()
