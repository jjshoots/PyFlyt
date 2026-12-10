"""Tests the rocket landing env in a wind drawn again for each episode.

Covers :class:`~PyFlyt.gym_envs.rocket_envs.rocket_landing_wind_env.RocketLandingWindEnv`
and its config, built directly from the config (not through ``gymnasium.make``).

Covers:

- the default wind distribution, the config round-trip through JSON (power-law
  and gust bases) and the rejected configs;
- the Gymnasium API (``check_env``), the spaces and the info keys;
- seeded determinism, and a new wind for each episode;
- the wind acts on the rocket;
- a forced failure gives exactly the failure penalty, and a landed rocket
  completes in wind;
- the reset options and ``rgb_array`` rendering.
"""

from __future__ import annotations

import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.error import Error
from gymnasium.spaces import Box
from gymnasium.utils.env_checker import check_env, data_equivalence
from pydantic import ValidationError

from PyFlyt.base.randomize import Randomizer, UniformConfig
from PyFlyt.base.types import Vec3
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.wind.models import (
    ConstantWindConfig,
    GustWindConfig,
    PowerLawWindConfig,
)
from PyFlyt.gym_envs.env_config import FAILURE_PENALTY
from PyFlyt.gym_envs.rocket_envs.rocket_landing_env import RocketLandingEnvConfig
from PyFlyt.gym_envs.rocket_envs.rocket_landing_wind_env import (
    RocketLandingWindEnv,
    RocketLandingWindEnvConfig,
)

SEED = 42

INFO_KEYS = {"out_of_bounds", "env_complete", "fatal_collision"}

ZERO_ACTION = np.zeros((7,))
"""All 7 channels at 0: no ignition, no throttle, no finlet, no gimbal."""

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


def _strong_wind(velocity: Vec3) -> Randomizer[AnyWindFieldConfig]:
    """A wind randomizer that always gives one power-law wind.

    Args:
        velocity (Vec3): the wind velocity at the reference height, in m/s.

    Returns:
        Randomizer[AnyWindFieldConfig]: a randomizer with no rules.
    """
    return Randomizer[AnyWindFieldConfig](
        base=PowerLawWindConfig(reference_velocity=velocity), rules={}
    )


def _gust_randomizer() -> Randomizer[AnyWindFieldConfig]:
    """A wind randomizer over a gust base, for the round-trip test.

    Returns:
        Randomizer[AnyWindFieldConfig]: a randomizer of the mean gust wind.
    """
    return Randomizer[AnyWindFieldConfig](
        base=GustWindConfig(intensity=(1.0, 1.0, 0.5), mean_velocity=(1.0, 0.0, 0.0)),
        rules={"mean_velocity.0": UniformConfig(low=-2.0, high=2.0)},
    )


def _env(config: None | RocketLandingWindEnvConfig = None) -> RocketLandingWindEnv:
    """Builds the env from its config, with no render.

    Args:
        config (None | RocketLandingWindEnvConfig): the config; ``None`` is
            the default.

    Returns:
        RocketLandingWindEnv: the env.
    """
    return (config or RocketLandingWindEnvConfig()).instantiate()


def _wind(env: RocketLandingWindEnv) -> PowerLawWindConfig:
    """The power-law wind of the env's current episode.

    Args:
        env (RocketLandingWindEnv): an env after ``reset``.

    Returns:
        PowerLawWindConfig: the episode's wind.
    """
    wind = env.aviary.config.wind
    assert isinstance(wind, PowerLawWindConfig)
    return wind


def _check_env(env: gym.Env, request: pytest.FixtureRequest) -> None:
    """Runs Gymnasium's ``check_env`` and fails on any unexpected warning.

    Args:
        env (gym.Env): the env to check.
        request (pytest.FixtureRequest): the test's request, for ``--gui``.
    """
    with warnings.catch_warnings(record=True) as caught_warnings:
        check_env(
            env.unwrapped, skip_render_check=not request.config.getoption("--gui")
        )

    for warning_message in caught_warnings:
        assert isinstance(warning_message.message, Warning)
        if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
            raise Error(f"Unexpected warning: {warning_message.message}")


# ===================================================================== #
# 1. the config
# ===================================================================== #


def test_default_config_draws_a_power_law_shear() -> None:
    """The default config has no fixed wind and a power-law shear randomizer."""
    config = RocketLandingWindEnvConfig()
    assert config.wind is None
    assert config.wind_randomizer is not None
    assert type(config.wind_randomizer.base) is PowerLawWindConfig
    assert set(config.wind_randomizer.rules) == {
        "reference_velocity.0",
        "reference_velocity.1",
    }


@pytest.mark.parametrize(
    "wind_randomizer",
    [RocketLandingWindEnvConfig().wind_randomizer, _gust_randomizer()],
    ids=["power_law", "gust"],
)
def test_config_round_trip(
    wind_randomizer: None | Randomizer[AnyWindFieldConfig],
) -> None:
    """The config round-trips through JSON with its value, hash and classes."""
    assert wind_randomizer is not None
    config = RocketLandingWindEnvConfig(wind_randomizer=wind_randomizer)
    restored = RocketLandingWindEnvConfig.model_validate_json(config.model_dump_json())
    assert type(restored) is RocketLandingWindEnvConfig
    assert restored == config
    assert restored.hash == config.hash
    assert restored.wind_randomizer is not None
    assert type(restored.wind_randomizer.base) is type(wind_randomizer.base)


def test_config_rejects_wind_beside_wind_randomizer() -> None:
    """A fixed wind beside the default wind randomizer is rejected."""
    with pytest.raises(ValidationError, match="wind_randomizer"):
        RocketLandingWindEnvConfig(wind=ConstantWindConfig(velocity=(1.0, 0.0, 0.0)))


def test_config_rejects_a_start_above_the_ceiling() -> None:
    """The validator inherited from the landing config still applies."""
    with pytest.raises(ValidationError, match="ceiling"):
        RocketLandingWindEnvConfig(start_pos=(0.0, 0.0, 600.0))


def test_env_rejects_a_config_of_the_wrong_type() -> None:
    """The env takes only its own config class."""
    with pytest.raises(TypeError, match="RocketLandingWindEnvConfig"):
        RocketLandingWindEnv(config=RocketLandingEnvConfig())  # pyright: ignore[reportArgumentType]


# ===================================================================== #
# 2. the Gymnasium API
# ===================================================================== #


def test_check_env(request: pytest.FixtureRequest) -> None:
    """The env passes Gymnasium's ``check_env`` with no unexpected warning."""
    env = _env()
    try:
        _check_env(env, request)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("angle_representation", "obs_size"), [("quaternion", 30), ("euler", 29)]
)
def test_observation_is_inside_its_space(
    angle_representation: str, obs_size: int
) -> None:
    """Every observation is in the observation space; the action space is bounded."""
    config = RocketLandingWindEnvConfig().replace(
        {"angle_representation": angle_representation}
    )
    env = _env(config)
    try:
        assert isinstance(env.action_space, Box)
        assert np.all(np.isfinite(env.action_space.low))
        assert np.all(np.isfinite(env.action_space.high))
        env.action_space.seed(SEED)
        obs, _ = env.reset(seed=SEED)
        assert obs.shape == (obs_size,)
        assert obs in env.observation_space
        for _ in range(50):
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            assert obs in env.observation_space
            if term or trunc:
                break
    finally:
        env.close()


def test_info_keys() -> None:
    """Reset info and step info have exactly the rocket info keys."""
    env = _env()
    try:
        _, info = env.reset(seed=SEED)
        assert set(info) == INFO_KEYS
        _, _, _, _, info = env.step(ZERO_ACTION)
        assert set(info) == INFO_KEYS
    finally:
        env.close()


def test_reset_rejects_an_unknown_option() -> None:
    """An unknown reset option raises."""
    env = _env()
    try:
        with pytest.raises(ValidationError, match="randoimize_drop"):
            env.reset(seed=SEED, options={"randoimize_drop": True})
    finally:
        env.close()


def test_rgb_array_render_is_rgb() -> None:
    """An ``rgb_array`` frame is uint8 with 3 channels at the set resolution."""
    config = RocketLandingWindEnvConfig(render_resolution=(32, 48))
    env = config.instantiate(render_mode="rgb_array")
    try:
        env.reset(seed=SEED)
        frame = env.render()
        assert isinstance(frame, np.ndarray)
        assert frame.dtype == np.uint8
        assert frame.shape == (32, 48, 3)
    finally:
        env.close()


# ===================================================================== #
# 3. the wind
# ===================================================================== #


def test_seeded_episodes_are_identical() -> None:
    """Two envs with one seed give the same wind and the same rollout."""
    env_1, env_2 = _env(), _env()
    try:
        obs_1, info_1 = env_1.reset(seed=SEED)
        obs_2, info_2 = env_2.reset(seed=SEED)
        assert data_equivalence(obs_1, obs_2)
        assert data_equivalence(info_1, info_2)
        assert env_1.aviary.config.wind == env_2.aviary.config.wind

        env_1.action_space.seed(SEED)
        env_2.action_space.seed(SEED)
        for _ in range(100):
            step_1 = env_1.step(env_1.action_space.sample())
            step_2 = env_2.step(env_2.action_space.sample())
            assert data_equivalence(step_1, step_2)
            if step_1[2] or step_1[3]:
                break
    finally:
        env_1.close()
        env_2.close()


def test_wind_is_drawn_again_each_episode() -> None:
    """Each reset draws a new horizontal wind inside the default bounds."""
    env = _env()
    try:
        env.reset(seed=0)
        wind_0 = _wind(env)
        env.reset(seed=1)
        wind_1 = _wind(env)
        env.reset()
        wind_2 = _wind(env)
        assert wind_0 != wind_1
        assert wind_2 not in (wind_0, wind_1)
        for wind in (wind_0, wind_1, wind_2):
            vx, vy, vz = wind.reference_velocity
            assert vz == 0.0
            assert abs(vx) <= 3.0
            assert abs(vy) <= 3.0
    finally:
        env.close()


@pytest.mark.parametrize(
    ("wind_randomizer", "pushed"),
    [(_strong_wind((6.0, 0.0, 0.0)), True), (None, False)],
    ids=["wind", "still_air"],
)
def test_wind_pushes_the_rocket(
    wind_randomizer: None | Randomizer[AnyWindFieldConfig], pushed: bool
) -> None:
    """A strong wind moves a falling rocket downwind; still air does not."""
    env = _env(RocketLandingWindEnvConfig(wind_randomizer=wind_randomizer))
    try:
        env.reset(seed=SEED, options={})
        for _ in range(120):
            env.step(ZERO_ACTION)
        x = env.aviary.state(0)[3, 0]
        if pushed:
            assert x > 0.5
        else:
            assert abs(x) < 1e-6
    finally:
        env.close()


# ===================================================================== #
# 4. failure and success
# ===================================================================== #


def test_failure_step_reward_is_the_failure_penalty() -> None:
    """A rocket forced below the floor ends the episode at exactly the penalty."""
    env = _env()
    try:
        env.reset(seed=SEED, options={})
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
        )
        _, reward, term, _, info = env.step(ZERO_ACTION)
        assert term
        assert reward == FAILURE_PENALTY
        assert info["fatal_collision"]
    finally:
        env.close()


def test_landed_rocket_completes_in_wind() -> None:
    """A rocket at rest on the pad completes the task in a strong wind."""
    config = RocketLandingWindEnvConfig(
        start_pos=(0.0, 0.0, 2.585), wind_randomizer=_strong_wind((6.0, 0.0, 0.0))
    )
    env = _env(config)
    try:
        env.reset(seed=SEED, options={})
        _, _, term, trunc, info = env.step(ZERO_ACTION)
        assert not term
        assert trunc
        assert info["env_complete"]
    finally:
        env.close()
