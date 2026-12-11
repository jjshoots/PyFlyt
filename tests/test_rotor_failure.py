"""Tests the multirotor rotor fault env and its fault sampler.

Covers :class:`~PyFlyt.gymnasium_envs.quadx_envs.multirotor_rotor_fault_env.MultirotorRotorFaultEnv`
(`PyFlyt/Multirotor-Rotor-Fault-v0`) and
:class:`~PyFlyt.env_base.utils.rotor_fault_sampler.RotorFaultSampler`.

Covers:

- config and sampler round-trips and the config validators;
- the seeded, deterministic fault schedule of the sampler;
- the observation and action spaces, for each angle representation, with and
  without fault flags, and for a hexarotor and an octorotor;
- the fault flags and info keys rising at the onset;
- a forced full loss of every rotor ending at exactly the failure penalty;
- seeded episode determinism, the rejection of reset options, and
  Gymnasium's ``check_env``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from gymnasium.error import Error
from gymnasium.utils.env_checker import check_env
from pydantic import ValidationError

from PyFlyt.core.components import RotorFaultSpec
from PyFlyt.core.vehicles import MultirotorConfig
from PyFlyt.core.vehicles.presets import HEX_X, OCT_X
from PyFlyt.env_base.env_config import AngleRepresentation
from PyFlyt.env_base.utils.rotor_fault_sampler import RotorFaultSampler
from PyFlyt.gymnasium_envs.quadx_envs.multirotor_rotor_fault_env import (
    MultirotorRotorFaultEnv,
    MultirotorRotorFaultEnvConfig,
)

SEED = 42
ENV_ID = "PyFlyt/Multirotor-Rotor-Fault-v0"
INFO_KEYS = {
    "out_of_bounds",
    "env_complete",
    "collision",
    "fault_active",
    "num_faults_active",
}

# copied from `tests/test_gymnasium_envs.py` (`CHECK_ENV_IGNORE_WARNINGS`); a private
# name is not imported across test modules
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


def _make_env(config: MultirotorRotorFaultEnvConfig) -> MultirotorRotorFaultEnv:
    """Builds a headless env from its config.

    Args:
        config (MultirotorRotorFaultEnvConfig): the env config.

    Returns:
        MultirotorRotorFaultEnv: the env, not yet reset.
    """
    return config.instantiate()


def _hex_with_faults(faults: dict[int, RotorFaultSpec]) -> MultirotorConfig:
    """`HEX_X` with a fixed fault on some rotors.

    Args:
        faults (dict[int, RotorFaultSpec]): the fault of each faulted rotor index.

    Returns:
        MultirotorConfig: the faulted hexarotor.
    """
    specs = tuple(
        spec.replace({"fault": faults[i]}) if i in faults else spec
        for i, spec in enumerate(HEX_X.rotors.rotors)
    )
    return HEX_X.replace({"rotors": HEX_X.rotors.replace({"rotors": specs})})


# ===================================================================== #
# 1. config and sampler
# ===================================================================== #


def test_config_round_trips() -> None:
    """The default config and a two-fault partial-loss config survive JSON."""
    configs = [
        MultirotorRotorFaultEnvConfig(),
        MultirotorRotorFaultEnvConfig(
            faults=RotorFaultSampler(num_faults=2, effectiveness_range=(0.2, 0.6))
        ),
    ]
    for config in configs:
        loaded = MultirotorRotorFaultEnvConfig.model_validate_json(
            config.model_dump_json()
        )
        assert type(loaded) is MultirotorRotorFaultEnvConfig
        assert loaded == config
        assert loaded.hash == config.hash


def test_config_rejects_too_many_faults() -> None:
    """A sampled fault on every rotor of the vehicle is rejected."""
    with pytest.raises(ValidationError, match="num_faults"):
        MultirotorRotorFaultEnvConfig(faults=RotorFaultSampler(num_faults=6))


def test_config_rejects_an_onset_after_the_episode() -> None:
    """An onset range that reaches past the episode end is rejected."""
    with pytest.raises(ValidationError, match="onset_range"):
        MultirotorRotorFaultEnvConfig(faults=RotorFaultSampler(onset_range=(1.0, 12.0)))


def test_config_rejects_a_sampled_fault_over_a_fixed_one() -> None:
    """A sampled schedule over a vehicle with a fixed fault is rejected."""
    vehicle = _hex_with_faults({0: RotorFaultSpec(onset=1.0)})
    with pytest.raises(ValidationError, match="num_faults"):
        MultirotorRotorFaultEnvConfig(
            vehicle_pool=(vehicle,), faults=RotorFaultSampler(num_faults=1)
        )


def test_sampler_rejects_inverted_ranges() -> None:
    """A range with its low above its high, or with no loss, is rejected."""
    with pytest.raises(ValidationError, match="onset_range"):
        RotorFaultSampler(onset_range=(3.0, 1.0))
    with pytest.raises(ValidationError, match="effectiveness_range"):
        RotorFaultSampler(effectiveness_range=(0.6, 0.2))
    with pytest.raises(ValidationError, match="effectiveness_range"):
        RotorFaultSampler(effectiveness_range=(1.0, 1.0))


def test_sampler_is_deterministic_and_seeded() -> None:
    """One seed fixes the schedule; the faulted rotors are distinct and in range."""
    sampler = RotorFaultSampler(num_faults=3, effectiveness_range=(0.2, 0.6))
    first = sampler.sample(HEX_X, np.random.default_rng(SEED))
    second = sampler.sample(HEX_X, np.random.default_rng(SEED))
    assert first == second
    assert first.hash == second.hash

    faults = [r.fault for r in first.rotors.rotors if r.fault is not None]
    assert len(faults) == 3
    for fault in faults:
        assert 1.0 <= fault.onset <= 3.0
        assert 0.2 <= fault.effectiveness <= 0.6

    other = sampler.sample(HEX_X, np.random.default_rng(SEED + 1))
    assert other.hash != first.hash

    # no fault draws nothing and leaves the vehicle as it was
    rng = np.random.default_rng(SEED)
    assert RotorFaultSampler(num_faults=0).sample(HEX_X, rng) is HEX_X
    assert rng.random() == np.random.default_rng(SEED).random()


# ===================================================================== #
# 2. spaces
# ===================================================================== #


_SPACE_CASES: list[tuple[AngleRepresentation, bool, int]] = [
    ("quaternion", True, 31),
    ("euler", True, 30),
    ("quaternion", False, 25),
    ("euler", False, 24),
]


@pytest.mark.parametrize("case", _SPACE_CASES)
def test_observation_is_inside_its_space(
    case: tuple[AngleRepresentation, bool, int],
) -> None:
    """Five seeded random steps give observations inside the observation space."""
    angle_representation, observe_faults, expected_dim = case
    config = MultirotorRotorFaultEnvConfig(
        angle_representation=angle_representation, observe_faults=observe_faults
    )
    env = _make_env(config)
    try:
        obs, _ = env.reset(seed=SEED)
        env.action_space.seed(SEED)
        assert env.observation_space.shape == (expected_dim,)
        assert env.observation_space.contains(obs)
        for _ in range(5):
            obs, *_ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_action_space_is_finite_per_rotor() -> None:
    """Mode -1 has one pwm in [0, 0.8] per rotor; mode 0 has four values."""
    default = MultirotorRotorFaultEnvConfig().action_bounds
    assert default.low == (0.0,) * 6
    assert default.high == (0.8,) * 6

    octo = MultirotorRotorFaultEnvConfig(vehicle_pool=(OCT_X,)).action_bounds
    assert len(octo.low) == 8

    mode_zero = MultirotorRotorFaultEnvConfig(flight_mode=0).action_bounds
    assert len(mode_zero.low) == 4


# ===================================================================== #
# 3. faults in the episode
# ===================================================================== #


def test_fault_flag_rises_at_onset() -> None:
    """The flag of the faulted rotor alone becomes 1 once the onset passes."""
    config = MultirotorRotorFaultEnvConfig(
        vehicle_pool=(_hex_with_faults({2: RotorFaultSpec(onset=0.5)}),),
        faults=RotorFaultSampler(num_faults=0),
    )
    env = _make_env(config)
    hover = np.full(6, 0.57)
    try:
        obs, info = env.reset(seed=SEED)
        assert not info["fault_active"]
        assert np.all(obs[-6:] == 0.0)
        while env.aviary.elapsed_time < 0.5:
            obs, _, term, _, info = env.step(hover)
            assert not term
            if env.aviary.elapsed_time < 0.5:
                assert np.all(obs[-6:] == 0.0)
                assert not info["fault_active"]
        assert np.array_equal(obs[-6:], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        assert info["fault_active"]
        assert info["num_faults_active"] == 1
    finally:
        env.close()


def test_forced_full_loss_crash_ends_at_exactly_the_failure_penalty() -> None:
    """A loss of every rotor at t = 0 crashes; that step's reward is -100."""
    lost = RotorFaultSpec(onset=0.0, effectiveness=0.0)
    config = MultirotorRotorFaultEnvConfig(
        vehicle_pool=(_hex_with_faults(dict.fromkeys(range(6), lost)),),
        faults=RotorFaultSampler(num_faults=0),
    )
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        term, trunc = False, False
        reward, info = 0.0, {}
        while not (term or trunc):
            _, reward, term, trunc, info = env.step(np.full(6, 0.8))
        assert term
        assert reward == env.failure_penalty == -100.0
        assert info["collision"]
        assert info["fault_active"]
        assert info["num_faults_active"] == 6
    finally:
        env.close()


def test_seeded_episodes_are_identical() -> None:
    """One seed gives the same faults, observations and rewards; another differs."""
    config = MultirotorRotorFaultEnvConfig()
    envs = [_make_env(config) for _ in range(3)]
    try:
        obs_a, _ = envs[0].reset(seed=SEED)
        obs_b, _ = envs[1].reset(seed=SEED)
        envs[2].reset(seed=SEED + 1)
        assert np.array_equal(obs_a, obs_b)
        assert np.array_equal(envs[0].fault_onsets, envs[1].fault_onsets)
        assert not np.array_equal(envs[0].fault_onsets, envs[2].fault_onsets)

        actions = np.random.default_rng(SEED).uniform(0.4, 0.8, size=(40, 6))
        for action in actions:
            step_a = envs[0].step(action)
            step_b = envs[1].step(action)
            assert np.array_equal(step_a[0], step_b[0])
            assert step_a[1:4] == step_b[1:4]
            if step_a[2] or step_a[3]:
                break
    finally:
        for env in envs:
            env.close()


def test_reset_rejects_any_option() -> None:
    """The env takes no reset options: a fixed schedule is a config."""
    env = _make_env(MultirotorRotorFaultEnvConfig())
    try:
        with pytest.raises(ValidationError, match="fault_rotor"):
            env.reset(seed=SEED, options={"fault_rotor": 0})
    finally:
        env.close()


def test_info_keys() -> None:
    """Reset and step report the same five info keys."""
    env = _make_env(MultirotorRotorFaultEnvConfig())
    try:
        _, info = env.reset(seed=SEED)
        assert set(info) == INFO_KEYS
        _, _, _, _, info = env.step(np.full(6, 0.57))
        assert set(info) == INFO_KEYS
    finally:
        env.close()


# ===================================================================== #
# 4. Gymnasium API and variants
# ===================================================================== #


def test_check_env() -> None:
    """The env passes Gymnasium's ``check_env`` (render check skipped: headless)."""
    env = _make_env(MultirotorRotorFaultEnvConfig())
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            check_env(env.unwrapped, skip_render_check=True)
        for warning_message in caught_warnings:
            assert isinstance(warning_message.message, Warning)
            if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
                raise Error(f"Unexpected warning: {warning_message.message}")
    finally:
        env.close()


def test_octorotor_variant_runs() -> None:
    """An octorotor with two sampled faults flies a 1 s rollout inside its space."""
    config = MultirotorRotorFaultEnvConfig(
        vehicle_pool=(OCT_X,), faults=RotorFaultSampler(num_faults=2)
    )
    env = _make_env(config)
    try:
        obs, _ = env.reset(seed=SEED)
        assert obs.shape == (37,)
        assert int(np.isfinite(env.fault_onsets).sum()) == 2
        for _ in range(config.agent_hz):
            obs, _, term, trunc, _ = env.step(np.full(8, 0.59))
            assert env.observation_space.contains(obs)
            if term or trunc:
                break
    finally:
        env.close()


def test_env_is_marked_unverified() -> None:
    """The registered id is listed as unverified."""
    from PyFlyt.gymnasium_envs import UNVERIFIED_ENV_IDS

    assert ENV_ID in UNVERIFIED_ENV_IDS
