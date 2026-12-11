"""Tests for `vehicle_pool`, the one vehicle slot of every env config.

Covers:

1. validation: an empty pool and a vehicle of another family are rejected
   by every env config; each family's rule on the sizes of a mixed pool;
2. the draw rule: a pool of one entry draws nothing from the generator, a
   larger pool draws one index, a `Randomizer` entry is sampled;
3. `pool_index` in a Gymnasium env, and the waypoint env's `frame_index`;
4. a mixed QuadX pool in an env: the zero-padded auxiliary state.

The JSON round trip of a mixed pool is a discovered case of
``tests/test_serialization.py`` (``gym_env:mixed_pool``).
"""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pydantic
import pytest

import PyFlyt.gymnasium_envs
import PyFlyt.pettingzoo_envs
from PyFlyt.base import DistributionConfig, Randomizer, ScaledConfig
from PyFlyt.core.vehicles import MultirotorConfig
from PyFlyt.core.vehicles.presets import (
    ACROWING,
    FIXEDWING_DEFAULT,
    GLIDER,
    HEX_X,
    OCT_X,
    QUADX_CF2X,
    ROCKET_DEFAULT,
)
from PyFlyt.env_base.env_config import BaseEnvConfig
from PyFlyt.gymnasium_envs import (
    FixedwingWaypointsEnvConfig,
    MultirotorRotorFaultEnvConfig,
    MultirotorWaypointsEnvConfig,
    QuadXHoverEnvConfig,
)
from PyFlyt.pettingzoo_envs import (
    MAFixedwingDogfightEnvConfig,
    MAQuadXHoverEnvConfig,
    MARelayScoutEnvConfig,
)

SEED = 42

_RULES: dict[str, DistributionConfig] = {
    "rotors.rotors.*.thrust_coef": ScaledConfig(low=0.5, high=0.6)
}


def _env_config_classes() -> list[type[BaseEnvConfig[MultirotorConfig]]]:
    """Every concrete env config class that the two env layers export.

    Returns:
        list[type[BaseEnvConfig[MultirotorConfig]]]: sorted by name.
    """
    found: dict[str, type[BaseEnvConfig[MultirotorConfig]]] = {}
    for package in (PyFlyt.gymnasium_envs, PyFlyt.pettingzoo_envs):
        module = importlib.import_module(package.__name__)
        for name in module.__all__:
            value = getattr(module, name)
            if (
                inspect.isclass(value)
                and issubclass(value, BaseEnvConfig)
                and not inspect.isabstract(value)
                and name.endswith("EnvConfig")
            ):
                found[name] = value
    return [found[name] for name in sorted(found)]


_ENV_CONFIGS = _env_config_classes()


# ===================================================================== #
# 1. validation
# ===================================================================== #


@pytest.mark.parametrize("cls", _ENV_CONFIGS, ids=lambda c: c.__name__)
def test_every_env_config_rejects_an_empty_pool(
    cls: type[BaseEnvConfig[MultirotorConfig]],
) -> None:
    """An empty `vehicle_pool` is rejected, whichever env declares it."""
    with pytest.raises(pydantic.ValidationError, match="vehicle_pool"):
        cls.model_validate({"vehicle_pool": ()})


@pytest.mark.parametrize("cls", _ENV_CONFIGS, ids=lambda c: c.__name__)
def test_every_env_config_has_a_valid_default_pool(
    cls: type[BaseEnvConfig[MultirotorConfig]],
) -> None:
    """The default pool has at least one entry and fixes `vehicle`."""
    config = cls.model_validate({})
    assert len(config.vehicle_pool) >= 1
    assert config.vehicle == config.pool_vehicles[0]


def test_pool_rejects_a_vehicle_of_another_family() -> None:
    """A QuadX env does not take a rocket, plain or randomized."""
    with pytest.raises(pydantic.ValidationError, match="vehicle_pool"):
        QuadXHoverEnvConfig.model_validate({"vehicle_pool": (ROCKET_DEFAULT,)})
    with pytest.raises(pydantic.ValidationError, match="vehicle_pool"):
        QuadXHoverEnvConfig.model_validate(
            {"vehicle_pool": (Randomizer(base=ROCKET_DEFAULT, rules={}),)}
        )


def test_pool_rejects_mixed_control_hz() -> None:
    """Every entry of the pool runs at one control rate."""
    fast = HEX_X.replace({"control_hz": 240})
    with pytest.raises(pydantic.ValidationError, match="control_hz"):
        QuadXHoverEnvConfig(vehicle_pool=(QUADX_CF2X, fast))


def test_quadx_pool_pads_the_auxiliary_state_to_the_largest_vehicle() -> None:
    """A mixed QuadX pool sizes the auxiliary state by its largest rotor count."""
    config = QuadXHoverEnvConfig(vehicle_pool=(QUADX_CF2X, OCT_X))
    assert config.auxiliary_dim == 8
    assert config.vehicle == QUADX_CF2X
    assert len(config.action_bounds.low) == 4


def test_quadx_pool_rejects_mode_minus_one_over_mixed_rotor_counts() -> None:
    """Flight mode -1 has one pwm per rotor, so its bounds differ over the pool."""
    with pytest.raises(pydantic.ValidationError, match="action bounds"):
        QuadXHoverEnvConfig(vehicle_pool=(QUADX_CF2X, HEX_X), flight_mode=-1)
    config = QuadXHoverEnvConfig(vehicle_pool=(HEX_X, HEX_X), flight_mode=-1)
    assert len(config.action_bounds.low) == 6


def test_rotor_fault_pool_rejects_mixed_rotor_counts() -> None:
    """The fault flags have one value per rotor, so the rotor counts must agree."""
    with pytest.raises(pydantic.ValidationError, match="rotor count"):
        MultirotorRotorFaultEnvConfig(vehicle_pool=(HEX_X, OCT_X), flight_mode=0)


def test_fixedwing_pool_rejects_mixed_actuator_counts() -> None:
    """A powered plane and a glider give different actions: rejected."""
    with pytest.raises(pydantic.ValidationError, match="actuator count"):
        FixedwingWaypointsEnvConfig(vehicle_pool=(FIXEDWING_DEFAULT, GLIDER))


def test_ma_quadx_pool_rejects_mixed_rotor_counts() -> None:
    """Every agent has the same spaces, so the rotor counts of the pool agree."""
    with pytest.raises(pydantic.ValidationError, match="rotor count"):
        MAQuadXHoverEnvConfig(vehicle_pool=(QUADX_CF2X, HEX_X))
    config = MAQuadXHoverEnvConfig(
        vehicle_pool=(QUADX_CF2X, Randomizer(base=QUADX_CF2X, rules=_RULES))
    )
    assert config.auxiliary_dim == 4


def test_ma_fixedwing_pool_checks_every_entry() -> None:
    """Each entry must be powered, and the actuator counts must agree."""
    config = MAFixedwingDogfightEnvConfig(vehicle_pool=(ACROWING, FIXEDWING_DEFAULT))
    assert len(config.pool_vehicles) == 2
    with pytest.raises(pydantic.ValidationError, match=r"vehicle_pool\[1\]"):
        MAFixedwingDogfightEnvConfig(vehicle_pool=(ACROWING, GLIDER))


def test_relay_scout_compares_the_relay_with_every_pool_entry() -> None:
    """The relay's control rate must equal that of every scout of the pool."""
    fast = QUADX_CF2X.replace({"control_hz": 240})
    with pytest.raises(pydantic.ValidationError, match=r"vehicle_pool\[0\]"):
        MARelayScoutEnvConfig(vehicle_pool=(fast,))


# ===================================================================== #
# 2. the draw rule
# ===================================================================== #


def test_a_pool_of_one_entry_makes_no_draw() -> None:
    """Index 0, and the generator state does not move."""
    config = QuadXHoverEnvConfig()
    rng = np.random.default_rng(SEED)
    before = rng.bit_generator.state
    assert config.draw_pool_index(rng) == 0
    assert rng.bit_generator.state == before


def test_a_larger_pool_draws_one_index() -> None:
    """The draw is one `integers` call over the pool's indices."""
    config = QuadXHoverEnvConfig(vehicle_pool=(QUADX_CF2X, HEX_X, OCT_X))
    rng = np.random.default_rng(SEED)
    expected = int(np.random.default_rng(SEED).integers(3))
    assert config.draw_pool_index(rng) == expected
    seen = {config.draw_pool_index(rng) for _ in range(50)}
    assert seen == {0, 1, 2}


def test_a_randomizer_entry_is_sampled_and_a_vehicle_entry_is_not() -> None:
    """A vehicle entry comes back as is; a `Randomizer` entry is a fresh sample."""
    entry = Randomizer[MultirotorConfig](base=HEX_X, rules=_RULES)
    config = QuadXHoverEnvConfig(vehicle_pool=(QUADX_CF2X, entry))
    rng = np.random.default_rng(SEED)
    before = rng.bit_generator.state
    assert config.sample_pool_entry(0, rng) is QUADX_CF2X
    assert rng.bit_generator.state == before
    sampled = config.sample_pool_entry(1, rng)
    base_coef = HEX_X.rotors.rotors[0].thrust_coef
    assert 0.5 * base_coef <= sampled.rotors.rotors[0].thrust_coef <= 0.6 * base_coef


# ===================================================================== #
# 3. pool_index
# ===================================================================== #


def test_gym_env_keeps_the_pool_index_of_the_episode() -> None:
    """`pool_index` names the entry that flies, and the vehicle matches it."""
    env = QuadXHoverEnvConfig(vehicle_pool=(QUADX_CF2X, OCT_X)).instantiate()
    try:
        seen: set[int] = set()
        for seed in range(2):
            obs, _ = env.reset(seed=seed)
            seen.add(env.pool_index)
            flown = env.aviary.drones[0].config
            assert isinstance(flown, MultirotorConfig)
            assert len(flown.rotors.rotors) == (4, 8)[env.pool_index]
            assert obs in env.observation_space
            # the auxiliary state is the last 8 values; a quad pads 4 zeros
            if env.pool_index == 0:
                assert np.all(env.compute_auxiliary()[4:] == 0.0)
        assert seen == {0, 1}
    finally:
        env.close()


def test_one_entry_pool_index_is_zero() -> None:
    """A pool of one entry always flies entry 0."""
    env = QuadXHoverEnvConfig().instantiate()
    try:
        for seed in range(3):
            env.reset(seed=seed)
            assert env.pool_index == 0
    finally:
        env.close()


def test_waypoint_frame_index_reports_the_pool_index() -> None:
    """`info["frame_index"]` is the base's `pool_index`, drawn or forced."""
    env = MultirotorWaypointsEnvConfig().instantiate()
    try:
        for seed in range(2):
            _, info = env.reset(seed=seed)
            assert info["frame_index"] == env.pool_index
        _, info = env.reset(seed=SEED, options={"frame_index": 3})
        assert info["frame_index"] == env.pool_index == 3
    finally:
        env.close()
