"""Tests the domain-randomization system in ``PyFlyt.base.randomize``.

Covers the :class:`DistributionConfig` variant family (statistical behaviour of
every distribution, serialization round-trips, ``instantiate`` identity), the
``_matched_leaves`` dotted-path walker (wildcards, indices, dict/list mixes),
and the :class:`Randomizer` itself: construction-time path validation,
determinism, base immutability, type preservation, nested-tree randomization
over an :class:`AviaryConfig`, content hashing, and an end-to-end check that a
sampled config actually reaches the live physics. The example in the module
docstring is run as a doctest.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.random import default_rng

from PyFlyt.base.randomize import (
    ChoiceConfig,
    DistributionConfig,
    NormalConfig,
    Randomizer,
    ScaledConfig,
    ShiftedConfig,
    UniformConfig,
    _matched_leaves,
)
from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.multirotor import Multirotor, MultirotorConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X

# number of draws for the statistical assertions; large enough that the sample
# statistics concentrate tightly around their true values
_N = 5000


def _draw(dist: DistributionConfig, base: float, n: int, seed: int) -> np.ndarray:
    """Draws ``n`` samples from a distribution with a seeded generator.

    Args:
        dist (DistributionConfig): the distribution to sample.
        base (float): the base value handed to relative distributions.
        n (int): number of samples.
        seed (int): generator seed.

    Returns:
        np.ndarray: the drawn samples.
    """
    rng = default_rng(seed)
    return np.array([dist.sample(rng, base) for _ in range(n)])


# ---------------------------------------------------------------------------
# 1. per-distribution statistical behaviour
# ---------------------------------------------------------------------------


def test_uniform_samples_lie_in_bounds_with_right_mean():
    """UniformConfig draws stay within [low, high] and centre on the midpoint."""
    dist = UniformConfig(low=-3.0, high=7.0)
    samples = _draw(dist, base=999.0, n=_N, seed=0)
    assert np.all(samples >= -3.0) and np.all(samples <= 7.0)
    # base is ignored by an absolute distribution
    assert abs(samples.mean() - 2.0) < 0.2


def test_normal_samples_are_finite_and_centred():
    """NormalConfig draws are all finite and the mean is within a few std-errors."""
    dist = NormalConfig(mean=5.0, std=2.0)
    samples = _draw(dist, base=0.0, n=_N, seed=1)
    assert np.all(np.isfinite(samples))
    std_err = 2.0 / np.sqrt(_N)
    assert abs(samples.mean() - 5.0) < 5.0 * std_err


def test_scaled_samples_are_base_times_factor():
    """ScaledConfig returns base * U(low, high), staying inside the scaled band."""
    base = 10.0
    dist = ScaledConfig(low=0.9, high=1.1)
    samples = _draw(dist, base=base, n=_N, seed=2)
    assert np.all(samples >= base * 0.9) and np.all(samples <= base * 1.1)
    assert abs(samples.mean() - base * 1.0) < 0.2


def test_shifted_samples_are_base_plus_offset():
    """ShiftedConfig returns base + U(low, high), staying inside the shifted band."""
    base = 100.0
    dist = ShiftedConfig(low=-1.0, high=1.0)
    samples = _draw(dist, base=base, n=_N, seed=3)
    assert np.all(samples >= base - 1.0) and np.all(samples <= base + 1.0)
    assert abs(samples.mean() - base) < 0.2


def test_choice_only_returns_listed_values_and_covers_them():
    """ChoiceConfig only ever returns listed values and, over many draws, all."""
    choices = [1.0, 2.0, 3.0]
    dist = ChoiceConfig(choices=choices)
    samples = _draw(dist, base=0.0, n=_N, seed=4)
    drawn = set(samples.tolist())
    assert drawn.issubset(set(choices))
    assert drawn == set(choices)


# ---------------------------------------------------------------------------
# 2. distribution variant round-trips and identity
# ---------------------------------------------------------------------------


def test_distribution_variants_round_trip_via_resolve():
    """model_dump -> DistributionConfig.resolve reconstructs an equal instance."""
    dists: list[DistributionConfig] = [
        UniformConfig(low=0.0, high=1.0),
        NormalConfig(mean=0.0, std=1.0),
        ScaledConfig(low=0.9, high=1.1),
        ShiftedConfig(low=-1.0, high=1.0),
        ChoiceConfig(choices=[1.0, 2.0, 3.0]),
    ]
    for dist in dists:
        restored = DistributionConfig.resolve(dist.model_dump())
        assert type(restored) is type(dist)
        assert restored == dist


def test_distribution_family_registers_exactly_the_five_variants():
    """The auto-derived distribution variants are exactly the expected five."""
    assert set(DistributionConfig.__registry__) == {
        "uniform",
        "normal",
        "scaled",
        "shifted",
        "choice",
    }


def test_distribution_instantiate_returns_self():
    """A distribution's live form is itself, so instantiate returns self."""
    dist = ScaledConfig(low=0.9, high=1.1)
    assert dist.instantiate() is dist


# ---------------------------------------------------------------------------
# 3. determinism
# ---------------------------------------------------------------------------


def test_same_seed_yields_identical_sampled_config():
    """The same seed produces an identical (equal) sampled config."""
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotational_drag_coef": UniformConfig(low=0.0, high=2e-4)},
    )
    assert rand.sample(default_rng(7)) == rand.sample(default_rng(7))


def test_different_seed_yields_different_sampled_config():
    """Different seeds almost surely differ for a continuous-support rule."""
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotational_drag_coef": UniformConfig(low=0.0, high=2e-4)},
    )
    assert rand.sample(default_rng(7)) != rand.sample(default_rng(8))


# ---------------------------------------------------------------------------
# 4. base immutability
# ---------------------------------------------------------------------------


def test_sampling_does_not_mutate_the_base_config():
    """Sampling walks a fresh model_dump and never mutates the base config."""
    before = QUADX_CF2X.rotors.rotors[0].thrust_coef
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.*.thrust_coef": ScaledConfig(low=0.5, high=1.5)},
    )
    rand.sample(default_rng(0))
    assert QUADX_CF2X.rotors.rotors[0].thrust_coef == before


# ---------------------------------------------------------------------------
# 5. type preservation
# ---------------------------------------------------------------------------


def test_sample_returns_the_base_config_type():
    """Randomizer over a MultirotorConfig samples a MultirotorConfig."""
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotational_drag_coef": UniformConfig(low=0.0, high=2e-4)},
    )
    assert isinstance(rand.sample(default_rng(0)), MultirotorConfig)


# ---------------------------------------------------------------------------
# 6. wildcard and index semantics through Randomizer.sample
# ---------------------------------------------------------------------------


def test_wildcard_hits_all_rotors_with_independent_draws():
    """A rotors.rotors.*.thrust_coef rule hits all four rotors with distinct draws."""
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.*.thrust_coef": UniformConfig(low=1e-9, high=2e-9)},
    )
    sampled = rand.sample(default_rng(0))
    coefs = [rotor.thrust_coef for rotor in sampled.rotors.rotors]
    assert len(coefs) == 4
    assert len(set(coefs)) == 4


def test_explicit_index_hits_exactly_one_rotor():
    """An explicit index rule changes only the targeted rotor."""
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.0.max_rpm": ScaledConfig(low=2.0, high=2.0)},
    )
    sampled = rand.sample(default_rng(0))
    assert sampled.rotors.rotors[0].max_rpm == pytest.approx(
        2.0 * QUADX_CF2X.rotors.rotors[0].max_rpm
    )
    for i in (1, 2, 3):
        assert sampled.rotors.rotors[i].max_rpm == QUADX_CF2X.rotors.rotors[i].max_rpm


def test_scalar_top_level_path_hits_one_field():
    """A scalar top-level path matches exactly one leaf."""
    data = QUADX_CF2X.model_dump()
    assert len(_matched_leaves(data, ["rotational_drag_coef"])) == 1


def test_negative_index_targets_the_last_element():
    """A negative index resolves against the tail of the list."""
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.-1.max_rpm": ScaledConfig(low=2.0, high=2.0)},
    )
    sampled = rand.sample(default_rng(0))
    assert sampled.rotors.rotors[-1].max_rpm == pytest.approx(
        2.0 * QUADX_CF2X.rotors.rotors[-1].max_rpm
    )
    assert sampled.rotors.rotors[0].max_rpm == QUADX_CF2X.rotors.rotors[0].max_rpm


def test_out_of_range_index_matches_nothing():
    """An out-of-range index selects no leaf."""
    data = QUADX_CF2X.model_dump()
    assert _matched_leaves(data, ["rotors", "rotors", "9", "max_rpm"]) == []


# ---------------------------------------------------------------------------
# 7. _matched_leaves directly
# ---------------------------------------------------------------------------


def test_matched_leaves_resolves_nested_dict_path():
    """A path descending through nested dicts resolves to (container, key)."""
    data = QUADX_CF2X.model_dump()
    matches = _matched_leaves(data, ["controller", "ang_vel", "kp"])
    assert len(matches) == 1
    container, key = matches[0]
    assert key == "kp"
    assert container[key] == data["controller"]["ang_vel"]["kp"]


def test_matched_leaves_resolves_dict_variant_leaf():
    """A dict-typed leaf such as mixer.variant resolves cleanly."""
    data = QUADX_CF2X.model_dump()
    matches = _matched_leaves(data, ["mixer", "variant"])
    assert len(matches) == 1
    container, key = matches[0]
    assert container[key] == "sign_mixer"


def test_matched_leaves_star_on_non_list_returns_empty():
    """A ``*`` segment applied to a non-list matches nothing."""
    data = QUADX_CF2X.model_dump()
    assert _matched_leaves(data, ["rotational_drag_coef", "*"]) == []
    assert _matched_leaves(data, ["controller", "*"]) == []


def test_matched_leaves_resolves_dict_list_mix():
    """A dict -> list -> index -> dict path resolves through the mixed nesting."""
    data = QUADX_CF2X.model_dump()
    matches = _matched_leaves(data, ["body", "bodies", "0", "link_id"])
    assert len(matches) == 1
    container, key = matches[0]
    assert container[key] == 4


# ---------------------------------------------------------------------------
# 8. unmatched paths raise at construction (model_post_init)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "rotors.rotors.*.nope",  # typo'd leaf
        "rotational_drag_coef.*",  # wildcard on a scalar
        "rotors.rotors.9.max_rpm",  # index out of range
        "not_a_key",  # nonexistent top-level key
    ],
)
def test_unmatched_rule_path_raises_at_construction(path: str):
    """A rule path matching no field raises ValueError when the Randomizer is built."""
    with pytest.raises(ValueError, match="matches no field"):
        Randomizer(base=QUADX_CF2X, rules={path: UniformConfig(low=0.0, high=1.0)})


# ---------------------------------------------------------------------------
# 9. non-scalar leaves
# ---------------------------------------------------------------------------


def test_scaled_on_tuple_field_raises_type_error_at_sample():
    """A relative distribution on a tuple leaf raises a helpful TypeError."""
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.*.thrust_unit": ScaledConfig(low=0.9, high=1.1)},
    )
    with pytest.raises(TypeError, match="randomizes scalar fields"):
        rand.sample(default_rng(0))


def test_shifted_on_tuple_field_raises_type_error_at_sample():
    """ShiftedConfig on a tuple leaf raises the same scalar-guard TypeError."""
    rand = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.0.thrust_unit": ShiftedConfig(low=-0.1, high=0.1)},
    )
    with pytest.raises(TypeError, match="randomizes scalar fields"):
        rand.sample(default_rng(0))
    # NOTE: absolute distributions (Uniform/Normal/Choice) do NOT guard against a
    # non-scalar base — `_as_scalar` is only used by Scaled/Shifted. An absolute
    # rule on a tuple leaf simply writes a float and then fails downstream at
    # model_validate; there is no TypeError guard there, so we do not assert one.


# ---------------------------------------------------------------------------
# 10. nested-tree randomization over an AviaryConfig
# ---------------------------------------------------------------------------


def test_nested_tree_randomization_over_aviary():
    """A drones.*.rotors.*.max_rpm rule randomizes both drones independently."""
    base = AviaryConfig(drones=[QUADX_CF2X, QUADX_CF2X.with_pose((5.0, 0.0, 1.0))])
    rand = Randomizer(
        base=base,
        rules={
            "drones.*.rotors.rotors.*.max_rpm": UniformConfig(low=1000.0, high=2000.0)
        },
    )
    sampled = rand.sample(default_rng(1))

    drone0, drone1 = sampled.drones
    assert isinstance(drone0, MultirotorConfig)
    assert isinstance(drone1, MultirotorConfig)
    vals0 = [rotor.max_rpm for rotor in drone0.rotors.rotors]
    vals1 = [rotor.max_rpm for rotor in drone1.rotors.rotors]
    # every rotor across both drones got an independent draw
    assert len(set(vals0)) == 4
    assert len(set(vals1)) == 4
    assert set(vals0).isdisjoint(set(vals1))

    # the sampled tree still round-trips through JSON and instantiates
    restored = AviaryConfig.model_validate_json(sampled.model_dump_json())
    assert restored == sampled
    aviary = sampled.instantiate(np_random=default_rng(0))
    try:
        assert len(aviary.drones) == 2
    finally:
        aviary.disconnect()


# ---------------------------------------------------------------------------
# 11. Randomizer.hash
# ---------------------------------------------------------------------------


def test_hash_stable_for_equal_randomizers():
    """Two randomizers with equal base and rules hash identically."""
    rules = {"rotational_drag_coef": UniformConfig(low=0.0, high=2e-4)}
    a = Randomizer(base=QUADX_CF2X, rules=dict(rules))
    b = Randomizer(base=QUADX_CF2X, rules=dict(rules))
    assert a.hash == b.hash


def test_hash_changes_when_a_distribution_parameter_changes():
    """Changing a distribution parameter changes the randomizer hash."""
    a = Randomizer(
        base=QUADX_CF2X,
        rules={"rotational_drag_coef": UniformConfig(low=0.0, high=2e-4)},
    )
    b = Randomizer(
        base=QUADX_CF2X,
        rules={"rotational_drag_coef": UniformConfig(low=0.0, high=3e-4)},
    )
    assert a.hash != b.hash


def test_hash_changes_when_the_base_changes():
    """Changing the base config changes the randomizer hash."""
    rules = {"rotational_drag_coef": UniformConfig(low=0.0, high=2e-4)}
    a = Randomizer(base=QUADX_CF2X, rules=dict(rules))
    b = Randomizer(base=QUADX_CF2X.with_pose((1.0, 2.0, 3.0)), rules=dict(rules))
    assert a.hash != b.hash


# ---------------------------------------------------------------------------
# 12. end-to-end: randomization reaches the live physics
# ---------------------------------------------------------------------------


def test_sampled_config_reaches_the_live_motors():
    """A sampled thrust_coef propagates all the way into the live motor array."""
    sampled = Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.*.thrust_coef": UniformConfig(low=1e-9, high=2e-9)},
    ).sample(default_rng(3))

    aviary = AviaryConfig(drones=[sampled]).instantiate(np_random=default_rng(0))
    try:
        drone = aviary.drones[0]
        assert isinstance(drone, Multirotor)
        # thrust_coef is stored with a trailing [..., None] axis, so flatten it
        live = drone.motors.thrust_coef.flatten()
        expected = [rotor.thrust_coef for rotor in sampled.rotors.rotors]
        assert np.allclose(live, expected)
    finally:
        aviary.disconnect()


# ---------------------------------------------------------------------------
# 13. the documented example
# ---------------------------------------------------------------------------


def test_module_docstring_example_runs():
    """The example in the `PyFlyt.base.randomize` module docstring runs as written."""
    import doctest

    from PyFlyt.base import randomize

    results = doctest.testmod(randomize)
    assert results.attempted > 0
    assert results.failed == 0


def test_error_message_names_a_path_that_exists():
    """The path the scalar-leaf error recommends is itself a valid rule path."""
    with pytest.raises(TypeError) as excinfo:
        Randomizer(
            base=QUADX_CF2X,
            rules={"rotors.rotors.*.thrust_unit": ScaledConfig(low=0.9, high=1.1)},
        ).sample(default_rng(0))
    assert "`rotors.rotors.*.thrust_coef`" in str(excinfo.value)
    Randomizer(
        base=QUADX_CF2X,
        rules={"rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1)},
    ).sample(default_rng(0))
