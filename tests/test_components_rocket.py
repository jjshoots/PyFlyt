"""Tests the rocket physics components ported to the 2.0 config-instance pattern.

Covers, for both boosters and gimbals:

- config round-trips (``model_dump`` -> ``ComponentConfig.resolve``), stable
  content hashing, and auto-derived variant strings;
- construction-time validation moved into pydantic;
- exact numerical regression against a captured GOLDEN fixture: the live 2.0
  boosters and gimbal (from :data:`ROCKET_DEFAULT`) are driven in lockstep with
  a fixed seeded ignition/throttle/gimbal sequence and their rotations, states,
  fuel, and ignition are compared against a ``.npz`` fixture captured from the
  current 2.0 stack (proven bit-exact to PyFlyt 1.0 in git history). The drive
  logic is shared verbatim with the capture script in :mod:`golden.rollouts`.
"""

from __future__ import annotations

from typing import Any

import pytest
from golden import assert_matches_golden
from golden.rollouts import rollout_rocket_components
from pydantic import ValidationError

from PyFlyt.core.components.base import ComponentConfig
from PyFlyt.core.components.boosters import BoostersConfig, BoosterSpec
from PyFlyt.core.components.gimbals import GimbalsConfig, GimbalSpec

# ---------------------------------------------------------------------------
# spec factories with valid defaults
# ---------------------------------------------------------------------------


def _booster_spec(**overrides: Any) -> BoosterSpec:
    """Builds a valid :class:`BoosterSpec`, overriding fields as given.

    Args:
        **overrides (Any): field values to override on the default spec.

    Returns:
        BoosterSpec: the constructed spec.
    """
    params: dict[str, Any] = dict(
        link_id=1,
        fueltank_id=0,
        tau=0.01,
        total_fuel_mass=410.9,
        max_fuel_rate=1.451,
        max_inertia=(1678.0, 1678.0, 7.01),
        min_thrust=2966.7,
        max_thrust=7607.0,
        thrust_unit=(0.0, 0.0, 1.0),
        reignitable=True,
        noise_ratio=0.0,
    )
    params.update(overrides)
    return BoosterSpec(**params)


def _gimbal_spec(**overrides: Any) -> GimbalSpec:
    """Builds a valid :class:`GimbalSpec`, overriding fields as given.

    Args:
        **overrides (Any): field values to override on the default spec.

    Returns:
        GimbalSpec: the constructed spec.
    """
    params: dict[str, Any] = dict(
        gimbal_unit_1=(1.0, 0.0, 0.0),
        gimbal_unit_2=(0.0, 1.0, 0.0),
        gimbal_tau=0.01,
        gimbal_range_degrees=(5.0, 5.0),
    )
    params.update(overrides)
    return GimbalSpec(**params)


# ---------------------------------------------------------------------------
# 1. config round-trip, hashing, and variants
# ---------------------------------------------------------------------------


def test_boosters_config_round_trip_and_variant():
    """A booster config round-trips through resolve and derives its variant."""
    cfg = BoostersConfig(boosters=[_booster_spec(), _booster_spec(link_id=3)])
    assert cfg.variant == "boosters"

    restored = ComponentConfig.resolve(cfg.model_dump())
    assert type(restored) is BoostersConfig
    assert restored == cfg


def test_gimbals_config_round_trip_and_variant():
    """A gimbal config round-trips through resolve and derives its variant."""
    cfg = GimbalsConfig(gimbals=[_gimbal_spec()])
    assert cfg.variant == "gimbals"

    restored = ComponentConfig.resolve(cfg.model_dump())
    assert type(restored) is GimbalsConfig
    assert restored == cfg


def test_boosters_config_hash_stable_and_content_sensitive():
    """Equal booster configs hash identically; content changes change the hash."""
    a = BoostersConfig(boosters=[_booster_spec()])
    b = BoostersConfig(boosters=[_booster_spec()])
    c = BoostersConfig(boosters=[_booster_spec(max_thrust=8000.0)])
    assert a.hash == b.hash
    assert a.hash != c.hash


def test_gimbals_config_hash_stable_and_content_sensitive():
    """Equal gimbal configs hash identically; content changes change the hash."""
    a = GimbalsConfig(gimbals=[_gimbal_spec()])
    b = GimbalsConfig(gimbals=[_gimbal_spec()])
    c = GimbalsConfig(gimbals=[_gimbal_spec(gimbal_tau=0.02)])
    assert a.hash == b.hash
    assert a.hash != c.hash


def test_root_constructor_dispatches_to_component_variants():
    """The family root dispatches to the correct component subclass by variant."""
    boosters = ComponentConfig(variant="boosters", boosters=[_booster_spec()])
    gimbals = ComponentConfig(variant="gimbals", gimbals=[_gimbal_spec()])
    assert type(boosters) is BoostersConfig
    assert type(gimbals) is GimbalsConfig


# ---------------------------------------------------------------------------
# 2. validation
# ---------------------------------------------------------------------------


def test_min_thrust_above_max_thrust_rejected():
    """A booster with min_thrust greater than max_thrust is rejected."""
    with pytest.raises(ValidationError, match="min_thrust"):
        _booster_spec(min_thrust=8000.0, max_thrust=7607.0)


def test_negative_physical_quantity_rejected():
    """A booster with a negative physical quantity is rejected."""
    with pytest.raises(ValidationError, match="nonnegative"):
        _booster_spec(total_fuel_mass=-1.0)


def test_booster_zero_tau_rejected():
    """A booster with tau == 0 is rejected (PositiveFloat)."""
    with pytest.raises(ValidationError):
        _booster_spec(tau=0.0)


def test_non_orthogonal_gimbal_axes_rejected():
    """Non-orthogonal gimbal axes raise, tightening 1.0's warning to an error."""
    with pytest.raises(ValidationError, match="orthogonal"):
        _gimbal_spec(gimbal_unit_1=(1.0, 0.0, 0.0), gimbal_unit_2=(1.0, 1.0, 0.0))


def test_gimbal_zero_tau_rejected():
    """A gimbal with gimbal_tau == 0 is rejected (PositiveFloat)."""
    with pytest.raises(ValidationError):
        _gimbal_spec(gimbal_tau=0.0)


def test_negative_gimbal_range_rejected():
    """A gimbal with a negative actuation range entry is rejected."""
    with pytest.raises(ValidationError, match="nonnegative"):
        _gimbal_spec(gimbal_range_degrees=(-5.0, 5.0))


def test_unit_vec3_normalization_observable():
    """UnitVec3 normalizes non-unit thrust and gimbal axes silently."""
    booster = _booster_spec(thrust_unit=(0.0, 0.0, 5.0))
    assert booster.thrust_unit == (0.0, 0.0, 1.0)

    gimbal = _gimbal_spec(gimbal_unit_1=(2.0, 0.0, 0.0))
    assert gimbal.gimbal_unit_1 == (1.0, 0.0, 0.0)


def test_empty_component_lists_rejected():
    """Both component configs reject an empty spec list."""
    with pytest.raises(ValidationError):
        BoostersConfig(boosters=[])
    with pytest.raises(ValidationError):
        GimbalsConfig(gimbals=[])


# ---------------------------------------------------------------------------
# 3. numerical regression against a captured golden fixture
# ---------------------------------------------------------------------------


def test_numerical_regression_against_golden_rocket():
    """New boosters/gimbals exactly match their captured golden drive.

    The live 2.0 boosters and gimbal (from :data:`ROCKET_DEFAULT`, booster noise
    zeroed) are driven in lockstep from a low fuel load through an
    ignition-on/off/reignite sequence, a sinusoidal throttle, and a two-axis
    gimbal sweep. Their per-step rotation matrices, gimbal states, booster states,
    remaining fuel, and ignition state must exactly equal the captured golden,
    via the shared :func:`rollout_rocket_components`.
    """
    assert_matches_golden("comp_rocket", rollout_rocket_components())
