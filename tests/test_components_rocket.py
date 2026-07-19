"""Tests the rocket physics components ported to the 2.0 config-instance pattern.

Covers, for both boosters and gimbals:

- config round-trips (``model_dump`` -> ``ComponentConfig.resolve``), stable
  content hashing, and auto-derived variant strings;
- construction-time validation moved into pydantic;
- exact numerical equivalence against the PyFlyt 1.0 abstractions, driven
  through a live headless ``Aviary`` rocket.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from PyFlyt.core.components.base import ComponentConfig, DroneContext
from PyFlyt.core.components.boosters import Boosters, BoostersConfig, BoosterSpec
from PyFlyt.core.components.gimbals import Gimbals, GimbalsConfig, GimbalSpec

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
# 3. numerical equivalence against PyFlyt 1.0
# ---------------------------------------------------------------------------


def _make_rocket_env():
    """Spawns a headless single-rocket Aviary.

    Returns:
        tuple: the ``Aviary`` and its rocket drone.
    """
    from PyFlyt.core import Aviary

    env = Aviary(
        start_pos=np.array([[0.0, 0.0, 1.0]]),
        start_orn=np.zeros((1, 3)),
        drone_type="rocket",
        render=False,
    )
    return env, env.drones[0]


def _boosters_config_from_legacy(old: Boosters | Any) -> BoostersConfig:
    """Mirrors a 1.0 ``Boosters`` object's parameters into a 2.0 config.

    Trailing-axis reshapes applied by 1.0 (``thrust_unit[..., None]``) are
    undone when reading the attributes back.

    Args:
        old (Boosters | Any): the live 1.0 booster object.

    Returns:
        BoostersConfig: an equivalent 2.0 config with noise disabled.
    """
    thrust_unit = np.asarray(old.thrust_unit)[..., 0]  # undo `[..., None]`
    fueltank_ids = [None if t is None else int(t) for t in old.fueltank_ids]
    specs = [
        BoosterSpec(
            link_id=int(old.booster_ids[i]),
            fueltank_id=fueltank_ids[i],
            tau=float(old.tau[i]),
            total_fuel_mass=float(old.total_fuel_mass[i]),
            max_fuel_rate=float(old.max_fuel_rate[i]),
            max_inertia=tuple(float(x) for x in old.max_inertia[i]),
            min_thrust=float(old.min_thrust[i]),
            max_thrust=float(old.max_thrust[i]),
            thrust_unit=tuple(float(x) for x in thrust_unit[i]),
            reignitable=bool(old.reignitable[i]),
            noise_ratio=0.0,
        )
        for i in range(old.num_boosters)
    ]
    return BoostersConfig(boosters=specs)


def _gimbals_config_from_legacy(old: Gimbals | Any) -> GimbalsConfig:
    """Mirrors a 1.0 ``Gimbals`` object's parameters into a 2.0 config.

    The rotation-axis unit vectors are reconstructed from the skew-symmetric
    generator matrices ``w1``/``w2``, and the range is converted back to degrees.

    Args:
        old (Gimbals | Any): the live 1.0 gimbal object.

    Returns:
        GimbalsConfig: an equivalent 2.0 config.
    """
    unit_1 = np.stack([old.w1[:, 2, 1], old.w1[:, 0, 2], old.w1[:, 1, 0]], axis=-1)
    unit_2 = np.stack([old.w2[:, 2, 1], old.w2[:, 0, 2], old.w2[:, 1, 0]], axis=-1)
    range_degrees = np.rad2deg(old.gimbal_range_radians)
    specs = [
        GimbalSpec(
            gimbal_unit_1=tuple(float(x) for x in unit_1[i]),
            gimbal_unit_2=tuple(float(x) for x in unit_2[i]),
            gimbal_tau=float(old.gimbal_tau[i]),
            gimbal_range_degrees=tuple(float(x) for x in range_degrees[i]),
        )
        for i in range(old.num_gimbals)
    ]
    return GimbalsConfig(gimbals=specs)


def test_numerical_equivalence_against_legacy_rocket():
    """New boosters/gimbals exactly match the 1.0 objects under identical drive."""
    env, drone = _make_rocket_env()
    rocket: Any = drone
    try:
        old_boosters = rocket.boosters
        old_gimbal = rocket.booster_gimbal

        # build the 2.0 components from the live 1.0 objects
        new_boosters = _boosters_config_from_legacy(old_boosters).instantiate(
            DroneContext(
                p=env,
                uav_id=drone.Id,
                physics_period=drone.physics_period,
                np_random=np.random.default_rng(0),
            )
        )
        new_gimbal = _gimbals_config_from_legacy(old_gimbal).instantiate(
            DroneContext(
                p=env,
                uav_id=drone.Id,
                physics_period=drone.physics_period,
                np_random=np.random.default_rng(0),
            )
        )

        # zero noise on both so the rng cannot desync the two objects
        old_boosters.noise_ratio = np.zeros_like(old_boosters.noise_ratio)
        new_boosters.noise_ratio = np.zeros_like(new_boosters.noise_ratio)
        # same-seeded rng per object; noise is zeroed, so draws are identical
        old_boosters.np_random = np.random.default_rng(0)

        # reset both to a low fuel load so depletion and hard-cutoff are exercised
        starting_fuel_ratio = 0.0008
        old_boosters.reset(starting_fuel_ratio=starting_fuel_ratio)
        new_boosters.reset(starting_fuel_ratio=starting_fuel_ratio)
        old_gimbal.reset()
        new_gimbal.reset()

        for i in range(60):
            # ignition on, then off, then a reignition attempt, then off again
            ignition_on = (i < 20) or (30 <= i < 45)
            ignition = np.array([1.0 if ignition_on else 0.0])
            pwm = np.array([0.5 + 0.5 * np.sin(i * 0.2)])
            gimbal_cmd = np.array([np.sin(i * 0.3), np.cos(i * 0.25)])

            old_rotation = old_gimbal.compute_rotation(gimbal_cmd)
            new_rotation = new_gimbal.compute_rotation(gimbal_cmd)

            old_boosters.physics_update(
                ignition=ignition, pwm=pwm, rotation=old_rotation
            )
            new_boosters.physics_update(
                ignition=ignition, pwm=pwm, rotation=new_rotation
            )

            # rotation matrices are exactly equal
            np.testing.assert_array_equal(old_rotation, new_rotation)
            # gimbal state exactly equal
            np.testing.assert_array_equal(
                old_gimbal.get_states(), new_gimbal.get_states()
            )
            # booster states (ignition, fuel ratio, throttle) exactly equal
            np.testing.assert_array_equal(
                old_boosters.get_states(), new_boosters.get_states()
            )
            # fuel mass and ignition state exactly equal
            np.testing.assert_array_equal(
                old_boosters.ratio_fuel_remaining, new_boosters.ratio_fuel_remaining
            )
            np.testing.assert_array_equal(
                old_boosters.ignition_state, new_boosters.ignition_state
            )
    finally:
        env.disconnect()
