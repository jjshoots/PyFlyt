"""Tests the ported aerodynamic drone components.

Covers motors, lifting surfaces, and boring bodies:

- config round-trip (``model_dump`` -> ``ComponentConfig.resolve``), stable
  hashing, and auto-derived variant names;
- pydantic validation that replaced 1.0's construction-time asserts and
  warnings (positive ``tau``, orthogonal lift/forward units, silent
  :data:`~PyFlyt.base.UnitVec3` normalization, nonempty spec lists,
  nonnegative drag terms);
- bitwise numerical regression against captured GOLDEN fixtures: each live 2.0
  component (from its bundled vehicle preset) is driven with a fixed seeded
  command sequence and its applied forces/torques and states are compared
  against ``.npz`` fixtures captured from the current 2.0 stack (proven
  bit-exact to PyFlyt 1.0 in git history). The drive logic is shared verbatim
  with the capture script in :mod:`golden.rollouts`.
"""

from __future__ import annotations

import numpy as np
import pytest
from golden import assert_matches_golden
from golden.rollouts import (
    rollout_boring_bodies,
    rollout_boring_bodies_state_update,
    rollout_lifting_surfaces,
    rollout_lifting_surfaces_state_update,
    rollout_motors,
)

from PyFlyt.core.components.base import ComponentConfig, DroneContext
from PyFlyt.core.components.boring_bodies import BoringBodiesConfig, BoringBodySpec
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfacesConfig,
    LiftingSurfaceSpec,
)
from PyFlyt.core.components.motors import RotorsConfig, RotorSpec
from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _valid_surface_spec(**overrides) -> LiftingSurfaceSpec:
    """Builds a valid lifting surface spec, applying any field overrides.

    Args:
        **overrides: field values overriding the defaults.

    Returns:
        LiftingSurfaceSpec: the constructed spec.
    """
    params: dict[str, object] = dict(
        link_id=1,
        lifting_unit=(0.0, 0.0, 1.0),
        forward_unit=(1.0, 0.0, 0.0),
        Cl_alpha_2D=6.283,
        chord=0.3,
        span=1.6,
        flap_to_chord=0.3,
        eta=0.65,
        alpha_0_base=-2.0,
        alpha_stall_P_base=14.0,
        alpha_stall_N_base=-9.0,
        Cd_0=0.01,
        deflection_limit=0.0,
        tau=0.05,
    )
    params.update(overrides)
    return LiftingSurfaceSpec.model_validate(params)


# ===========================================================================
# 1. config round-trip, hashing, and variant derivation
# ===========================================================================


def test_lifting_surfaces_variant_and_round_trip():
    """LiftingSurfacesConfig derives its variant and round-trips via resolve."""
    cfg = LiftingSurfacesConfig(surfaces=[_valid_surface_spec()])
    assert cfg.variant == "lifting_surfaces"

    restored = ComponentConfig.resolve(cfg.model_dump())
    assert type(restored) is LiftingSurfacesConfig
    assert restored == cfg
    assert restored.hash == cfg.hash


def test_boring_bodies_variant_and_round_trip():
    """BoringBodiesConfig derives its variant and round-trips via resolve."""
    cfg = BoringBodiesConfig(
        bodies=[
            BoringBodySpec(
                link_id=4, drag_coefs=(3.0, 3.0, 3.0), normal_areas=(4e-4, 4e-4, 4e-4)
            )
        ]
    )
    assert cfg.variant == "boring_bodies"

    restored = ComponentConfig.resolve(cfg.model_dump())
    assert type(restored) is BoringBodiesConfig
    assert restored == cfg
    assert restored.hash == cfg.hash


def test_rotors_variant_and_round_trip():
    """RotorsConfig derives its variant and round-trips via resolve."""
    cfg = RotorsConfig(
        rotors=[RotorSpec(link_id=0, thrust_coef=1e-9, torque_coef=1e-11, max_rpm=1000)]
    )
    assert cfg.variant == "rotors"

    restored = ComponentConfig.resolve(cfg.model_dump())
    assert type(restored) is RotorsConfig
    assert restored == cfg
    assert restored.hash == cfg.hash


def test_hash_stable_and_content_sensitive():
    """Equal specs hash identically; a changed field changes the hash."""
    a = LiftingSurfacesConfig(surfaces=[_valid_surface_spec()])
    b = LiftingSurfacesConfig(surfaces=[_valid_surface_spec()])
    c = LiftingSurfacesConfig(surfaces=[_valid_surface_spec(span=2.0)])
    assert a.hash == b.hash
    assert a.hash != c.hash


# ===========================================================================
# 2. validation
# ===========================================================================


@pytest.mark.parametrize("bad_tau", [0.0, -0.01])
def test_surface_rejects_nonpositive_tau(bad_tau):
    """A zero or negative tau is rejected (was a 1.0 construction assert)."""
    with pytest.raises(ValueError):
        _valid_surface_spec(tau=bad_tau)


@pytest.mark.parametrize("bad_tau", [0.0, -1.0])
def test_rotor_rejects_nonpositive_tau(bad_tau):
    """The motor spec likewise rejects a nonpositive tau."""
    with pytest.raises(ValueError):
        RotorSpec(
            link_id=0, thrust_coef=1e-9, torque_coef=1e-11, max_rpm=1000, tau=bad_tau
        )


def test_surface_rejects_non_orthogonal_units():
    """Non-orthogonal lift/forward units raise (1.0 only warned)."""
    with pytest.raises(ValueError, match="orthogonal"):
        _valid_surface_spec(lifting_unit=(0.0, 0.0, 1.0), forward_unit=(0.0, 0.7, 0.7))


def test_surface_unit_vectors_normalize_silently():
    """UnitVec3 normalizes non-unit input; orthogonality still holds."""
    spec = _valid_surface_spec(
        lifting_unit=(0.0, 0.0, 2.0), forward_unit=(5.0, 0.0, 0.0)
    )
    assert spec.lifting_unit == (0.0, 0.0, 1.0)
    assert spec.forward_unit == (1.0, 0.0, 0.0)


def test_lifting_surfaces_rejects_empty_list():
    """An empty surface list is rejected by the min_length constraint."""
    with pytest.raises(ValueError):
        LiftingSurfacesConfig(surfaces=[])


def test_boring_bodies_rejects_empty_list():
    """An empty body list is rejected by the min_length constraint."""
    with pytest.raises(ValueError):
        BoringBodiesConfig(bodies=[])


@pytest.mark.parametrize("field", ["drag_coefs", "normal_areas"])
def test_boring_body_rejects_negative_terms(field):
    """Negative drag coefficients or normal areas are rejected."""
    params: dict[str, object] = dict(
        link_id=4, drag_coefs=(1.0, 1.0, 1.0), normal_areas=(1.0, 1.0, 1.0)
    )
    params[field] = (-1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        BoringBodySpec.model_validate(params)


# ===========================================================================
# 3. numerical regression vs captured golden fixtures
# ===========================================================================


def test_lifting_surfaces_match_golden():
    """2.0 lifting surfaces bit-match their captured golden forces and states.

    The fixed-wing lifting surfaces are driven with a fixed seeded sequence of
    local velocities and actuation commands; their applied forces/torques (kind,
    link, vector) and actuation states must exactly equal the captured golden,
    via the shared :func:`rollout_lifting_surfaces`.
    """
    assert_matches_golden("comp_lifting_surfaces", rollout_lifting_surfaces())


def test_lifting_surfaces_state_update_match_golden():
    """The 2.0 state_update reproduces the captured golden surface velocities."""
    assert_matches_golden(
        "comp_lifting_surfaces_state", rollout_lifting_surfaces_state_update()
    )


def test_boring_bodies_match_golden():
    """2.0 boring bodies bit-match their captured golden quadx drag forces."""
    assert_matches_golden("comp_boring_bodies", rollout_boring_bodies())


def test_boring_bodies_expose_no_actuation_state():
    """Boring bodies have no actuation state: ``get_states`` is an empty array.

    PyFlyt 1.0 raised ``NotImplementedError`` here; 2.0 instead returns ``(0,)``
    for a uniform component protocol.
    """
    env = AviaryConfig(drones=[QUADX_CF2X]).instantiate(
        np_random=np.random.default_rng(0)
    )
    try:
        ctx = DroneContext(
            p=env,
            uav_id=env.drones[0].Id,
            physics_period=1.0 / env.physics_hz,
            np_random=np.random.default_rng(0),
        )
        bodies = BoringBodiesConfig(
            bodies=[
                BoringBodySpec(
                    link_id=4,
                    drag_coefs=(3.0, 3.0, 3.0),
                    normal_areas=(4e-4, 4e-4, 4e-4),
                )
            ]
        ).instantiate(ctx)
        assert bodies.get_states().shape == (0,)
    finally:
        env.disconnect()


def test_boring_bodies_state_update_match_golden():
    """The 2.0 state_update reproduces the captured golden body velocities."""
    assert_matches_golden(
        "comp_boring_bodies_state", rollout_boring_bodies_state_update()
    )


def test_motors_match_golden():
    """2.0 motors (noise zeroed) bit-match their captured golden forces/states.

    Motor noise is zeroed so the comparison is deterministic and exact; the quadx
    motors are driven with a fixed seeded pwm sequence and their applied
    forces/torques and throttle states must equal the captured golden, via the
    shared :func:`rollout_motors`.
    """
    assert_matches_golden("comp_motors", rollout_motors())
