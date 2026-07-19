"""Tests the ported aerodynamic drone components.

Covers motors, lifting surfaces, and boring bodies:

- config round-trip (``model_dump`` -> ``ComponentConfig.resolve``), stable
  hashing, and auto-derived variant names;
- pydantic validation that replaced 1.0's construction-time asserts and
  warnings (positive ``tau``, orthogonal lift/forward units, silent
  :data:`~PyFlyt.base.UnitVec3` normalization, nonempty spec lists,
  nonnegative drag terms);
- bitwise numerical equivalence against the live PyFlyt 1.0 components: a
  headless :class:`~PyFlyt.core.Aviary` is spun up, its 1.0 components mirrored
  into 2.0 configs by reading the live objects' attributes, and both are driven
  with identical seeded command sequences while their applied forces/torques
  and states are compared.

The 2.0 component configs are not exported from the package root, so they are
imported by module path.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from PyFlyt.core import Aviary
from PyFlyt.core.components.base import ComponentConfig, DroneContext
from PyFlyt.core.components.boring_bodies import (
    BoringBodies,
    BoringBodiesConfig,
    BoringBodySpec,
)
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfaces,
    LiftingSurfacesConfig,
    LiftingSurfaceSpec,
)
from PyFlyt.core.components.motors import RotorsConfig, RotorSpec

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
    params = dict(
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
    return LiftingSurfaceSpec(**params)


def _record_forces(env: Aviary) -> list[tuple[str, int, np.ndarray]]:
    """Monkeypatches force/torque application on `env` to record calls.

    Both the 1.0 and 2.0 components apply forces through the same physics
    client, so patching it lets each component's applied forces be captured
    without perturbing the simulation.

    Args:
        env (Aviary): the physics client to patch.

    Returns:
        list[tuple[str, int, np.ndarray]]: the mutable record list, filled with
            ``("F"|"T", link_id, vector)`` entries as forces are applied.
    """
    records: list[tuple[str, int, np.ndarray]] = []

    def _force(uav_id, link, force, position, frame):  # noqa: ANN001
        records.append(("F", int(link), np.asarray(force, dtype=float).copy()))

    def _torque(uav_id, link, torque, frame):  # noqa: ANN001
        records.append(("T", int(link), np.asarray(torque, dtype=float).copy()))

    env.applyExternalForce = _force  # pyright: ignore[reportAttributeAccessIssue]
    env.applyExternalTorque = _torque  # pyright: ignore[reportAttributeAccessIssue]
    return records


def _make_ctx(env: Aviary, drone) -> DroneContext:  # noqa: ANN001
    """Builds a DroneContext bound to a drone in a live Aviary.

    Args:
        env (Aviary): the running simulation / physics client.
        drone: the 1.0 drone whose body the new component attaches to.

    Returns:
        DroneContext: the runtime context for the mirrored 2.0 component.
    """
    return DroneContext(
        p=env,
        uav_id=drone.Id,
        physics_period=drone.physics_period,
        np_random=np.random.default_rng(0),
    )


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
    params = dict(link_id=4, drag_coefs=(1.0, 1.0, 1.0), normal_areas=(1.0, 1.0, 1.0))
    params[field] = (-1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        BoringBodySpec(**params)


# ===========================================================================
# 3. numerical equivalence vs PyFlyt 1.0
# ===========================================================================


def test_lifting_surfaces_match_1p0():
    """2.0 lifting surfaces bit-match the 1.0 fixedwing surfaces.

    Mirrors every live 1.0 surface into a 2.0 spec (converting the in-place
    radian angle attributes back to degrees), then drives both with identical
    seeded local velocities and actuation commands and asserts the applied
    forces/torques and actuation states are exactly equal.
    """
    env = Aviary(
        start_pos=np.array([[0.0, 0.0, 1.0]]),
        start_orn=np.zeros((1, 3)),
        drone_type="fixedwing",
        render=False,
    )
    try:
        drone: Any = env.drones[0]
        old = drone.lifting_surfaces

        specs = [
            LiftingSurfaceSpec(
                link_id=int(s.surface_id),
                lifting_unit=tuple(float(x) for x in s.lift_unit),
                forward_unit=tuple(float(x) for x in s.drag_unit),
                Cl_alpha_2D=float(s.Cl_alpha_2D),
                chord=float(s.chord),
                span=float(s.span),
                flap_to_chord=float(s.flap_to_chord),
                eta=float(s.eta),
                alpha_0_base=float(np.rad2deg(s.alpha_0_base)),
                alpha_stall_P_base=float(np.rad2deg(s.alpha_stall_P_base)),
                alpha_stall_N_base=float(np.rad2deg(s.alpha_stall_N_base)),
                Cd_0=float(s.Cd_0),
                deflection_limit=float(s.deflection_limit),
                tau=float(s.cmd_tau),
            )
            for s in old.surfaces
        ]
        cfg = LiftingSurfacesConfig(surfaces=specs)
        new = cfg.instantiate(_make_ctx(env, drone))
        assert isinstance(new, LiftingSurfaces)

        old.reset()
        new.reset()

        rng = np.random.default_rng(123)
        n = len(old.surfaces)
        records = _record_forces(env)

        for _ in range(60):
            vel = rng.uniform(-30.0, 30.0, size=(n, 3))
            for os, v in zip(old.surfaces, vel):
                os.local_surface_velocity = v
            for ns, v in zip(new.surfaces, vel):
                ns.local_surface_velocity = v

            cmd = rng.uniform(-1.0, 1.0, size=(n,))

            records.clear()
            old.physics_update(cmd)
            old_rec = list(records)

            records.clear()
            new.physics_update(cmd)
            new_rec = list(records)

            assert len(old_rec) == len(new_rec) == 2 * n
            for (o_kind, o_link, o_vec), (n_kind, n_link, n_vec) in zip(
                old_rec, new_rec
            ):
                assert o_kind == n_kind
                assert o_link == n_link
                np.testing.assert_array_equal(o_vec, n_vec)

            np.testing.assert_array_equal(old.get_states(), new.get_states())
    finally:
        env.disconnect()


def test_lifting_surfaces_state_update_match_1p0():
    """The 2.0 state_update reproduces the 1.0 local surface velocities."""
    env = Aviary(
        start_pos=np.array([[0.0, 0.0, 1.0]]),
        start_orn=np.zeros((1, 3)),
        drone_type="fixedwing",
        render=False,
    )
    try:
        drone: Any = env.drones[0]
        old = drone.lifting_surfaces
        specs = [
            LiftingSurfaceSpec(
                link_id=int(s.surface_id),
                lifting_unit=tuple(float(x) for x in s.lift_unit),
                forward_unit=tuple(float(x) for x in s.drag_unit),
                Cl_alpha_2D=float(s.Cl_alpha_2D),
                chord=float(s.chord),
                span=float(s.span),
                flap_to_chord=float(s.flap_to_chord),
                eta=float(s.eta),
                alpha_0_base=float(np.rad2deg(s.alpha_0_base)),
                alpha_stall_P_base=float(np.rad2deg(s.alpha_stall_P_base)),
                alpha_stall_N_base=float(np.rad2deg(s.alpha_stall_N_base)),
                Cd_0=float(s.Cd_0),
                deflection_limit=float(s.deflection_limit),
                tau=float(s.cmd_tau),
            )
            for s in old.surfaces
        ]
        new = LiftingSurfacesConfig(surfaces=specs).instantiate(_make_ctx(env, drone))

        # give the body a velocity so the surfaces see a nonzero freestream
        env.resetBaseVelocity(drone.Id, [12.0, 3.0, -4.0], [0.2, -0.1, 0.05])

        orn = env.getBasePositionAndOrientation(drone.Id)[1]
        rotation = np.array(env.getMatrixFromQuaternion(orn)).reshape(3, 3).T

        old.state_update(rotation)
        new.state_update(rotation)

        for os, ns in zip(old.surfaces, new.surfaces):
            np.testing.assert_array_equal(
                os.local_surface_velocity, ns.local_surface_velocity
            )
    finally:
        env.disconnect()


def test_boring_bodies_match_1p0():
    """2.0 boring bodies bit-match the 1.0 quadx body drag forces."""
    env = Aviary(
        start_pos=np.array([[0.0, 0.0, 1.0]]),
        start_orn=np.zeros((1, 3)),
        drone_type="quadx",
        render=False,
    )
    try:
        drone: Any = env.drones[0]
        old = drone.body

        # 1.0 keeps only drag_consts = 0.5 * 1.225 * drag_coefs * normal_areas;
        # recover a coef/area split (area == 1) that reproduces it exactly.
        half_rho = 0.5 * 1.225
        specs = [
            BoringBodySpec(
                link_id=int(link_id),
                drag_coefs=tuple(float(c / half_rho) for c in old.drag_consts[i]),
                normal_areas=(1.0, 1.0, 1.0),
            )
            for i, link_id in enumerate(old.body_ids)
        ]
        cfg = BoringBodiesConfig(bodies=specs)
        new = cfg.instantiate(_make_ctx(env, drone))
        assert isinstance(new, BoringBodies)
        np.testing.assert_array_equal(new.drag_consts, old.drag_consts)

        old.reset()
        new.reset()

        rng = np.random.default_rng(7)
        n = len(old.body_ids)
        records = _record_forces(env)

        for _ in range(60):
            vel = rng.uniform(-20.0, 20.0, size=(n, 3))
            old.local_body_velocities = vel.copy()
            new.local_body_velocities = vel.copy()

            records.clear()
            old.physics_update()
            old_rec = list(records)

            records.clear()
            new.physics_update()
            new_rec = list(records)

            assert len(old_rec) == len(new_rec) == n
            for (o_kind, o_link, o_vec), (n_kind, n_link, n_vec) in zip(
                old_rec, new_rec
            ):
                assert o_kind == n_kind == "F"
                assert o_link == n_link
                np.testing.assert_array_equal(o_vec, n_vec)

        # 1.0 raised on get_states; 2.0 returns an empty array instead.
        with pytest.raises(NotImplementedError):
            old.get_states()
        assert new.get_states().shape == (0,)
    finally:
        env.disconnect()


def test_boring_bodies_state_update_match_1p0():
    """The 2.0 state_update reproduces the 1.0 local body velocities."""
    env = Aviary(
        start_pos=np.array([[0.0, 0.0, 1.0]]),
        start_orn=np.zeros((1, 3)),
        drone_type="quadx",
        render=False,
    )
    try:
        drone: Any = env.drones[0]
        old = drone.body
        half_rho = 0.5 * 1.225
        specs = [
            BoringBodySpec(
                link_id=int(link_id),
                drag_coefs=tuple(float(c / half_rho) for c in old.drag_consts[i]),
                normal_areas=(1.0, 1.0, 1.0),
            )
            for i, link_id in enumerate(old.body_ids)
        ]
        new = BoringBodiesConfig(bodies=specs).instantiate(_make_ctx(env, drone))

        env.resetBaseVelocity(drone.Id, [6.0, -2.0, 1.5], [0.1, 0.2, -0.3])
        orn = env.getBasePositionAndOrientation(drone.Id)[1]
        rotation = np.array(env.getMatrixFromQuaternion(orn)).reshape(3, 3).T

        old.state_update(rotation)
        new.state_update(rotation)

        np.testing.assert_array_equal(
            old.local_body_velocities, new.local_body_velocities
        )
    finally:
        env.disconnect()


def test_motors_match_1p0():
    """2.0 motors bit-match the 1.0 quadx motors with noise zeroed.

    Motor noise is the only stochastic term; zeroing it on both components (as
    already agreed for the once-verified motor port) makes the comparison
    deterministic and exact regardless of RNG interleaving.
    """
    env = Aviary(
        start_pos=np.array([[0.0, 0.0, 1.0]]),
        start_orn=np.zeros((1, 3)),
        drone_type="quadx",
        render=False,
    )
    try:
        drone: Any = env.drones[0]
        old = drone.motors

        # zero the noise on the 1.0 motors so the comparison is deterministic
        old.noise_ratio = np.zeros_like(old.noise_ratio)

        specs = [
            RotorSpec(
                link_id=int(old.motor_ids[i]),
                thrust_coef=float(old.thrust_coef[i, 0]),
                torque_coef=float(old.torque_coef[i, 0]),
                max_rpm=float(old.max_rpm[i]),
                tau=float(old.tau[i]),
                noise_ratio=0.0,
                thrust_unit=tuple(float(x) for x in old.thrust_unit[i, :, 0]),
            )
            for i in range(old.num_motors)
        ]
        new = RotorsConfig(rotors=specs).instantiate(_make_ctx(env, drone))

        old.reset()
        new.reset()

        rng = np.random.default_rng(99)
        n = old.num_motors
        records = _record_forces(env)

        for _ in range(60):
            pwm = rng.uniform(0.05, 1.0, size=(n,))

            records.clear()
            old.physics_update(pwm.copy())
            old_rec = list(records)

            records.clear()
            new.physics_update(pwm.copy())
            new_rec = list(records)

            assert len(old_rec) == len(new_rec) == 2 * n
            for (o_kind, o_link, o_vec), (n_kind, n_link, n_vec) in zip(
                old_rec, new_rec
            ):
                assert o_kind == n_kind
                assert o_link == n_link
                np.testing.assert_array_equal(o_vec, n_vec)

            np.testing.assert_array_equal(old.get_states(), new.get_states())
    finally:
        env.disconnect()
