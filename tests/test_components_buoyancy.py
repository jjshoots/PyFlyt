"""Unit tests for the :class:`~PyFlyt.core.components.buoyancy.Buoyancy` component.

Buoyancy is the one genuinely new physics primitive the airship needs: each
buoyant body feels a constant world-vertical force equal to the weight of the
fluid it displaces (Archimedes' principle, ``F = fluid_density * volume *
gravity``), applied at the body's centre of buoyancy in the world frame.

These tests drive the component directly (outside any vehicle mixer) against a
live spawned body, recording the forces it applies to the physics client, and
cover: the force magnitude/direction and application frame, the precomputed
per-body force array, the ``fluid_density = 0`` disable path, the base-link
(``link_id = -1``) code path, the empty state / no-op reset protocol, and the
``min_length`` config guard.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from PyFlyt.core.components.base import DroneContext
from PyFlyt.core.components.buoyancy import Buoyancy, BuoyancyConfig, BuoyancySpec
from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.presets import AIRSHIP_DEFAULT

SEED = 42


def _spawn_env():
    """Spawns a headless single-airship aviary for binding a live body.

    Returns:
        Aviary: the running 2.0 simulation with one airship spawned.
    """
    return AviaryConfig(
        drones=[AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 5.0))]
    ).instantiate(np_random=np.random.default_rng(SEED))


def _ctx(env, uav_id: int) -> DroneContext:
    """Builds a DroneContext bound to a live body, as ``_component_ctx`` does.

    Args:
        env (Aviary): the running aviary / physics client.
        uav_id (int): the spawned vehicle's body id.

    Returns:
        DroneContext: a runtime context for a standalone component.
    """
    return DroneContext(
        p=env,
        uav_id=uav_id,
        physics_period=1.0 / env.physics_hz,
        np_random=np.random.default_rng(0),
    )


def _record_forces(env) -> list[tuple[int, np.ndarray, np.ndarray, Any]]:
    """Monkeypatches ``applyExternalForce`` on ``env`` to record every call.

    Args:
        env (Aviary): the physics client whose force application is recorded.

    Returns:
        list: the mutable record list, filled with
            ``(link, force, position, frame)`` entries as forces are applied.
    """
    records: list = []

    def _force(uav_id, link, force, position, frame):  # noqa: ANN001, ANN202
        records.append(
            (
                int(link),
                np.asarray(force, dtype=float).copy(),
                np.asarray(position, dtype=float).copy(),
                frame,
            )
        )

    env.applyExternalForce = _force  # pyright: ignore[reportAttributeAccessIssue]
    return records


def test_buoyancy_force_magnitude_and_direction():
    """A single body applies one world-frame force of ``rho * V * g`` along +Z.

    A one-body buoyancy config on the envelope link must, on ``physics_update``,
    apply exactly one force, on link 0, in the world frame, with zero horizontal
    components and a vertical magnitude equal to
    ``1.225 * 1.885 * 9.81`` newtons.
    """
    env = _spawn_env()
    try:
        drone: Any = env.drones[0]
        volume = 1.885
        buoyancy = BuoyancyConfig(
            bodies=[BuoyancySpec(link_id=0, volume=volume)]
        ).instantiate(_ctx(env, drone.Id))

        records = _record_forces(env)
        buoyancy.physics_update()

        assert len(records) == 1
        link, force, _, frame = records[0]
        assert link == 0
        assert frame == env.WORLD_FRAME

        expected = 1.225 * volume * 9.81
        assert force[0] == 0.0
        assert force[1] == 0.0
        np.testing.assert_allclose(force[2], expected, rtol=1e-9)
    finally:
        env.disconnect()


def test_buoyancy_precomputed_forces_array():
    """The precomputed ``forces`` array is ``rho * V * g`` elementwise.

    For a two-body config with different volumes, the component's cached
    ``forces`` must equal ``fluid_density * volume * gravity`` per body.
    """
    env = _spawn_env()
    try:
        drone: Any = env.drones[0]
        fluid_density = 1.225
        gravity = 9.81
        volumes = [1.885, 0.5]
        config = BuoyancyConfig(
            bodies=[BuoyancySpec(link_id=0, volume=v) for v in volumes],
            fluid_density=fluid_density,
            gravity=gravity,
        )
        buoyancy = Buoyancy(config, _ctx(env, drone.Id))

        expected = fluid_density * np.array(volumes) * gravity
        np.testing.assert_allclose(buoyancy.forces, expected, rtol=1e-12)
    finally:
        env.disconnect()


def test_buoyancy_zero_density_gives_zero_force():
    """A zero fluid density disables buoyancy (the applied force is zero).

    With ``fluid_density = 0`` the displaced-fluid weight vanishes, so the one
    recorded force must be identically zero.
    """
    env = _spawn_env()
    try:
        drone: Any = env.drones[0]
        buoyancy = BuoyancyConfig(
            bodies=[BuoyancySpec(link_id=0, volume=1.885)],
            fluid_density=0.0,
        ).instantiate(_ctx(env, drone.Id))

        records = _record_forces(env)
        buoyancy.physics_update()

        assert len(records) == 1
        _, force, _, _ = records[0]
        np.testing.assert_array_equal(force, np.zeros(3))
    finally:
        env.disconnect()


def test_buoyancy_base_link_path():
    """``link_id = -1`` resolves the base pose and applies its force on link -1.

    The base-link branch uses ``getBasePositionAndOrientation`` instead of
    ``getLinkState``; it must still apply exactly one force, on link -1, with the
    correct ``rho * V * g`` vertical magnitude.
    """
    env = _spawn_env()
    try:
        drone: Any = env.drones[0]
        volume = 1.885
        buoyancy = BuoyancyConfig(
            bodies=[BuoyancySpec(link_id=-1, volume=volume)]
        ).instantiate(_ctx(env, drone.Id))

        records = _record_forces(env)
        buoyancy.physics_update()

        assert len(records) == 1
        link, force, _, frame = records[0]
        assert link == -1
        assert frame == env.WORLD_FRAME
        np.testing.assert_allclose(force[2], 1.225 * volume * 9.81, rtol=1e-9)
    finally:
        env.disconnect()


def test_buoyancy_states_and_reset():
    """``get_states`` returns an empty ``(0,)`` array and ``reset`` is a no-op.

    Buoyant bodies carry no actuation state, so the state vector is empty and
    ``reset`` must run without error.
    """
    env = _spawn_env()
    try:
        drone: Any = env.drones[0]
        buoyancy = BuoyancyConfig(
            bodies=[BuoyancySpec(link_id=0, volume=1.885)]
        ).instantiate(_ctx(env, drone.Id))

        states = buoyancy.get_states()
        assert states.shape == (0,)
        buoyancy.reset()  # must not raise
    finally:
        env.disconnect()


def test_buoyancy_config_requires_at_least_one_body():
    """An empty ``bodies`` list is rejected by the ``min_length`` guard.

    ``BuoyancyConfig.bodies`` carries ``Field(min_length=1)``, so constructing it
    with no bodies must raise a validation error.
    """
    with pytest.raises((ValueError,)):
        BuoyancyConfig(bodies=[])
