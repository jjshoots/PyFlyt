"""Tests the static obstacles of :class:`~PyFlyt.core.simulation.AviaryConfig`.

Covers:

- ``ObstacleSpec`` validation: the half extents must fit the shape;
- the JSON round trip of an ``AviaryConfig`` with obstacles;
- the spawn order: obstacles come after the drones, so drone body ids do not
  move, and an aviary with no obstacles spawns no extra body;
- obstacles are static, tracked for contact, respawned on reset, and have
  their configured size;
- a Gymnasium env has no obstacles by default.
"""

from __future__ import annotations

import numpy as np
import pydantic
import pytest

from PyFlyt.core import Aviary, AviaryConfig, ObstacleSpec
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

SEED = 42

_OBSTACLES = (
    ObstacleSpec(shape="box", position=(3.0, 0.0, 0.5)),
    ObstacleSpec(
        shape="cylinder",
        position=(0.0, 3.0, 1.5),
        half_extents=(0.2, 0.2, 1.5),
        rgba=(0.2, 0.6, 0.2, 1.0),
    ),
    ObstacleSpec(
        shape="sphere",
        position=(-3.0, 0.0, 2.0),
        orientation=(0.1, 0.2, 0.3),
        half_extents=(0.4, 0.4, 0.4),
    ),
)


def _make_env(obstacles: tuple[ObstacleSpec, ...] = _OBSTACLES) -> Aviary:
    """Spawns a headless single-drone aviary among ``obstacles``.

    Args:
        obstacles (tuple[ObstacleSpec, ...]): the static obstacles.

    Returns:
        Aviary: the running simulation.
    """
    return AviaryConfig(drones=[QUADX_CF2X], obstacles=obstacles).instantiate(
        np_random=np.random.default_rng(SEED)
    )


def _poses(env: Aviary) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    """The base position and orientation of every obstacle.

    Args:
        env (Aviary): the running simulation.

    Returns:
        list[tuple[tuple[float, ...], tuple[float, ...]]]: one pose per obstacle.
    """
    return [env.client.getBasePositionAndOrientation(i) for i in env.obstacle_ids]


# ===========================================================================
# 1. validation and round trip
# ===========================================================================


def test_obstacle_spec_rejects_a_cylinder_with_unequal_radii():
    """A cylinder's x and y half extents are its radius, so they must match."""
    with pytest.raises(pydantic.ValidationError, match="half_extents"):
        ObstacleSpec(shape="cylinder", position=(0, 0, 0), half_extents=(0.2, 0.3, 1))


def test_obstacle_spec_rejects_a_sphere_with_unequal_extents():
    """A sphere's three half extents are its radius, so they must match."""
    with pytest.raises(pydantic.ValidationError, match="half_extents"):
        ObstacleSpec(shape="sphere", position=(0, 0, 0), half_extents=(0.2, 0.2, 0.3))


@pytest.mark.parametrize("extents", [(0.0, 0.5, 0.5), (0.5, -0.1, 0.5)])
def test_obstacle_spec_rejects_a_non_positive_extent(
    extents: tuple[float, float, float],
):
    """Every half extent must be positive.

    Args:
        extents (tuple[float, float, float]): the half extents.
    """
    with pytest.raises(pydantic.ValidationError, match="half_extents"):
        ObstacleSpec(shape="box", position=(0, 0, 0), half_extents=extents)


def test_obstacle_spec_rejects_an_unknown_shape():
    """The shape is a closed set of strings."""
    with pytest.raises(pydantic.ValidationError, match="shape"):
        ObstacleSpec.model_validate({"shape": "cone", "position": (0, 0, 0)})


def test_aviary_config_with_obstacles_round_trips():
    """An aviary with obstacles survives Python and JSON with the same hash."""
    config = AviaryConfig(drones=[QUADX_CF2X], obstacles=_OBSTACLES)
    for restored in (
        AviaryConfig.model_validate(config.model_dump()),
        AviaryConfig.model_validate_json(config.model_dump_json()),
    ):
        assert restored == config
        assert restored.hash == config.hash
        assert restored.obstacles == _OBSTACLES


def test_aviary_config_without_obstacles_loads_old_data():
    """A dump without the `obstacles` key loads with no obstacles."""
    data = AviaryConfig(drones=[QUADX_CF2X]).model_dump()
    del data["obstacles"]
    assert AviaryConfig.model_validate(data).obstacles == ()


# ===========================================================================
# 2. spawning
# ===========================================================================


def test_obstacles_spawn_after_the_drones():
    """The plane is body 0, the drone body 1, and the obstacles follow."""
    env = _make_env(_OBSTACLES[:2])
    try:
        assert env.planeId == 0
        assert env.drones[0].Id == 1
        assert env.obstacle_ids == [2, 3]
        assert env.contact_array.shape == (4, 4)
    finally:
        env.disconnect()


def test_no_obstacles_adds_no_body():
    """With the default config the world holds only the plane and the drone."""
    env = _make_env(())
    try:
        assert env.obstacle_ids == []
        assert env.client.getNumBodies() == 2
    finally:
        env.disconnect()


def test_obstacles_are_static():
    """Obstacles do not move under gravity or time."""
    env = _make_env()
    try:
        before = _poses(env)
        for _ in range(120):
            env.step()
        after = _poses(env)
        for (pos_a, orn_a), (pos_b, orn_b) in zip(before, after):
            np.testing.assert_array_equal(pos_a, pos_b)
            np.testing.assert_array_equal(orn_a, orn_b)
        for spec, (pos, orn) in zip(_OBSTACLES, before):
            np.testing.assert_allclose(pos, spec.position)
            np.testing.assert_allclose(
                orn, env.client.getQuaternionFromEuler(spec.orientation), atol=1e-12
            )
    finally:
        env.disconnect()


def test_obstacle_contact_is_tracked():
    """A drone that drops onto a box registers a contact with it."""
    box = ObstacleSpec(shape="box", position=(0.0, 0.0, 0.5))
    env = AviaryConfig(
        drones=[QUADX_CF2X.with_pose((0.0, 0.0, 1.1))], obstacles=(box,)
    ).instantiate(np_random=np.random.default_rng(SEED))
    try:
        drone_id, box_id = env.drones[0].Id, env.obstacle_ids[0]
        touched = False
        for _ in range(120):
            env.step()
            touched |= bool(env.contact_array[drone_id, box_id])
        assert touched
    finally:
        env.disconnect()


def test_obstacles_respawn_on_reset():
    """A reset rebuilds the world with the same obstacles at the same poses."""
    env = _make_env()
    try:
        ids, poses = list(env.obstacle_ids), _poses(env)
        env.reset()
        assert env.obstacle_ids == ids
        assert _poses(env) == poses
    finally:
        env.disconnect()


def test_cylinder_has_its_configured_size():
    """A cylinder's bounding box spans its radius and height."""
    radius, half_height = 0.2, 1.5
    cylinder = ObstacleSpec(
        shape="cylinder",
        position=(0.0, 3.0, half_height),
        half_extents=(radius, radius, half_height),
    )
    env = _make_env((cylinder,))
    try:
        low, high = env.client.getAABB(env.obstacle_ids[0])
        size = np.asarray(high) - np.asarray(low)
        np.testing.assert_allclose(
            size, [2 * radius, 2 * radius, 2 * half_height], atol=1e-6
        )
        np.testing.assert_allclose(
            (np.asarray(high) + np.asarray(low)) / 2, cylinder.position, atol=1e-6
        )
    finally:
        env.disconnect()


# ===========================================================================
# 3. envs
# ===========================================================================


def test_base_env_has_no_obstacles_by_default():
    """A Gymnasium env builds an aviary with no obstacles."""
    env = QuadXHoverEnvConfig().instantiate()
    try:
        env.reset(seed=SEED)
        assert env.aviary.config.obstacles == ()
        assert env.aviary.obstacle_ids == []
    finally:
        env.close()
