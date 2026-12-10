"""Convenience functions to load an obj into the simulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyFlyt.base.types import VectorLike

if TYPE_CHECKING:
    from PyFlyt.core.simulation import Aviary


def loadOBJ(
    env: Aviary,
    fileName: str = "null",
    visualId: int = -1,
    collisionId: int = -1,
    baseMass: float = 0.0,
    meshScale: VectorLike = (1.0, 1.0, 1.0),
    basePosition: VectorLike = (0.0, 0.0, 0.0),
    baseOrientation: VectorLike = (0.0, 0.0, 0.0),
) -> int:
    """Loads an object into the environment.

    Args:
        env (Aviary): the simulation to load the object into.
        fileName (str): path of the obj file; only read when ``visualId`` is
            not given.
        visualId (int): id of a visual shape from :func:`obj_visual`; -1 loads
            one from ``fileName``.
        collisionId (int): id of a collision shape from :func:`obj_collision`;
            -1 for no collision shape.
        baseMass (float): mass of the body; 0 makes it static.
        meshScale (VectorLike): (3,) scale of the mesh; only used when ``visualId``
            is not given.
        basePosition (VectorLike): (3,) spawn position.
        baseOrientation (VectorLike): spawn orientation, either (3,) Euler angles
            or a (4,) quaternion.

    Returns:
        int: the PyBullet body id of the loaded object.
    """
    if len(baseOrientation) == 3:
        baseOrientation = env.client.getQuaternionFromEuler(baseOrientation)

    if visualId == -1:
        visualId = obj_visual(env, fileName, meshScale)

    body_id: int = env.client.createMultiBody(
        baseMass=baseMass,
        baseVisualShapeIndex=int(visualId),
        baseCollisionShapeIndex=int(collisionId),
        basePosition=basePosition,
        baseOrientation=baseOrientation,
    )

    env.register_all_new_bodies()

    return body_id


def obj_visual(
    env: Aviary,
    fileName: str,
    meshScale: VectorLike = (1.0, 1.0, 1.0),
) -> int:
    """Loads an object visual model.

    Args:
        env (Aviary): the simulation to load the shape into.
        fileName (str): path of the obj file.
        meshScale (VectorLike): (3,) scale of the mesh.

    Returns:
        int: the PyBullet visual shape id.
    """
    visual_id: int = env.client.createVisualShape(
        shapeType=env.client.GEOM_MESH,
        fileName=fileName,
        rgbaColor=[1, 1, 1, 1],
        specularColor=[0.0, 0.0, 0.0],
        meshScale=meshScale,
    )
    return visual_id


def obj_collision(
    env: Aviary,
    fileName: str,
    meshScale: VectorLike = (1.0, 1.0, 1.0),
    concave: bool = False,
) -> int:
    """Loads an object collision model.

    Args:
        env (Aviary): the simulation to load the shape into.
        fileName (str): path of the obj file.
        meshScale (VectorLike): (3,) scale of the mesh.
        concave (bool): whether the object should use a concave trimesh; do
            not use this for dynamic/moving objects.

    Returns:
        int: the PyBullet collision shape id.
    """
    collision_id: int
    if concave:
        collision_id = env.client.createCollisionShape(
            shapeType=env.client.GEOM_MESH,
            fileName=fileName,
            meshScale=meshScale,
            flags=env.client.GEOM_FORCE_CONCAVE_TRIMESH,
        )
    else:
        collision_id = env.client.createCollisionShape(
            shapeType=env.client.GEOM_MESH, fileName=fileName, meshScale=meshScale
        )
    return collision_id
