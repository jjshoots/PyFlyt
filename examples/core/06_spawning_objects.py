"""Spawn a duck object above the drone.

Arbitrary pybullet bodies still drop straight into a 2.0 sim: the same
``obj_visual`` / ``obj_collision`` / ``loadOBJ`` helpers work, and the aviary
delegates raw pybullet calls (``aviary.client`` is the explicit handle). After
adding bodies, ``register_all_new_bodies`` refreshes the collision bookkeeping.
"""

from PyFlyt.core import AviaryConfig, loadOBJ, obj_collision, obj_visual
from PyFlyt.core.vehicles import QUADX_CF2X

# environment setup
env = AviaryConfig(drones=[QUADX_CF2X], render=False).instantiate()

# set to position control (mode 7: x, y, yaw, height)
env.set_mode(7)

# load the visual and collision entities and spawn the duck above the drone
visualId = obj_visual(env, "duck.obj")
collisionId = obj_collision(env, "duck.obj")
loadOBJ(
    env,
    visualId=visualId,
    collisionId=collisionId,
    baseMass=1.0,
    basePosition=[0.0, 0.0, 10.0],
)

# register all new bodies so collisions with the duck are tracked
env.register_all_new_bodies()

# simulate for 1000 steps (1000/120 ~= 8 seconds)
for i in range(1000):
    env.step()

env.disconnect()
