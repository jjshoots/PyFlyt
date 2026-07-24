"""Spawn a single drone on x=0, y=0, z=1, with 0 rpy.

The 2.0 API is config-driven: an ``AviaryConfig`` fully describes a simulation,
and ``.instantiate()`` brings it to life. The default ``QUADX_CF2X`` preset
already spawns at ``(0, 0, 1)`` with zero orientation, so a single-drone sim is
one config with one drone in it.
"""

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X

# render=False keeps this runnable headless; flip to True to watch it fly
env = AviaryConfig(drones=[QUADX_CF2X], render=False).instantiate()

# set to position control (mode 7: x, y, yaw, height)
env.set_mode(7)

# simulate for 1000 steps (1000/120 ~= 8 seconds)
for i in range(1000):
    env.step()

# read the final state: a (4, 3) array of [ang_vel, ang_pos, lin_vel, lin_pos]
print("Final linear position:", env.state(0)[-1])

env.disconnect()
