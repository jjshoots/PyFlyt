"""Fly a custom UAV in the Aviary — no central registration required.

The whole point of the 2.0 vehicle model: a user-defined vehicle is just a
``DroneConfig`` subclass, so importing ``ROCKET_BRICK`` (defined in
``custom_uavs/rocket_brick_v2.py``) is enough to drop it into an ``AviaryConfig``.
There is no ``drone_type_mappings`` and no edit to PyFlyt's internals.
"""

import numpy as np

# importing the config is all it takes — the "rocket_brick" variant auto-registers
from custom_uavs.rocket_brick_v2 import ROCKET_BRICK

from PyFlyt.core import AviaryConfig

# environment setup: the custom vehicle goes straight into the drones list
env = AviaryConfig(drones=[ROCKET_BRICK], render=False).instantiate()

# print out the links and their names in the urdf for debugging
env.drones[0].get_joint_info()

# simulate for 1000 steps (1000/120 ~= 8 seconds)
for i in range(1000):
    env.step()

    # ignite the rocket after ~1 second: setpoint is [ignition, throttle]
    if i > 100:
        env.set_setpoint(0, np.array([1.0, 1.0]))

env.disconnect()
