"""Spawns three drones at different positions and different control looprates.

Every drone's spawn pose lives on its own config, so a fleet is just a list of
configs. ``QUADX_CF2X.with_pose(...)`` returns a copy at a new position, and
``model_copy`` lets each copy run its own ``control_hz`` — the aviary checks that
all looprates form common multiples of each other.
"""

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X

# three drones, side by side, each with its own control looprate
drones = [
    QUADX_CF2X.with_pose(start_pos=(-1.0, 0.0, 1.0)).model_copy(
        update={"control_hz": 60}
    ),
    QUADX_CF2X.with_pose(start_pos=(0.0, 0.0, 1.0)).model_copy(
        update={"control_hz": 120}
    ),
    QUADX_CF2X.with_pose(start_pos=(1.0, 0.0, 1.0)).model_copy(
        update={"control_hz": 240}
    ),
]

# environment setup
env = AviaryConfig(drones=drones, render=False).instantiate()

# set every drone to position control (mode 7)
env.set_mode(7)

# simulate for 1000 steps (1000/120 ~= 8 seconds)
for i in range(1000):
    env.step()

env.disconnect()
