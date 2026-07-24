"""Spawn three different types of drones at once, then read all their states.

A fleet config can mix vehicle variants freely: a quadx, a fixedwing, and a
rocket in one ``drones`` list. Each type keeps its own flight modes, so
``set_mode`` takes one mode per drone. ``all_states`` / ``all_aux_states``
return every vehicle's state regardless of type.
"""

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X, ROCKET_DEFAULT

# a heterogeneous fleet, each vehicle at its own spawn pose
drones = [
    QUADX_CF2X.with_pose(start_pos=(0.0, 5.0, 5.0)),
    FIXEDWING_DEFAULT.with_pose(start_pos=(3.0, 3.0, 1.0)),
    ROCKET_DEFAULT.with_pose(start_pos=(5.0, 0.0, 1.0)),
]

# environment setup
env = AviaryConfig(drones=drones, render=False).instantiate()

# quadx to position control (mode 7); fixedwing and rocket left in their mode 0
env.set_mode([7, 0, 0])

# simulate for 1000 steps (1000/120 ~= 8 seconds)
for i in range(1000):
    states = env.all_states
    aux_states = env.all_aux_states
    env.step()

env.disconnect()
