"""Implements a simple time-invariant, stateless wind model.

The quickest way to add wind is a plain callable registered at runtime via
``Aviary.register_wind_field_function``: given a time and an (n, 3) array of
positions, it returns an (n, 3) array of local wind velocities. Here an updraft
grows with the logarithm of height.
"""

import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X


# define the wind field
def simple_wind(time: float, position: np.ndarray):
    """Defines a simple wind updraft model.

    Args:
        time (float): time
        position (np.ndarray): position as an (n, 3) array

    """
    # the xy velocities are 0...
    wind = np.zeros_like(position)

    # and the vertical velocity depends on the logarithm of height
    wind[:, -1] = np.log(position[:, -1])

    return wind


# environment setup, then attach the wind field
env = AviaryConfig(drones=[QUADX_CF2X], render=False).instantiate()
env.register_wind_field_function(simple_wind)

# set to position control (mode 7)
env.set_mode(7)

# simulate for 1000 steps (1000/120 ~= 8 seconds)
for i in range(1000):
    env.step()

env.disconnect()
