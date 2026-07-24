"""Implements a custom, stateful wind model as a config.

For a reusable, serializable wind field, make it part of the config tree: a
``WindFieldConfig`` (its data/parameters) paired with a ``WindField`` subclass
(the live model). Passing the config as ``AviaryConfig(..., wind=...)`` lets the
aviary instantiate it with the simulation's random generator, so the field can
be stochastic. Here an exponential-with-height updraft is perturbed by noise.
"""

from __future__ import annotations

import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.wind import WindField, WindFieldConfig


class MyWindFieldConfig(WindFieldConfig):
    """Config (data) for the custom wind field.

    Attributes:
        strength (float): scales the exponential updraft.
    """

    strength: float = 1.0

    def instantiate(self, np_random: np.random.Generator) -> MyWindField:
        """Instantiates the live wind field.

        Args:
            np_random (np.random.Generator): the simulation's random generator.

        Returns:
            MyWindField: the live wind field.
        """
        return MyWindField(self, np_random)


class MyWindField(WindField):
    """A stateful, stochastic wind model."""

    def __call__(self, time: float, position: np.ndarray) -> np.ndarray:
        """Computes the local wind velocity at each queried position.

        Args:
            time (float): time
            position (np.ndarray): position as an (n, 3) array

        Returns:
            np.ndarray: (n, 3) array of local wind velocities.
        """
        assert isinstance(self.config, MyWindFieldConfig)
        wind = np.zeros_like(position)
        wind[:, -1] = np.exp(position[:, -1]) * self.config.strength
        wind += self.np_random.standard_normal(wind.shape)
        return wind


# environment setup, passing the wind config straight into the aviary config
env = AviaryConfig(
    drones=[QUADX_CF2X],
    render=False,
    wind=MyWindFieldConfig(strength=1.2),
).instantiate()

# set to position control (mode 7)
env.set_mode(7)

# simulate for 1000 steps (1000/120 ~= 8 seconds)
for i in range(1000):
    env.step()

env.disconnect()
