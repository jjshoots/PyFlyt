"""Wind fields as configs.

A wind field maps (time, positions) to local wind velocities. 2.0 wind fields
are members of the :class:`WindFieldConfig` variant family; ad-hoc callables
can still be registered at runtime via ``Aviary.register_wind_field_function``.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from PyFlyt.base import ClassConfig, ClassInstance

# the 1.0 wind ABC remains the runtime interface contract
from PyFlyt.core.abstractions.base_wind_field import WindFieldClass as WindFieldClass

if TYPE_CHECKING:
    pass


class WindFieldConfig(ClassConfig):
    """Family root for wind field configs."""

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.wind._registry"

    @abstractmethod
    def instantiate(self, np_random: np.random.Generator) -> WindField:
        """Instantiates the live wind field.

        Args:
            np_random (np.random.Generator): the simulation's random generator.

        Returns:
            WindField: the live wind field.
        """
        raise NotImplementedError


class WindField(ClassInstance):
    """A live wind field: callable mapping (time, positions) to velocities."""

    def __init__(self, config: WindFieldConfig, np_random: np.random.Generator) -> None:
        """Stores the config and random generator.

        Args:
            config (WindFieldConfig): the config describing this wind field.
            np_random (np.random.Generator): the simulation's random generator.
        """
        self.config = config
        self.np_random = np_random

    @abstractmethod
    def __call__(self, time: float, position: np.ndarray) -> np.ndarray:
        """Computes the local wind velocity at each queried position.

        Args:
            time (float): simulation elapsed time in seconds.
            position (np.ndarray): (n, 3) array of query positions.

        Returns:
            np.ndarray: (n, 3) array of local wind velocities.
        """
        raise NotImplementedError
