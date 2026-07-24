"""Wind fields as configs.

A wind field maps (time, positions) to local wind velocities. 2.0 wind fields
are members of the :class:`WindFieldConfig` variant family; ad-hoc callables
can still be registered at runtime via ``Aviary.register_wind_field_function``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from PyFlyt.base import ClassConfig, ClassInstance


class WindFieldClass(ABC):
    """Basic wind-field class for implementing custom wind models.

    Subclass this (or register a plain callable via
    ``Aviary.register_wind_field_function``) to add wind. ``__call__`` maps a
    time and an (n, 3) array of positions to an (n, 3) array of local wind
    velocities.
    """

    def __init__(self, np_random: None | np.random.Generator = None) -> None:
        """Initializes the wind field.

        Args:
            np_random (None | np.random.Generator): the simulation's generator.
        """
        self.np_random = np.random.default_rng() if np_random is None else np_random

    @abstractmethod
    def __call__(self, time: float, position: np.ndarray) -> np.ndarray:
        """Returns the local wind velocity at each queried position.

        Args:
            time (float): simulation elapsed time in seconds.
            position (np.ndarray): (n, 3) array of query positions.

        Returns:
            np.ndarray: (n, 3) array of local wind velocities.
        """

    @staticmethod
    def _check_wind_field_validity(wind_field) -> None:
        """Validates a wind field's output shape and dtype.

        Args:
            wind_field: the wind field callable to validate.
        """
        test_velocity = wind_field(0.0, np.array([[0.0, 0.0, 1.0]] * 5))
        assert isinstance(test_velocity, np.ndarray), (
            f"Returned wind velocity must be a np.ndarray, got {type(test_velocity)}."
        )
        assert np.issubdtype(test_velocity.dtype, np.floating), (
            f"Returned wind velocity must be type float, got {test_velocity.dtype}."
        )
        assert test_velocity.shape == (5, 3), (
            f"Returned wind velocity must be array of shape (n, 3), got "
            f"{test_velocity.shape}."
        )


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
