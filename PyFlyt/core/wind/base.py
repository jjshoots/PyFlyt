"""Wind fields as configs.

A wind field maps (time, positions) to local wind velocities. 2.0 wind fields
are members of the :class:`WindFieldConfig` variant family; the built-in
members live in :mod:`PyFlyt.core.wind.models`.

An ad-hoc callable (:data:`WindFunction`) can still be registered at runtime
via ``Aviary.register_wind_field_function``. That is an escape hatch: the
callable is not part of the config tree, so it is neither serialized nor
covered by ``AviaryConfig.hash``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from PyFlyt.base import ClassConfig, ClassInstance
from PyFlyt.base.types import FloatArray

WindFunction = Callable[[float, FloatArray], FloatArray]
"""A wind model: ``(time, (n, 3) positions) -> (n, 3) wind velocities``.

Every live wind field (a :class:`WindField`, a :class:`WindFieldClass`, or a
plain function) has this call signature.
"""


def validate_wind_function(wind_field: WindFunction) -> None:
    """Probes a wind model once and checks the shape and dtype of its output.

    Args:
        wind_field (WindFunction): the wind model to validate.

    Raises:
        TypeError: if the model does not return a floating point ``np.ndarray``.
        ValueError: if the returned array is not of shape ``(n, 3)``.
    """
    test_velocity = wind_field(0.0, np.array([[0.0, 0.0, 1.0]] * 5))
    if not isinstance(test_velocity, np.ndarray):
        raise TypeError(
            f"Returned wind velocity must be a np.ndarray, got {type(test_velocity)}."
        )
    if not np.issubdtype(test_velocity.dtype, np.floating):
        raise TypeError(
            f"Returned wind velocity must be type float, got {test_velocity.dtype}."
        )
    if test_velocity.shape != (5, 3):
        raise ValueError(
            f"Returned wind velocity must be array of shape (n, 3), got "
            f"{test_velocity.shape}."
        )


class WindFieldClass(ABC):
    """Basic wind-field class for implementing custom wind models.

    Subclass this (or register a plain callable via
    ``Aviary.register_wind_field_function``) to add wind outside the config
    tree. ``__call__`` maps a time and an (n, 3) array of positions to an
    (n, 3) array of local wind velocities.
    """

    def __init__(self, np_random: np.random.Generator) -> None:
        """Initializes the wind field.

        Args:
            np_random (np.random.Generator): the simulation's generator, e.g.
                ``aviary.np_random``.
        """
        self.np_random = np_random

    @abstractmethod
    def __call__(self, time: float, position: FloatArray) -> FloatArray:
        """Returns the local wind velocity at each queried position.

        Args:
            time (float): simulation elapsed time in seconds.
            position (FloatArray): (n, 3) array of query positions.

        Returns:
            FloatArray: (n, 3) array of local wind velocities.
        """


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
    def __call__(self, time: float, position: FloatArray) -> FloatArray:
        """Computes the local wind velocity at each queried position.

        Args:
            time (float): simulation elapsed time in seconds.
            position (FloatArray): (n, 3) array of query positions.

        Returns:
            FloatArray: (n, 3) array of local wind velocities.
        """
        raise NotImplementedError
