"""Built-in wind fields: constant wind, power-law shear, and a seeded gust.

Each model is a ``<Name>WindConfig`` (pure data, a member of the
:class:`~PyFlyt.core.wind.base.WindFieldConfig` family) paired with the live
:class:`~PyFlyt.core.wind.base.WindField` it instantiates. Pass a config as
``AviaryConfig(..., wind=...)``; it is then part of the simulation's hash.

All velocities are in the ground frame, in metres per second; heights are
ground-frame ``z`` in metres above the ground plane.
"""

from __future__ import annotations

import numpy as np

from PyFlyt.base.types import (
    FloatArray,
    NonNegativeFloat,
    NonNegativeVec3,
    PositiveFloat,
    Vec3,
)
from PyFlyt.core.wind.base import WindField, WindFieldConfig


class ConstantWindConfig(WindFieldConfig):
    """A wind that is the same everywhere and at all times.

    Attributes:
        velocity (Vec3): the wind velocity.
    """

    velocity: Vec3

    def instantiate(self, np_random: np.random.Generator) -> ConstantWind:
        """Instantiates the live wind field.

        Args:
            np_random (np.random.Generator): the simulation's random generator.

        Returns:
            ConstantWind: the live wind field.
        """
        return ConstantWind(self, np_random)


class ConstantWind(WindField):
    """A live constant wind field."""

    def __init__(
        self, config: ConstantWindConfig, np_random: np.random.Generator
    ) -> None:
        """Stacks the configured velocity into an array.

        Args:
            config (ConstantWindConfig): the config describing this wind field.
            np_random (np.random.Generator): the simulation's random generator.
        """
        super().__init__(config, np_random)
        self.config: ConstantWindConfig = config
        self.velocity: FloatArray = np.array(config.velocity, dtype=np.float64)

    def __call__(self, time: float, position: FloatArray) -> FloatArray:
        """Returns the constant velocity at each queried position.

        Args:
            time (float): simulation elapsed time in seconds; unused.
            position (FloatArray): (n, 3) array of query positions.

        Returns:
            FloatArray: (n, 3) array of local wind velocities.
        """
        return np.tile(self.velocity, (position.shape[0], 1))


class PowerLawWindConfig(WindFieldConfig):
    """A wind whose speed grows with height by the power-law shear profile.

    The velocity at height ``z`` is ``reference_velocity * (z /
    reference_height) ** exponent``, with ``z`` floored at zero so the wind
    vanishes at and below the ground.

    Attributes:
        reference_velocity (Vec3): the wind velocity at ``reference_height``.
        reference_height (PositiveFloat): the height at which the wind equals
            ``reference_velocity``.
        exponent (NonNegativeFloat): the shear exponent; 1/7 is the usual
            value for open terrain in neutral conditions, 0 is constant wind.
    """

    reference_velocity: Vec3
    reference_height: PositiveFloat = 10.0
    exponent: NonNegativeFloat = 1.0 / 7.0

    def instantiate(self, np_random: np.random.Generator) -> PowerLawWind:
        """Instantiates the live wind field.

        Args:
            np_random (np.random.Generator): the simulation's random generator.

        Returns:
            PowerLawWind: the live wind field.
        """
        return PowerLawWind(self, np_random)


class PowerLawWind(WindField):
    """A live power-law shear wind field."""

    def __init__(
        self, config: PowerLawWindConfig, np_random: np.random.Generator
    ) -> None:
        """Stacks the configured reference velocity into an array.

        Args:
            config (PowerLawWindConfig): the config describing this wind field.
            np_random (np.random.Generator): the simulation's random generator.
        """
        super().__init__(config, np_random)
        self.config: PowerLawWindConfig = config
        self.reference_velocity: FloatArray = np.array(
            config.reference_velocity, dtype=np.float64
        )

    def __call__(self, time: float, position: FloatArray) -> FloatArray:
        """Returns the sheared velocity at each queried position.

        Args:
            time (float): simulation elapsed time in seconds; unused.
            position (FloatArray): (n, 3) array of query positions.

        Returns:
            FloatArray: (n, 3) array of local wind velocities.
        """
        relative_height = np.maximum(position[:, 2], 0.0) / self.config.reference_height
        scale = relative_height**self.config.exponent
        return scale[:, None] * self.reference_velocity


class GustWindConfig(WindFieldConfig):
    """A mean wind plus a seeded, time-correlated gust.

    The gust is a spatially uniform Ornstein-Uhlenbeck process per axis: zero
    mean, standard deviation ``intensity``, and correlation time
    ``time_constant``. It draws from the generator passed to ``instantiate``,
    so a seeded simulation reproduces the same gusts.

    Attributes:
        intensity (NonNegativeVec3): per-axis standard deviation of the gust, m/s.
        mean_velocity (Vec3): the steady wind velocity the gust fluctuates
            about.
        time_constant (PositiveFloat): correlation time of the gust in seconds.
    """

    intensity: NonNegativeVec3
    mean_velocity: Vec3 = (0.0, 0.0, 0.0)
    time_constant: PositiveFloat = 1.0

    def instantiate(self, np_random: np.random.Generator) -> GustWind:
        """Instantiates the live wind field.

        Args:
            np_random (np.random.Generator): the simulation's random generator.

        Returns:
            GustWind: the live wind field.
        """
        return GustWind(self, np_random)


class GustWind(WindField):
    """A live gust wind field.

    The gust state advances only when queried at a later time than the last
    query, with the exact Ornstein-Uhlenbeck transition for that interval.
    Every query at one time therefore sees the same gust, however many
    components ask.
    """

    def __init__(self, config: GustWindConfig, np_random: np.random.Generator) -> None:
        """Stacks the config into arrays and draws the initial gust.

        Args:
            config (GustWindConfig): the config describing this wind field.
            np_random (np.random.Generator): the simulation's random generator.
        """
        super().__init__(config, np_random)
        self.config: GustWindConfig = config
        self.mean_velocity: FloatArray = np.array(
            config.mean_velocity, dtype=np.float64
        )
        self.intensity: FloatArray = np.array(config.intensity, dtype=np.float64)

        # start from the stationary distribution, so there is no spin-up
        self.gust: FloatArray = self.intensity * np_random.standard_normal(3)
        self.last_time: float = 0.0

    def __call__(self, time: float, position: FloatArray) -> FloatArray:
        """Advances the gust to ``time`` and returns the wind at each position.

        Args:
            time (float): simulation elapsed time in seconds.
            position (FloatArray): (n, 3) array of query positions.

        Returns:
            FloatArray: (n, 3) array of local wind velocities.
        """
        elapsed = time - self.last_time
        if elapsed > 0.0:
            decay = np.exp(-elapsed / self.config.time_constant)
            self.gust = decay * self.gust + (
                self.intensity
                * np.sqrt(1.0 - decay**2)
                * self.np_random.standard_normal(3)
            )
            self.last_time = time
        return np.tile(self.mean_velocity + self.gust, (position.shape[0], 1))
