"""Thermals: static vertical updrafts, each with a ring of sink around its core.

A thermal ``i`` has a ground-frame centre ``c_i`` (metres), a radius ``R_i``
(metres) and a core updraft ``W_i`` (m/s). At a point ``p`` the wind is
vertical, ``(0, 0, w(p))``, with::

    x2_i  = |p_xy - c_i|^2 / R_i^2
    w(p)  = taper(p_z) * sum_i W_i * (1 - x2_i) * exp(-x2_i)
    taper = clip((ceiling - p_z) / fade_depth, 0, 1)

The updraft is ``W_i`` on the axis and zero at ``r = R_i``; outside that the
air sinks, at most ``W_i e^-2`` (about 0.135 ``W_i``) at ``r = sqrt(2) R_i``.
The integral of each profile over the plane is zero, so the field is
mass-conserving: it moves air up and down but adds no net lift. The updraft
fades linearly to zero over ``fade_depth`` below a common ``ceiling`` (the
cloud base), which caps the height a glider can reach. The field does not
change with time and draws no random numbers.

Heights are ground-frame ``z`` in metres above the ground plane; velocities are in
metres per second, ground-frame ``z`` up.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import FrozenModel
from PyFlyt.base.types import FloatArray, FrozenSequence, PositiveFloat, Vec2
from PyFlyt.core.wind.base import WindField, WindFieldConfig


class ThermalSpec(FrozenModel):
    """One thermal: a vertical updraft column with a ring of sink.

    Attributes:
        center (Vec2): ground-frame (x, y) of the thermal axis, metres.
        radius (PositiveFloat): radius at which the updraft falls to zero,
            metres; the sink ring peaks at sqrt(2) * radius.
        core_velocity (PositiveFloat): updraft on the axis, m/s.
    """

    center: Vec2
    radius: PositiveFloat
    core_velocity: PositiveFloat


class ThermalWindConfig(WindFieldConfig):
    """A static field of thermals below a common ceiling (cloud base).

    Attributes:
        thermals (FrozenSequence[ThermalSpec]): the thermals; their updrafts
            add.
        ceiling (PositiveFloat): height at and above which every updraft is
            zero, metres.
        fade_depth (PositiveFloat): depth below `ceiling` over which the
            updraft fades linearly to zero, metres.
    """

    thermals: FrozenSequence[ThermalSpec] = Field(min_length=1)
    ceiling: PositiveFloat = 300.0
    fade_depth: PositiveFloat = 30.0

    @model_validator(mode="after")
    def _check_fade_depth_within_ceiling(self) -> Self:
        """Rejects a fade that would reach below the ground.

        Returns:
            Self: the validated config.
        """
        if self.fade_depth > self.ceiling:
            raise ValueError(
                f"`fade_depth` ({self.fade_depth}) must not exceed `ceiling` "
                f"({self.ceiling}): the updraft would fade below the ground."
            )
        return self

    def instantiate(self, np_random: np.random.Generator) -> ThermalWind:
        """Instantiates the live wind field.

        Args:
            np_random (np.random.Generator): the simulation's random generator.

        Returns:
            ThermalWind: the live wind field.
        """
        return ThermalWind(self, np_random)


class ThermalWind(WindField):
    """A live thermal field.

    It is stateless: the same query gives the same velocity at every time.
    """

    def __init__(
        self, config: ThermalWindConfig, np_random: np.random.Generator
    ) -> None:
        """Stacks the thermals into arrays.

        Args:
            config (ThermalWindConfig): the config describing this wind field.
            np_random (np.random.Generator): the simulation's random generator;
                unused, the field draws nothing.
        """
        super().__init__(config, np_random)
        self.config: ThermalWindConfig = config
        self.centers: FloatArray = np.array(
            [t.center for t in config.thermals], dtype=np.float64
        )
        self.radii_sq: FloatArray = (
            np.array([t.radius for t in config.thermals], dtype=np.float64) ** 2
        )
        self.core_velocities: FloatArray = np.array(
            [t.core_velocity for t in config.thermals], dtype=np.float64
        )

    def __call__(self, time: float, position: FloatArray) -> FloatArray:
        """Returns the vertical updraft at each queried position.

        Args:
            time (float): simulation elapsed time in seconds; unused, the
                field is static.
            position (FloatArray): (n, 3) array of query positions.

        Returns:
            FloatArray: (n, 3) array of local wind velocities; the x and y
                parts are zero.
        """
        # (n, k, 2) horizontal offsets from every thermal axis
        offsets = position[:, None, :2] - self.centers[None, :, :]
        x2 = np.sum(offsets**2, axis=-1) / self.radii_sq[None, :]
        updraft = np.sum(self.core_velocities * (1.0 - x2) * np.exp(-x2), axis=-1)
        taper = np.clip(
            (self.config.ceiling - position[:, 2]) / self.config.fade_depth, 0.0, 1.0
        )
        velocity = np.zeros((position.shape[0], 3), dtype=np.float64)
        velocity[:, 2] = updraft * taper
        return velocity
