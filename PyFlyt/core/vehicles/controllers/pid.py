"""The PID loop as a config and a live instance over the jitted 1.0 kernel."""

from __future__ import annotations

import numpy as np
from pydantic import model_validator

from PyFlyt.base import ClassConfig, ClassInstance
from PyFlyt.base.types import FloatArray, FrozenSequence
from PyFlyt.core.vehicles.controllers._pid_impl import PID as _PIDKernel


class PIDConfig(ClassConfig):
    """Gains for one PID loop.

    All four fields must have the same length — the loop's dimensionality.

    Attributes:
        kp (FrozenSequence[float]): proportional gains.
        ki (FrozenSequence[float]): integral gains.
        kd (FrozenSequence[float]): derivative gains.
        lim (FrozenSequence[float]): symmetric output/integral limits.
    """

    kp: FrozenSequence[float]
    ki: FrozenSequence[float]
    kd: FrozenSequence[float]
    lim: FrozenSequence[float]

    @model_validator(mode="after")
    def _check_lengths(self) -> PIDConfig:
        """Requires all four gain vectors to share one length.

        Returns:
            PIDConfig: the validated gains.

        Raises:
            ValueError: if ``kp``, ``ki``, ``kd`` and ``lim`` do not all have
                the same length.
        """
        lengths = {len(self.kp), len(self.ki), len(self.kd), len(self.lim)}
        if len(lengths) != 1:
            raise ValueError(
                "`kp`, `ki`, `kd` and `lim` must have the same length, got "
                f"kp={len(self.kp)}, ki={len(self.ki)}, kd={len(self.kd)}, "
                f"lim={len(self.lim)}."
            )
        return self

    def instantiate(self, period: float, dims: None | int = None) -> PID:
        """Instantiates the live PID loop for these gains.

        Args:
            period (float): seconds per control step.
            dims (None | int): run only the first ``dims`` axes of the loop;
                ``None`` runs all of them.

        Returns:
            PID: the live PID loop.
        """
        return PID(self, period, dims)


class PID(ClassInstance):
    """A live PID loop over numpy arrays, stepping the jitted kernel."""

    def __init__(
        self, config: PIDConfig, period: float, dims: None | int = None
    ) -> None:
        """Stacks the gains into arrays and builds the jitted kernel.

        Args:
            config (PIDConfig): the gains of this loop.
            period (float): seconds per control step.
            dims (None | int): run only the first ``dims`` axes of the loop;
                ``None`` runs all of them.
        """
        self.config = config
        self.period = period
        self._kernel = _PIDKernel(
            np.array(config.kp[:dims]),
            np.array(config.ki[:dims]),
            np.array(config.kd[:dims]),
            np.array(config.lim[:dims]),
            period,
        )

    def reset(self) -> None:
        """Zeros the integral and the previous error."""
        self._kernel.reset()

    def step(self, state: FloatArray, setpoint: FloatArray) -> FloatArray:
        """Steps the loop once.

        Args:
            state (FloatArray): the measured value, one entry per loop axis.
            setpoint (FloatArray): the target value, one entry per loop axis.

        Returns:
            FloatArray: the clipped control output, one entry per loop axis.
        """
        return self._kernel.step(state, setpoint)
