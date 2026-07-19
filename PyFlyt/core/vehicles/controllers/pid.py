"""PID gains as config data, wrapping the jitted 1.0 PID implementation."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

# re-exported: the jitted PID math is unchanged from 1.0
from PyFlyt.core.abstractions.pid import PID as PID


class PIDGains(BaseModel):
    """Gains for one PID loop, in config form.

    All four fields must have the same length — the loop's dimensionality.

    Attributes:
        kp (tuple[float, ...]): proportional gains.
        ki (tuple[float, ...]): integral gains.
        kd (tuple[float, ...]): derivative gains.
        lim (tuple[float, ...]): symmetric output/integral limits.
    """

    kp: tuple[float, ...]
    ki: tuple[float, ...]
    kd: tuple[float, ...]
    lim: tuple[float, ...]

    def model_post_init(self, context: object, /) -> None:
        """Validates that all gain vectors share one length.

        Args:
            context (object): pydantic context, unused.
        """
        lengths = {len(self.kp), len(self.ki), len(self.kd), len(self.lim)}
        if len(lengths) != 1:
            raise ValueError(
                f"All PID gain vectors must have the same length, got "
                f"kp={len(self.kp)}, ki={len(self.ki)}, kd={len(self.kd)}, "
                f"lim={len(self.lim)}."
            )

    def instantiate(self, period: float) -> PID:
        """Builds the jitted PID for these gains.

        Args:
            period (float): seconds per control step.

        Returns:
            PID: the live jitted PID controller.
        """
        return PID(
            np.array(self.kp),
            np.array(self.ki),
            np.array(self.kd),
            np.array(self.lim),
            period,
        )
