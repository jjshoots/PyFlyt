"""Per-episode rotor fault schedules, drawn from the env's seeded generator."""

from __future__ import annotations

import numpy as np
from pydantic import model_validator
from typing_extensions import Self

from PyFlyt.base.config import FrozenModel
from PyFlyt.base.types import NonNegativeFloat, NonNegativeInt, UnitInterval
from PyFlyt.core.components import RotorFaultSpec
from PyFlyt.core.vehicles import MultirotorConfig


class RotorFaultSampler(FrozenModel):
    """Draws a rotor fault schedule for each episode and writes it into the vehicle.

    `num_faults` distinct rotors, chosen uniformly, each get one
    `RotorFaultSpec` whose onset and effectiveness are uniform in their ranges.
    Draw order (fixed, so a seed fixes the schedule): the rotor indices
    (`np_random.choice(n, size=num_faults, replace=False)`), then for each
    chosen rotor in that order: its onset, then its effectiveness.
    `num_faults=0` draws nothing and leaves the vehicle unchanged.

    Attributes:
        num_faults (NonNegativeInt): how many rotors fault each episode.
        onset_range (tuple[NonNegativeFloat, NonNegativeFloat]): (low, high)
            simulation time of each onset, s.
        effectiveness_range (tuple[UnitInterval, UnitInterval]): (low, high)
            effectiveness of each faulted rotor; (0, 0) is a full loss.
    """

    num_faults: NonNegativeInt = 1
    onset_range: tuple[NonNegativeFloat, NonNegativeFloat] = (1.0, 3.0)
    effectiveness_range: tuple[UnitInterval, UnitInterval] = (0.0, 0.0)

    @model_validator(mode="after")
    def _check_ranges_ordered(self) -> Self:
        """Rejects an inverted range, and an effectiveness range with no loss.

        Returns:
            Self: the validated sampler.

        Raises:
            ValueError: if a range has its low above its high, or the low of
                `effectiveness_range` is 1.
        """
        for name, (low, high) in (
            ("onset_range", self.onset_range),
            ("effectiveness_range", self.effectiveness_range),
        ):
            if low > high:
                raise ValueError(
                    f"`{name}` ({low}, {high}) must be ordered: its low must not "
                    f"be above its high."
                )
        if self.effectiveness_range[0] >= 1.0:
            raise ValueError(
                "`effectiveness_range` must allow a loss: its low must be below 1."
            )
        return self

    def sample(
        self, vehicle: MultirotorConfig, np_random: np.random.Generator
    ) -> MultirotorConfig:
        """Returns `vehicle` with this episode's faults on its rotors.

        The caller's config checks that `num_faults` is below the rotor count
        and that `vehicle` carries no fault when `num_faults` is above 0.

        Args:
            vehicle (MultirotorConfig): the episode's vehicle, without faults.
            np_random (np.random.Generator): the env's seeded generator.

        Returns:
            MultirotorConfig: a copy of `vehicle` (built with `.replace`) whose
                chosen rotors carry a `RotorFaultSpec`.
        """
        if self.num_faults == 0:
            return vehicle

        specs = list(vehicle.rotors.rotors)
        chosen = np_random.choice(len(specs), size=self.num_faults, replace=False)
        for index in chosen:
            onset = float(np_random.uniform(*self.onset_range))
            effectiveness = float(np_random.uniform(*self.effectiveness_range))
            # a draw of exactly 1 would be a fault with no effect
            effectiveness = min(effectiveness, float(np.nextafter(1.0, 0.0)))
            specs[index] = specs[index].replace(
                {"fault": RotorFaultSpec(onset=onset, effectiveness=effectiveness)}
            )
        return vehicle.replace(
            {"rotors": vehicle.rotors.replace({"rotors": tuple(specs)})}
        )
