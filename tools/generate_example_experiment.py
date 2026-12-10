"""Generates the JSON experiment that ``examples/core/13_json_experiment.py`` runs.

An experiment in PyFlyt 2.0 is data. This script builds one in Python and writes
it to ``examples/core/13_json_experiment.json``: a ``Randomizer`` whose base is
an ``AviaryConfig`` (a quadrotor, a fixedwing and a gusty wind) and whose rules
say which fields to redraw for every run. This script is the *source of truth*
for that file: ``tests/test_config_driven.py`` asserts that the two are equal and
that they fly bit-identical trajectories. Regenerate with::

    uv run python tools/generate_example_experiment.py
"""

from __future__ import annotations

import os

from PyFlyt.base import Randomizer, ScaledConfig, UniformConfig
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X
from PyFlyt.core.wind import GustWindConfig

EXPERIMENT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
    "examples",
    "core",
    "13_json_experiment.json",
)


def build_experiment() -> Randomizer[AviaryConfig]:
    """Builds the experiment in Python.

    Returns:
        Randomizer[AviaryConfig]: a two-vehicle aviary in a gusty wind, with
            the rules that randomize it.
    """
    return Randomizer[AviaryConfig](
        base=AviaryConfig(
            drones=(
                QUADX_CF2X.with_pose(start_pos=(0.0, 0.0, 2.0)),
                FIXEDWING_DEFAULT.with_pose(start_pos=(0.0, 5.0, 10.0)),
            ),
            wind=GustWindConfig(
                mean_velocity=(1.0, 0.0, 0.0),
                intensity=(0.5, 0.5, 0.2),
                time_constant=1.0,
            ),
        ),
        rules={
            # every rotor of the quadrotor gets its own top speed
            "drones.0.rotors.rotors.*.max_rpm": ScaledConfig(low=0.95, high=1.05),
            # the fixedwing's motor is up to 10 % weaker or stronger
            "drones.1.rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1),
            # the gusts change faster or slower from run to run
            "wind.time_constant": UniformConfig(low=0.5, high=2.0),
        },
    )


def main() -> None:
    """Writes the experiment to its JSON file."""
    experiment = build_experiment()
    with open(EXPERIMENT_PATH, "w") as handle:
        handle.write(experiment.model_dump_json(indent=2) + "\n")
    print(f"experiment {experiment.hash[:12]} -> {EXPERIMENT_PATH}")


if __name__ == "__main__":
    main()
