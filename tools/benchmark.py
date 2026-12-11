"""Measures how fast PyFlyt simulates, headless, in steps per second.

Each row builds one thing from its config, runs a warm-up that is not timed,
then times a fixed number of steps. This is repeated on a fresh build and the
median is reported, so one slow repeat (a JIT compile, a busy machine) does not
move the number. Seeds and step counts are fixed: two runs do the same work.

Rows:

- ``aviary/...``: a bare ``Aviary`` of 1 and of 16 quadrotors holding position
- ``vehicle/...``: one vehicle of each family (the first preset of each variant)
- ``gym/...`` and ``pz/...``: one Gymnasium and one PettingZoo env with random
  actions; a step is one agent step, and an episode that ends is reset

A step of an ``Aviary`` is one control step of its slowest vehicle; ``x realtime``
is simulated seconds per wall-clock second.

Run, save and compare::

    uv run python tools/benchmark.py --json before.json
    uv run python tools/benchmark.py --compare before.json
    uv run python tools/benchmark.py --only gym --profile

The numbers depend on the machine; compare only runs from the same one.
"""

from __future__ import annotations

import argparse
import cProfile
import dataclasses
import inspect
import json
import platform
import pstats
import statistics
import sys
import time
from collections.abc import Callable

import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import DroneConfig, MultirotorConfig, presets
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig
from PyFlyt.pettingzoo_envs import MAQuadXHoverEnvConfig

# high enough that nothing reaches the ground during a row: every row then
# measures free flight, not contact resolution
SPAWN_HEIGHT = 500.0
SPAWN_SPACING = 2.0


@dataclasses.dataclass(frozen=True)
class Session:
    """One live thing to step.

    Attributes:
        step (Callable[[], None]): advances the simulation by one step.
        close (Callable[[], None]): releases the physics client.
        step_period (float): simulated seconds per step.
    """

    step: Callable[[], None]
    close: Callable[[], None]
    step_period: float


@dataclasses.dataclass(frozen=True)
class Row:
    """One line of the benchmark.

    Attributes:
        name (str): the row's name, unique in the table.
        build (Callable[[int], Session]): builds a fresh session from a seed.
    """

    name: str
    build: Callable[[int], Session]


@dataclasses.dataclass(frozen=True)
class Result:
    """The measurement of one row.

    Attributes:
        name (str): the row's name.
        steps_per_second (float): median over the repeats.
        slowest (float): steps per second of the slowest repeat.
        fastest (float): steps per second of the fastest repeat.
        realtime_factor (float): simulated seconds per wall-clock second, at
            the median.
    """

    name: str
    steps_per_second: float
    slowest: float
    fastest: float
    realtime_factor: float


def _grid_pose(index: int) -> tuple[float, float, float]:
    """Places the vehicle of an index on a square grid in the air.

    Args:
        index (int): the vehicle's index in the fleet.

    Returns:
        tuple[float, float, float]: the spawn position.
    """
    return (
        SPAWN_SPACING * (index % 4),
        SPAWN_SPACING * (index // 4),
        SPAWN_HEIGHT,
    )


def _aviary_session(drones: list[DroneConfig], seed: int) -> Session:
    """Builds a bare aviary; multirotors hold their spawn position.

    Other vehicles fly their default mode with a zero setpoint, which runs the
    same components every step as any other command.

    Args:
        drones (list[DroneConfig]): the vehicles, unposed.
        seed (int): the seed of the simulation's generator.

    Returns:
        Session: the live aviary.
    """
    posed = [drone.with_pose(_grid_pose(index)) for index, drone in enumerate(drones)]
    env = AviaryConfig(drones=tuple(posed)).instantiate(
        np_random=np.random.default_rng(seed)
    )
    for index, drone in enumerate(posed):
        if isinstance(drone, MultirotorConfig):
            x, y, z = drone.start_pos
            env.drones[index].set_mode(7)
            env.set_setpoint(index, np.array([x, y, 0.0, z]))
    return Session(step=env.step, close=env.disconnect, step_period=env.step_period)


def _gym_session(seed: int) -> Session:
    """Builds the Gymnasium hover env, driven by seeded random actions.

    Args:
        seed (int): the seed of the env and of its action space.

    Returns:
        Session: the live env.
    """
    config = QuadXHoverEnvConfig()
    env = config.instantiate()
    env.action_space.seed(seed)
    env.reset(seed=seed)

    def step() -> None:
        """Takes one agent step, starting a new episode when one ends."""
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()

    return Session(step=step, close=env.close, step_period=1.0 / config.agent_hz)


def _pz_session(seed: int) -> Session:
    """Builds the PettingZoo hover env, driven by seeded random actions.

    Args:
        seed (int): the seed of the env and of every agent's action space.

    Returns:
        Session: the live env.
    """
    config = MAQuadXHoverEnvConfig()
    env = config.instantiate()
    env.reset(seed=seed)
    for offset, agent in enumerate(env.possible_agents):
        env.action_space(agent).seed(seed + offset)

    def step() -> None:
        """Takes one agent step, starting a new episode when all agents are done."""
        env.step({agent: env.action_space(agent).sample() for agent in env.agents})
        if not env.agents:
            env.reset()

    return Session(step=step, close=env.close, step_period=1.0 / config.agent_hz)


def _first_preset_of_each_variant() -> dict[str, tuple[str, DroneConfig]]:
    """Picks one preset per vehicle family, in the order ``presets.py`` defines them.

    Returns:
        dict[str, tuple[str, DroneConfig]]: the builder name and the config of
            the first public preset builder of each variant.
    """
    chosen: dict[str, tuple[str, DroneConfig]] = {}
    for name, function in vars(presets).items():
        if (
            inspect.isfunction(function)
            and function.__module__ == presets.__name__
            and not name.startswith("_")
            and not inspect.signature(function).parameters
        ):
            config = function()
            # a builder can return a vehicle pool (a tuple), not one vehicle
            if isinstance(config, DroneConfig):
                chosen.setdefault(config.variant, (name, config))
    return chosen


def _fleet_row(name: str, drones: list[DroneConfig]) -> Row:
    """Makes the row of a bare aviary holding a given fleet.

    Args:
        name (str): the row's name.
        drones (list[DroneConfig]): the vehicles, unposed.

    Returns:
        Row: the row.
    """
    return Row(name=name, build=lambda seed: _aviary_session(drones, seed))


def rows() -> list[Row]:
    """Lists every row of the benchmark.

    Returns:
        list[Row]: the rows, in table order.
    """
    quad = presets.quadx_cf2x()
    table = [
        _fleet_row("aviary/quadx x1", [quad]),
        _fleet_row("aviary/quadx x16", [quad] * 16),
    ]
    for variant, (builder, config) in _first_preset_of_each_variant().items():
        table.append(_fleet_row(f"vehicle/{variant} ({builder})", [config]))
    table.append(Row(name="gym/QuadX-Hover", build=_gym_session))
    table.append(Row(name="pz/MAQuadX-Hover", build=_pz_session))
    return table


def _timed_repeat(row: Row, seed: int, warmup: int, steps: int) -> tuple[float, float]:
    """Builds a row once and times its steps after the warm-up.

    Args:
        row (Row): the row to run.
        seed (int): the seed of this repeat.
        warmup (int): steps taken before the clock starts.
        steps (int): steps timed.

    Returns:
        tuple[float, float]: steps per second, and simulated seconds per step.
    """
    session = row.build(seed)
    try:
        for _ in range(warmup):
            session.step()
        start = time.perf_counter()
        for _ in range(steps):
            session.step()
        elapsed = time.perf_counter() - start
    finally:
        session.close()
    return steps / elapsed, session.step_period


def measure(row: Row, seed: int, warmup: int, steps: int, repeats: int) -> Result:
    """Measures one row: the median of several timed repeats.

    Every repeat uses the same seed on a fresh build, so all repeats do the
    same work.

    Args:
        row (Row): the row to run.
        seed (int): the seed of every repeat.
        warmup (int): steps taken before the clock starts.
        steps (int): steps timed per repeat.
        repeats (int): number of repeats.

    Returns:
        Result: the measurement.
    """
    rates: list[float] = []
    step_period = 0.0
    for _ in range(repeats):
        rate, step_period = _timed_repeat(row, seed, warmup, steps)
        rates.append(rate)
    median = statistics.median(rates)
    return Result(
        name=row.name,
        steps_per_second=median,
        slowest=min(rates),
        fastest=max(rates),
        realtime_factor=median * step_period,
    )


def profile(row: Row, seed: int, warmup: int, steps: int, top: int) -> None:
    """Profiles the timed steps of one row and prints the costliest functions.

    Args:
        row (Row): the row to run.
        seed (int): the seed of the run.
        warmup (int): steps taken before the profiler starts.
        steps (int): steps profiled.
        top (int): number of functions to print, by own time.
    """
    session = row.build(seed)
    profiler = cProfile.Profile()
    try:
        for _ in range(warmup):
            session.step()
        profiler.enable()
        for _ in range(steps):
            session.step()
        profiler.disable()
    finally:
        session.close()
    print(f"\nprofile of {row.name}: {steps} steps, top {top} by own time")
    pstats.Stats(profiler).sort_stats(pstats.SortKey.TIME).print_stats(top)


def format_table(results: list[Result], baseline: dict[str, float]) -> str:
    """Formats the results as a text table.

    Args:
        results (list[Result]): the measurements.
        baseline (dict[str, float]): steps per second of an older run by row
            name; empty for no comparison.

    Returns:
        str: the table.
    """
    width = max(len(result.name) for result in results)
    header = f"{'row':<{width}}  {'steps/s':>10}  {'slowest':>10}  {'fastest':>10}  {'x realtime':>10}"
    if baseline:
        header += f"  {'old steps/s':>11}  {'new/old':>7}"
    lines = [header, "-" * len(header)]
    for result in results:
        line = (
            f"{result.name:<{width}}  {result.steps_per_second:>10.0f}  "
            f"{result.slowest:>10.0f}  {result.fastest:>10.0f}  "
            f"{result.realtime_factor:>10.1f}"
        )
        if baseline:
            old = baseline.get(result.name)
            line += (
                f"  {'-':>11}  {'-':>7}"
                if old is None
                else f"  {old:>11.0f}  {result.steps_per_second / old:>7.2f}"
            )
        lines.append(line)
    return "\n".join(lines)


def load_baseline(path: str) -> dict[str, float]:
    """Reads the steps per second of each row from a saved run.

    Args:
        path (str): a file written by ``--json``.

    Returns:
        dict[str, float]: steps per second by row name.
    """
    with open(path) as handle:
        document = json.load(handle)
    return {
        str(row["name"]): float(row["steps_per_second"]) for row in document["rows"]
    }


def save(path: str, results: list[Result], args: argparse.Namespace) -> None:
    """Writes the results and the settings that produced them as JSON.

    Args:
        path (str): the file to write.
        results (list[Result]): the measurements.
        args (argparse.Namespace): the parsed command line.
    """
    document = {
        "settings": {
            "seed": args.seed,
            "warmup": args.warmup,
            "steps": args.steps,
            "repeats": args.repeats,
        },
        "machine": {
            "platform": platform.platform(),
            "processor": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "rows": [dataclasses.asdict(result) for result in results],
    }
    with open(path, "w") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parses the command line.

    Args:
        argv (list[str]): the arguments, without the program name.

    Returns:
        argparse.Namespace: the parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Measure PyFlyt's headless simulation speed in steps per second."
    )
    parser.add_argument(
        "--steps", type=int, default=1000, help="timed steps per repeat"
    )
    parser.add_argument("--warmup", type=int, default=100, help="untimed steps first")
    parser.add_argument("--repeats", type=int, default=5, help="repeats per row")
    parser.add_argument("--seed", type=int, default=0, help="seed of every repeat")
    parser.add_argument("--only", default="", help="run only rows whose name has this")
    parser.add_argument("--json", metavar="PATH", help="write the results to a file")
    parser.add_argument(
        "--compare", metavar="PATH", help="a file from --json to compare against"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="also run cProfile on each selected row (use with --only)",
    )
    parser.add_argument("--top", type=int, default=15, help="functions per profile")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Runs the benchmark.

    Args:
        argv (list[str]): the arguments, without the program name.

    Returns:
        int: the process exit code.
    """
    args = parse_args(argv)
    selected = [row for row in rows() if args.only in row.name]
    if not selected:
        print(f"no row matches --only {args.only!r}", file=sys.stderr)
        return 2
    baseline = load_baseline(args.compare) if args.compare else {}

    results: list[Result] = []
    for row in selected:
        print(f"measuring {row.name} ...", file=sys.stderr, flush=True)
        results.append(measure(row, args.seed, args.warmup, args.steps, args.repeats))

    print(format_table(results, baseline))
    if args.json:
        save(args.json, results, args)
    if args.profile:
        for row in selected:
            profile(row, args.seed, args.warmup, args.steps, args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
