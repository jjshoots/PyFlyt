"""Tests the 2.0 thesis: an experiment is a JSON document and nothing else.

The JSON document is ``examples/core/13_json_experiment.json``: a randomizer
over an aviary with two different vehicles and a wind field. Its Python twin is
``build_experiment`` in ``tools/generate_example_experiment.py``, the script that
wrote the file. If the first test fails after a deliberate change to a config
class or a preset, regenerate the file with that script.

Covers:
- the JSON document loads to the config that Python builds: equal, same hash,
  same concrete classes (section 1)
- the loaded experiment and the built one fly bit-identical trajectories under
  one seed, and another seed flies another one (section 2)
- the same for a Gymnasium env whose config, randomizer included, is read from
  a JSON file (section 3)
"""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np

from PyFlyt.base import Randomizer, ScaledConfig, UniformConfig
from PyFlyt.base.types import FloatArray
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import FixedwingConfig, MultirotorConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.core.wind import GustWindConfig
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

SEED = 42
AVIARY_STEPS = 60
ENV_STEPS = 40

_REPO = pathlib.Path(__file__).resolve().parent.parent
_EXPERIMENT_JSON = _REPO / "examples" / "core" / "13_json_experiment.json"
_EXPERIMENT_TOOL = _REPO / "tools" / "generate_example_experiment.py"


def _built_experiment() -> Randomizer[AviaryConfig]:
    """Builds the experiment in Python, with the script that wrote the JSON file.

    Returns:
        Randomizer[AviaryConfig]: the experiment.
    """
    spec = importlib.util.spec_from_file_location("_experiment_tool", _EXPERIMENT_TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    experiment = module.build_experiment()
    assert isinstance(experiment, Randomizer)
    return experiment


def _loaded_experiment() -> Randomizer[AviaryConfig]:
    """Loads the experiment from its JSON document, and from nothing else.

    Returns:
        Randomizer[AviaryConfig]: the experiment.
    """
    return Randomizer[AviaryConfig].model_validate_json(_EXPERIMENT_JSON.read_text())


def _fly(experiment: Randomizer[AviaryConfig], seed: int) -> FloatArray:
    """Samples, instantiates and steps an experiment, recording every state.

    One generator drives the randomizer, the wind and the vehicles, as in the
    example script.

    Args:
        experiment (Randomizer[AviaryConfig]): the experiment to run.
        seed (int): the seed of the generator.

    Returns:
        FloatArray: (AVIARY_STEPS, num_drones, 4, 3) array of vehicle states.
    """
    np_random = np.random.default_rng(seed)
    env = experiment.sample(np_random).instantiate(np_random=np_random)
    try:
        env.set_mode([7, 0])
        env.set_setpoint(0, np.array([1.0, 0.0, 0.0, 2.0]))
        env.set_setpoint(1, np.array([0.1, -0.05, 0.0, 0.8]))
        states: list[FloatArray] = []
        for _ in range(AVIARY_STEPS):
            env.step()
            states.append(np.stack(env.all_states))
        return np.stack(states)
    finally:
        env.disconnect()


def _env_config() -> QuadXHoverEnvConfig:
    """Builds a Gymnasium env config in Python, with a randomized vehicle.

    Returns:
        QuadXHoverEnvConfig: the hover task, off its defaults.
    """
    return QuadXHoverEnvConfig(
        vehicle_pool=(
            Randomizer[MultirotorConfig](
                base=QUADX_CF2X,
                rules={
                    "rotors.rotors.*.max_rpm": ScaledConfig(low=0.9, high=1.1),
                    "rotational_drag_coef": UniformConfig(low=0.0, high=2e-4),
                },
            ),
        ),
        angle_representation="euler",
        flight_dome_size=5.0,
        max_duration_seconds=4.0,
    )


def _play(config: QuadXHoverEnvConfig, seed: int) -> tuple[FloatArray, FloatArray]:
    """Resets an env and steps it with seeded random actions.

    Args:
        config (QuadXHoverEnvConfig): the config of the env.
        seed (int): the seed of the env and of its action space.

    Returns:
        tuple[FloatArray, FloatArray]: the (ENV_STEPS + 1, obs_dim) observations
            and the (ENV_STEPS, 3) rewards, terminations and truncations.
    """
    env = config.instantiate()
    try:
        env.action_space.seed(seed)
        observation, _ = env.reset(seed=seed)
        observations = [observation]
        results: list[tuple[float, bool, bool]] = []
        for _ in range(ENV_STEPS):
            observation, reward, terminated, truncated, _ = env.step(
                env.action_space.sample()
            )
            observations.append(observation)
            results.append((float(reward), terminated, truncated))
            if terminated or truncated:
                observation, _ = env.reset()
        return np.stack(observations), np.array(results, dtype=np.float64)
    finally:
        env.close()


# ===========================================================================
# 1. the JSON document is the config
# ===========================================================================


def test_json_document_is_the_experiment_built_in_python():
    """The checked-in JSON loads to the exact config that the Python script builds."""
    built, loaded = _built_experiment(), _loaded_experiment()

    assert loaded == built, (
        "examples/core/13_json_experiment.json is stale; regenerate it with "
        "`uv run python tools/generate_example_experiment.py`"
    )
    assert loaded.hash == built.hash
    # the file is the canonical dump: writing the loaded config gives it back
    assert loaded.model_dump_json(indent=2) + "\n" == _EXPERIMENT_JSON.read_text()


def test_json_document_holds_the_whole_experiment():
    """The document names two different vehicles, a wind field and the randomization."""
    loaded = _loaded_experiment()

    assert [type(drone) for drone in loaded.base.drones] == [
        MultirotorConfig,
        FixedwingConfig,
    ]
    assert type(loaded.base.wind) is GustWindConfig
    assert {type(rule) for rule in loaded.rules.values()} == {
        ScaledConfig,
        UniformConfig,
    }
    # the rules really change the run: the sampled aviary is not the base
    sampled = loaded.sample(np.random.default_rng(SEED))
    assert type(sampled) is AviaryConfig
    assert sampled.hash != loaded.base.hash


# ===========================================================================
# 2. JSON and Python fly the same trajectory
# ===========================================================================


def test_json_and_python_experiments_fly_identical_trajectories():
    """Loaded from JSON or built in Python, one seed gives bit-identical states."""
    from_json = _fly(_loaded_experiment(), SEED)
    from_python = _fly(_built_experiment(), SEED)

    assert from_json.shape == (AVIARY_STEPS, 2, 4, 3)
    assert np.isfinite(from_json).all()
    np.testing.assert_array_equal(from_json, from_python)
    # both vehicles moved, so the comparison is not of two frozen worlds
    assert (np.ptp(from_json[:, :, 3, :], axis=0).max(axis=-1) > 1e-3).all()


def test_another_seed_flies_another_trajectory():
    """The seed, not the route the config took, decides the trajectory."""
    experiment = _loaded_experiment()

    assert not np.array_equal(_fly(experiment, SEED), _fly(experiment, SEED + 1))


# ===========================================================================
# 3. a Gymnasium env from a JSON file
# ===========================================================================


def test_gym_env_from_json_file_plays_identical_episodes(tmp_path: pathlib.Path):
    """An env config read from a JSON file gives bit-identical observations and rewards."""
    built = _env_config()
    document = tmp_path / "env.json"
    document.write_text(built.model_dump_json(indent=2))

    loaded = QuadXHoverEnvConfig.model_validate_json(document.read_text())
    assert loaded is not built
    assert loaded == built
    assert loaded.hash == built.hash

    json_observations, json_results = _play(loaded, SEED)
    python_observations, python_results = _play(built, SEED)

    assert np.isfinite(json_observations).all()
    np.testing.assert_array_equal(json_observations, python_observations)
    np.testing.assert_array_equal(json_results, python_results)
    # the vehicle moved, so the comparison is not of two frozen worlds
    assert np.ptp(json_observations, axis=0).max() > 1e-3
