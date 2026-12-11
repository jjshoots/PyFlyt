"""Tests that the whole config tree is real data: it serializes, hashes and stays frozen.

The cases are discovered, not listed: the preset builders in
``PyFlyt.core.vehicles.presets``, the variant family registries, and the concrete
env config classes of the Gymnasium and PettingZoo layers. A new preset or env
config is covered with no edit here; a new wind field or distribution needs one
sample in ``_FAMILY_SAMPLES`` and the suite fails until it has one.

Covers:
- discovery: the count of each kind has a floor, every wind and distribution
  variant has a sample, and every other family variant is inside a preset
  (section 1)
- Python and JSON round-trips keep the value, the hash and the concrete class
  of every nested config, also through the family root (section 2)
- the hash is stable across fresh constructions and across processes, and
  changes with any single leaf (section 3)
- JSON schema generation (section 4)
- frozen fields and rejected unknown fields, at every level of the tree
  (section 5)
- no legacy 1.0 vehicle YAML file ships with the package (section 6)
- ``pickle`` keeps the value, the hash and the exact class of every nested
  config for every protocol, validates on load, and an env made through
  ``gymnasium.make`` runs in a spawned ``AsyncVectorEnv`` (section 7)
"""

from __future__ import annotations

import copy
import functools
import importlib
import inspect
import json
import os
import pathlib
import pickle
import subprocess
import sys
from collections.abc import Callable, Iterator

import cloudpickle
import gymnasium as gym
import numpy as np
import pydantic
import pytest
from tiers import slow_except

from PyFlyt.base import (
    ChoiceConfig,
    ClassConfig,
    DistributionConfig,
    FrozenModel,
    NormalConfig,
    Randomizer,
    ScaledConfig,
    ShiftedConfig,
    UniformConfig,
)
from PyFlyt.core import AviaryConfig, ObstacleSpec
from PyFlyt.core.components import RotorSpec
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.vehicles import DroneConfig, MultirotorConfig, presets
from PyFlyt.core.wind import (
    ConstantWindConfig,
    GustWindConfig,
    PowerLawWindConfig,
    ThermalSpec,
    ThermalWindConfig,
    WindFieldConfig,
)
from PyFlyt.env_base.env_config import BaseEnvConfig, EnvConfig
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig, _rocket_landing_wind_config
from PyFlyt.gymnasium_envs.base_env import PyFlytBaseEnv

Path = tuple[str | int, ...]
"""Where a value sits in a ``model_dump()`` payload: dict keys and sequence indices."""

# the counts on the day this file was written; discovery may grow, never shrink
_MIN_FAMILY_ROOTS = 7
_MIN_PRESET_COVERED_VARIANTS = 14
_MIN_PRESET_BUILDERS = 10
_MIN_WIND_CONFIGS = 4
_MIN_DISTRIBUTION_CONFIGS = 5
_MIN_GYM_ENV_CONFIGS = 16
_MIN_PZ_ENV_CONFIGS = 6

# one sample of every family member that has required fields and no preset
_FAMILY_SAMPLES: list[ClassConfig] = [
    ConstantWindConfig(velocity=(1.0, -2.0, 0.5)),
    PowerLawWindConfig(reference_velocity=(3.0, 1.0, 0.0), reference_height=8.0),
    GustWindConfig(intensity=(0.5, 0.25, 0.125), mean_velocity=(1.0, 0.0, 0.0)),
    ThermalWindConfig(
        thermals=(
            ThermalSpec(center=(10.0, -5.0), radius=60.0, core_velocity=3.0),
            ThermalSpec(center=(-40.0, 20.0), radius=90.0, core_velocity=5.0),
        ),
        ceiling=250.0,
        fade_depth=20.0,
    ),
    UniformConfig(low=-1.0, high=2.0),
    NormalConfig(mean=0.5, std=2.0),
    ScaledConfig(low=0.5, high=2.0),
    ShiftedConfig(low=-1.0, high=2.0),
    ChoiceConfig(choices=(1.0, 2.0, 4.0)),
]

# ===========================================================================
# discovery
# ===========================================================================


def _library_subclasses(root: type[ClassConfig]) -> list[type[ClassConfig]]:
    """Lists every subclass of a config class that PyFlyt itself defines.

    Test modules and examples define config classes too, and they land in the
    same registries when they share a process; they are not PyFlyt's.

    Args:
        root (type[ClassConfig]): the class to walk down from.

    Returns:
        list[type[ClassConfig]]: the strict subclasses defined under ``PyFlyt``,
            in definition order.
    """
    found: list[type[ClassConfig]] = []
    for subclass in root.__subclasses__():
        # a parametrized generic (`EnvConfig[MultirotorConfig]`) is a pydantic
        # by-product, not a class that anyone wrote
        if subclass.__module__.startswith("PyFlyt.") and "[" not in subclass.__name__:
            found.append(subclass)
        found.extend(_library_subclasses(subclass))
    return list(dict.fromkeys(found))


def _family_roots() -> list[type[ClassConfig]]:
    """Lists PyFlyt's variant family roots, with their registries filled.

    Returns:
        list[type[ClassConfig]]: the family roots.
    """
    roots = [
        cls for cls in _library_subclasses(ClassConfig) if cls.__variant_root__ is cls
    ]
    for root in roots:
        importlib.import_module(vars(root)["__registry_module__"])
    return roots


def _members(root: type[ClassConfig]) -> list[type[ClassConfig]]:
    """Lists the registered members of a family that PyFlyt itself defines.

    Args:
        root (type[ClassConfig]): the family root.

    Returns:
        list[type[ClassConfig]]: the registered config classes.
    """
    importlib.import_module(vars(root)["__registry_module__"])
    return [
        cls
        for cls in root.__registry__.values()
        if cls.__module__.startswith("PyFlyt.")
    ]


def _public_builders() -> dict[str, Callable[[], object]]:
    """Finds every public zero-argument builder in ``presets.py``.

    Returns:
        dict[str, Callable[[], object]]: the builders by function name.
    """
    return {
        name: function
        for name, function in vars(presets).items()
        if inspect.isfunction(function)
        and function.__module__ == presets.__name__
        and not name.startswith("_")
        and not inspect.signature(function).parameters
    }


def _returns_a_vehicle(function: Callable[[], object]) -> bool:
    """Whether a builder is annotated to return one vehicle config.

    Args:
        function (Callable[[], object]): a builder.

    Returns:
        bool: whether the return annotation is a `DroneConfig` class.
    """
    returned = inspect.signature(function, eval_str=True).return_annotation
    return isinstance(returned, type) and issubclass(returned, DroneConfig)


def _preset_builders() -> dict[str, Callable[[], DroneConfig]]:
    """Finds every public vehicle preset builder in ``presets.py``.

    Returns:
        dict[str, Callable[[], DroneConfig]]: the builders by function name.
    """
    return {
        name: _vehicle_builder(function)
        for name, function in _public_builders().items()
        if _returns_a_vehicle(function)
    }


def _vehicle_builder(function: Callable[[], object]) -> Callable[[], DroneConfig]:
    """Wraps a preset builder so that its result is typed as a vehicle config.

    Args:
        function (Callable[[], object]): a builder that returns a vehicle.

    Returns:
        Callable[[], DroneConfig]: a builder that checks and returns it.
    """

    def build() -> DroneConfig:
        """Builds the preset.

        Returns:
            DroneConfig: the preset.
        """
        config = function()
        assert isinstance(config, DroneConfig)
        return config

    return build


def _pool_builders() -> dict[str, Callable[[], object]]:
    """Finds every public vehicle pool builder in ``presets.py``.

    A pool is a tuple of vehicle configs or randomizers. Its round trip is
    covered by the env config that takes it as its default `vehicle_pool`.

    Returns:
        dict[str, Callable[[], object]]: the builders by function name.
    """
    return {
        name: function
        for name, function in _public_builders().items()
        if not _returns_a_vehicle(function)
    }


def _env_config_classes(module_prefix: str) -> list[type[ClassConfig]]:
    """Finds every concrete env config class of one env layer.

    Args:
        module_prefix (str): the package of the layer, e.g. ``PyFlyt.gymnasium_envs``.

    Returns:
        list[type[ClassConfig]]: the env configs that can be instantiated.
    """
    # the classes exist only once the layer is imported
    importlib.import_module(module_prefix)
    return [
        cls
        for cls in _library_subclasses(BaseEnvConfig)
        if cls.__module__.startswith(module_prefix) and not inspect.isabstract(cls)
    ]


def _fleet() -> AviaryConfig:
    """Builds an aviary that holds every preset at once, in a wind, among obstacles.

    Returns:
        AviaryConfig: one vehicle per preset builder, spaced along x, and one
            obstacle of each shape.
    """
    return AviaryConfig(
        drones=tuple(
            build().with_pose(start_pos=(5.0 * index, 0.0, 10.0))
            for index, build in enumerate(_preset_builders().values())
        ),
        wind=GustWindConfig(intensity=(0.5, 0.5, 0.2), mean_velocity=(1.0, 0.0, 0.0)),
        obstacles=(
            ObstacleSpec(shape="box", position=(0.0, 5.0, 1.0)),
            ObstacleSpec(
                shape="cylinder",
                position=(5.0, 5.0, 1.5),
                half_extents=(0.2, 0.2, 1.5),
            ),
            ObstacleSpec(
                shape="sphere",
                position=(10.0, 5.0, 1.0),
                half_extents=(0.3, 0.3, 0.3),
                rgba=(1.0, 0.0, 0.0, 1.0),
            ),
        ),
    )


def _randomized_fleet() -> Randomizer[AviaryConfig]:
    """Builds a randomizer over the whole fleet: the deepest tree there is.

    Returns:
        Randomizer[AviaryConfig]: the fleet with one rule per distribution.
    """
    return Randomizer[AviaryConfig](
        base=_fleet(),
        rules={
            "physics_hz": ChoiceConfig(choices=(240.0, 480.0)),
            "world_scale": UniformConfig(low=1.0, high=2.0),
            "wind.time_constant": ScaledConfig(low=0.5, high=2.0),
            "drones.0.rotors.rotors.*.max_rpm": ShiftedConfig(low=-100.0, high=100.0),
            "drones.0.rotational_drag_coef": NormalConfig(mean=1e-4, std=1e-5),
        },
    )


def _randomized_env() -> QuadXHoverEnvConfig:
    """Builds an env config that carries a randomizer.

    Returns:
        QuadXHoverEnvConfig: the hover task with a randomized vehicle.
    """
    return QuadXHoverEnvConfig(
        vehicle_pool=(
            Randomizer[MultirotorConfig](
                base=presets.quadx_cf2x(),
                rules={"rotors.rotors.*.max_rpm": ScaledConfig(low=0.9, high=1.1)},
            ),
        )
    )


def _mixed_pool_env() -> QuadXHoverEnvConfig:
    """Builds an env config whose vehicle pool mixes plain vehicles and randomizers.

    Returns:
        QuadXHoverEnvConfig: the hover task over five entries of four frames.
    """
    rules: dict[str, DistributionConfig] = {
        "rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1)
    }
    return QuadXHoverEnvConfig(
        vehicle_pool=(
            presets.QUADX_CF2X,
            Randomizer[MultirotorConfig](base=presets.HEX_X, rules=rules),
            presets.OCT_X,
            Randomizer[MultirotorConfig](base=presets.Y6, rules=rules),
            presets.COAX_X8,
        )
    )


def _wind_randomized_env() -> QuadXHoverEnvConfig:
    """Builds an env config that carries a wind randomizer.

    Returns:
        QuadXHoverEnvConfig: the hover task with a new gust every episode.
    """
    return QuadXHoverEnvConfig(
        wind_randomizer=Randomizer[AnyWindFieldConfig](
            base=GustWindConfig(intensity=(1.0, 1.0, 0.0)),
            rules={"intensity.0": ScaledConfig(low=0.5, high=1.5)},
        )
    )


def _sample_factory(sample: ClassConfig) -> Callable[[], FrozenModel]:
    """Makes a factory that rebuilds a sample from its own field values.

    Args:
        sample (ClassConfig): the sample config.

    Returns:
        Callable[[], FrozenModel]: builds a fresh, equal config on every call.
    """
    return lambda: type(sample)(
        **{name: getattr(sample, name) for name in sample.model_fields_set}
    )


def _discover() -> dict[str, Callable[[], FrozenModel]]:
    """Collects one factory per config under test, keyed by ``kind:name``.

    A factory, not a config, so a test can build the same config twice.

    Returns:
        dict[str, Callable[[], FrozenModel]]: the cases.
    """
    cases: dict[str, Callable[[], FrozenModel]] = {}
    for name, build in _preset_builders().items():
        cases[f"preset:{name}"] = build
    for sample in _FAMILY_SAMPLES:
        kind = "wind" if isinstance(sample, WindFieldConfig) else "distribution"
        cases[f"{kind}:{sample.variant}"] = _sample_factory(sample)
    for cls in _env_config_classes("PyFlyt.gymnasium_envs"):
        cases[f"gym_env:{cls.__name__}"] = cls
    for cls in _env_config_classes("PyFlyt.pettingzoo_envs"):
        cases[f"pz_env:{cls.__name__}"] = cls
    cases["aviary:fleet"] = _fleet
    cases["randomizer:fleet"] = _randomized_fleet
    cases["gym_env:randomized"] = _randomized_env
    cases["gym_env:mixed_pool"] = _mixed_pool_env
    cases["gym_env:wind_randomized"] = _wind_randomized_env
    cases["gym_env:rocket_landing_wind"] = _rocket_landing_wind_config
    return cases


_CASES = _discover()
_CASE_IDS = list(_CASES)

# the leaf sweep re-validates the config once per leaf; the fleets have more
# than a thousand leaves, all of them already swept through the presets
_LEAF_CASE_IDS = [
    pytest.param(
        case_id,
        marks=pytest.mark.slow if case_id.endswith(":fleet") else (),
    )
    for case_id in _CASE_IDS
]


# ===========================================================================
# tree helpers
# ===========================================================================


def _leaves(node: object, path: Path = ()) -> Iterator[tuple[Path, object]]:
    """Walks a ``model_dump()`` payload down to its scalar values.

    Args:
        node (object): the payload, or a part of it.
        path (Path): where `node` sits in the payload.

    Yields:
        tuple[Path, object]: the path and the value of each scalar.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, (*path, key))
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            yield from _leaves(value, (*path, index))
    else:
        yield path, node


def _dict_paths(node: object, path: Path = ()) -> Iterator[Path]:
    """Finds every dict in a ``model_dump()`` payload.

    Args:
        node (object): the payload, or a part of it.
        path (Path): where `node` sits in the payload.

    Yields:
        Path: the path of each dict, the payload itself first.
    """
    if isinstance(node, dict):
        yield path
        for key, value in node.items():
            yield from _dict_paths(value, (*path, key))
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            yield from _dict_paths(value, (*path, index))


def _with_value(node: object, path: Path, value: object) -> object:
    """Returns a copy of a payload with the value at one path replaced.

    A path one key past an existing dict adds that key.

    Args:
        node (object): the payload, or a part of it.
        path (Path): where to put `value`, relative to `node`.
        value (object): the new value.

    Returns:
        object: the changed copy; `node` is left as it was.
    """
    if not path:
        return value
    head, rest = path[0], path[1:]
    if isinstance(node, dict):
        return {**node, head: _with_value(node.get(head), rest, value)}
    assert isinstance(node, (list, tuple)) and isinstance(head, int)
    items = list(node)
    items[head] = _with_value(items[head], rest, value)
    return items


def _changed(path: Path, value: object) -> object:
    """Picks a different value of the same type for a leaf.

    Args:
        path (Path): where the leaf sits.
        value (object): the current value.

    Returns:
        object: a different value, or `value` itself where no change is
            possible (a ``variant`` discriminator, ``None``, an infinite float).
    """
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value * 1.5 + 0.25
    if isinstance(value, str) and path[-1] != "variant":
        return value + "_changed"
    return value


def _class_tree(node: object) -> object:
    """Maps a config tree to the concrete class of every config in it.

    Equality already compares the classes of nested models; this states the
    recovery of the concrete subclasses as its own, readable assertion.

    Args:
        node (object): a model, a container of models, or a scalar.

    Returns:
        object: the same structure with each model replaced by
            ``(class, {field: subtree})`` and each scalar by ``None``.
    """
    if isinstance(node, pydantic.BaseModel):
        # pydantic gives a parametrized generic its own class; name its origin
        origin = type(node).__pydantic_generic_metadata__["origin"]
        return (
            origin if origin is not None else type(node),
            {
                name: _class_tree(getattr(node, name))
                for name in type(node).model_fields
            },
        )
    if isinstance(node, dict):
        return {key: _class_tree(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [_class_tree(value) for value in node]
    return None


def _models(node: object) -> Iterator[pydantic.BaseModel]:
    """Walks a config tree and yields every model in it.

    Args:
        node (object): a model, a container of models, or a scalar.

    Yields:
        pydantic.BaseModel: the model itself, then each nested model.
    """
    if isinstance(node, pydantic.BaseModel):
        yield node
        for name in type(node).model_fields:
            yield from _models(getattr(node, name))
    elif isinstance(node, dict):
        for value in node.values():
            yield from _models(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _models(value)


def _assert_same(restored: FrozenModel, original: FrozenModel) -> None:
    """Asserts that a restored config is the original in every observable way.

    Args:
        restored (FrozenModel): the config that came back.
        original (FrozenModel): the config that went in.
    """
    assert restored is not original
    assert restored == original
    assert restored.hash == original.hash
    assert _class_tree(restored) == _class_tree(original)


# ===========================================================================
# 1. discovery cannot silently go empty
# ===========================================================================


def test_discovery_finds_at_least_the_known_configs():
    """Each kind of config is discovered at least as often as when this was written."""
    kinds = [case_id.split(":")[0] for case_id in _CASE_IDS]
    roots = _family_roots()

    assert len(roots) >= _MIN_FAMILY_ROOTS, [root.__name__ for root in roots]
    assert len(_preset_builders()) >= _MIN_PRESET_BUILDERS
    assert kinds.count("preset") >= _MIN_PRESET_BUILDERS
    assert kinds.count("wind") >= _MIN_WIND_CONFIGS
    assert kinds.count("distribution") >= _MIN_DISTRIBUTION_CONFIGS
    # the randomized env is an extra case on top of the discovered defaults
    assert kinds.count("gym_env") - 1 >= _MIN_GYM_ENV_CONFIGS
    assert kinds.count("pz_env") >= _MIN_PZ_ENV_CONFIGS


def test_every_preset_constant_comes_from_a_builder():
    """A module-level preset is the output of a public builder, so it is covered."""
    built = [build() for build in _preset_builders().values()]
    constants = {
        name: value
        for name, value in vars(presets).items()
        if isinstance(value, DroneConfig)
    }

    assert len(constants) >= _MIN_PRESET_BUILDERS
    for name, constant in constants.items():
        assert constant in built, f"presets.{name} has no public builder"

    pools = {
        name: value
        for name, value in vars(presets).items()
        if name.isupper() and not name.startswith("_") and isinstance(value, tuple)
    }
    assert pools, "presets.py holds no vehicle pool"
    built_pools = [build() for build in _pool_builders().values()]
    for name, pool in pools.items():
        assert pool in built_pools, f"presets.{name} has no public builder"


@pytest.mark.parametrize("root", [WindFieldConfig, DistributionConfig])
def test_every_wind_and_distribution_variant_has_a_sample(root: type[ClassConfig]):
    """A new wind field or distribution fails here until it has a sample."""
    sampled = {type(sample) for sample in _FAMILY_SAMPLES}
    missing = [cls.__name__ for cls in _members(root) if cls not in sampled]

    assert not missing, f"add a sample to _FAMILY_SAMPLES for {missing}"


def test_every_other_family_variant_is_inside_a_preset():
    """Components, mixers, controllers and vehicles are covered through the presets."""
    in_presets = {type(model) for model in _models(_fleet())}
    sampled_roots = (WindFieldConfig, DistributionConfig)

    covered = 0
    for root in _family_roots():
        if root in sampled_roots:
            continue
        # a family may have no member of its own (`ModeControllerConfig` is an
        # extension point for users), so the floor is on the total
        members = _members(root)
        covered += len(members)
        missing = [cls.__name__ for cls in members if cls not in in_presets]
        assert not missing, f"no preset holds a {root.__name__} of class {missing}"
    assert covered >= _MIN_PRESET_COVERED_VARIANTS


# ===========================================================================
# 2. round-trips: Python, JSON, and through the family root
# ===========================================================================


@pytest.mark.parametrize("case_id", _CASE_IDS)
def test_python_round_trip(case_id: str):
    """``model_validate(model_dump())`` gives back an equal config with the same hash."""
    config = _CASES[case_id]()

    _assert_same(type(config).model_validate(config.model_dump()), config)


@pytest.mark.parametrize("case_id", _CASE_IDS)
def test_json_round_trip(case_id: str):
    """``model_validate_json(model_dump_json())`` gives back the same config.

    The JSON text is plain: nested configs are objects with a ``variant``
    string, and the concrete class of every one of them is recovered.
    """
    config = _CASES[case_id]()
    document = config.model_dump_json()

    _assert_same(type(config).model_validate_json(document), config)
    # the text is standard JSON, and loading it as plain data works as well
    _assert_same(type(config).model_validate(json.loads(document)), config)


@pytest.mark.parametrize(
    "case_id",
    [
        case_id
        for case_id in _CASE_IDS
        if case_id.split(":")[0] in ("preset", "wind", "distribution")
    ],
)
def test_family_root_resolves_plain_json(case_id: str):
    """``Root.resolve`` finds the concrete class from the ``variant`` in plain JSON."""
    config = _CASES[case_id]()
    assert isinstance(config, ClassConfig)
    root = type(config).__variant_root__
    assert root is not None and root is not type(config)

    restored = root.resolve(json.loads(config.model_dump_json()))

    assert type(restored) is type(config)
    _assert_same(restored, config)


def test_aviary_recovers_every_nested_variant_from_plain_json():
    """A fleet loaded from JSON holds the concrete vehicle, component and wind classes."""
    fleet = _fleet()
    assert len({type(drone) for drone in fleet.drones}) >= 5

    restored = AviaryConfig.model_validate_json(fleet.model_dump_json())

    assert [type(drone) for drone in restored.drones] == [
        type(drone) for drone in fleet.drones
    ]
    assert type(restored.wind) is GustWindConfig
    # no nested config fell back to its family root
    roots = set(_family_roots())
    assert not [model for model in _models(restored) if type(model) in roots]
    _assert_same(restored, fleet)


def test_randomizer_recovers_base_and_rules_from_plain_json():
    """A randomizer loaded from JSON holds its base tree and concrete distributions."""
    randomizer = _randomized_fleet()

    restored = Randomizer[AviaryConfig].model_validate_json(
        randomizer.model_dump_json()
    )

    assert {type(rule) for rule in restored.rules.values()} == set(
        _members(DistributionConfig)
    )
    _assert_same(restored, randomizer)


@pytest.mark.parametrize("parametrized", [False, True])
def test_randomizer_of_a_family_member_round_trips_through_json(parametrized: bool):
    """`Randomizer(base=...)` and `Randomizer[X](base=...)` both survive JSON."""
    rules: dict[str, DistributionConfig] = {
        "rotors.rotors.*.max_rpm": ScaledConfig(low=0.9, high=1.1)
    }
    if parametrized:
        randomizer = Randomizer[MultirotorConfig](base=presets.QUADX_CF2X, rules=rules)
    else:
        randomizer = Randomizer(base=presets.QUADX_CF2X, rules=rules)

    restored = type(randomizer).model_validate_json(randomizer.model_dump_json())

    assert type(restored.base) is MultirotorConfig
    assert restored == randomizer
    assert restored.hash == randomizer.hash


# ===========================================================================
# 3. hashing
# ===========================================================================


@pytest.mark.parametrize("case_id", _CASE_IDS)
def test_hash_is_stable_across_fresh_constructions(case_id: str):
    """Two separately built configs of the same content have the same hash."""
    first, second = _CASES[case_id](), _CASES[case_id]()

    assert first is not second
    assert first == second
    assert first.hash == second.hash


def test_hash_is_stable_across_processes():
    """Another interpreter, with another string hash seed, computes the same hashes."""
    builders = _preset_builders()
    script = (
        "import json; from PyFlyt.core.vehicles import presets; "
        f"print(json.dumps({{n: getattr(presets, n)().hash for n in {list(builders)}}}))"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONHASHSEED": "12345"},
    )

    assert result.returncode == 0, result.stderr
    # pybullet prints a banner on import; the hashes are the last line
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {
        name: build().hash for name, build in builders.items()
    }


@pytest.mark.parametrize("case_id", _LEAF_CASE_IDS)
def test_hash_changes_with_any_single_leaf(case_id: str):
    """Changing one leaf of a config, wherever it is in the tree, changes the hash.

    Every scalar of the dump is changed in turn. A change that validation
    rejects (a constraint) or absorbs (a unit vector is normalized back) makes
    no new config and is skipped; every other change must give a new hash.
    """
    config = _CASES[case_id]()
    payload = config.model_dump()
    leaves = list(_leaves(payload))

    changed_paths: list[Path] = []
    for path, value in leaves:
        new_value = _changed(path, value)
        if new_value == value:
            continue
        try:
            candidate = type(config).model_validate(
                _with_value(payload, path, new_value)
            )
        except pydantic.ValidationError:
            continue
        if candidate == config:
            continue
        assert candidate.hash != config.hash, f"hash ignores {path}"
        changed_paths.append(path)

    # the sweep must really have changed something: at least half of the leaves
    assert changed_paths
    assert len(changed_paths) >= len(leaves) // 2, changed_paths


# ===========================================================================
# 4. JSON schema
# ===========================================================================


@pytest.mark.parametrize("case_id", _CASE_IDS)
@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_json_schema_generates(case_id: str, mode: pydantic.json_schema.JsonSchemaMode):
    """Every config class describes itself as a JSON schema that names its fields."""
    config_class = type(_CASES[case_id]())

    schema = config_class.model_json_schema(mode=mode)

    assert set(schema["properties"]) == set(config_class.model_fields)
    # the schema is itself plain JSON
    assert json.loads(json.dumps(schema)) == schema


# ===========================================================================
# 5. immutability and strictness
# ===========================================================================


@pytest.mark.parametrize("case_id", _CASE_IDS)
def test_assigning_any_field_raises(case_id: str):
    """No field of any config in the tree can be reassigned, even to its own value."""
    config = _CASES[case_id]()

    for model in _models(config):
        assert isinstance(model, FrozenModel), type(model).__name__
        for name in type(model).model_fields:
            with pytest.raises(pydantic.ValidationError, match="frozen"):
                setattr(model, name, getattr(model, name))


@pytest.mark.parametrize("case_id", _CASE_IDS)
def test_unknown_field_raises_at_every_level(case_id: str):
    """A key that is not a field is rejected wherever it is put in the tree."""
    config = _CASES[case_id]()
    payload = config.model_dump()

    for path in _dict_paths(payload):
        with pytest.raises(pydantic.ValidationError, match="not_a_field"):
            type(config).model_validate(_with_value(payload, (*path, "not_a_field"), 0))


# ===========================================================================
# 6. legacy parameter files
# ===========================================================================


def test_no_unread_vehicle_yaml_ships_with_the_package() -> None:
    """The presets are the one source of vehicle parameters; no YAML ships beside them."""
    models = pathlib.Path(presets.__file__).parents[2] / "models" / "vehicles"
    assert models.is_dir()
    assert sorted(path.name for path in models.rglob("*.yaml")) == []


# ===========================================================================
# 7. pickle and multiprocessing
# ===========================================================================

_PICKLE_PROTOCOLS = range(2, pickle.HIGHEST_PROTOCOL + 1)

# the cases that hold a parametrized generic class, which plain `pickle` could
# not store before, and one of each other kind stay in the fast tier
_PICKLE_FAST_CASES = {
    "preset:quadx_cf2x",
    "wind:power_law_wind",
    "distribution:uniform",
    "gym_env:QuadXHoverEnvConfig",
    "pz_env:MAQuadXHoverEnvConfig",
    "randomizer:fleet",
    "gym_env:randomized",
    "gym_env:mixed_pool",
    "gym_env:wind_randomized",
    "gym_env:rocket_landing_wind",
}
_PICKLE_CASE_IDS = slow_except(
    _CASE_IDS,
    [index for index, case_id in enumerate(_CASE_IDS) if case_id in _PICKLE_FAST_CASES],
)


def _exact_classes(node: object) -> list[type]:
    """Lists the exact class of every config in a tree, parametrized generics included.

    Args:
        node (object): a model, a container of models, or a scalar.

    Returns:
        list[type]: the class of each model, in walk order.
    """
    return [type(model) for model in _models(node)]


class _Reduced:
    """Pickles as a given reduce tuple, to write a tampered config payload.

    Args:
        reduced (tuple[object, ...]): what ``__reduce__`` returns.
    """

    def __init__(self, reduced: tuple[object, ...]) -> None:
        """Stores the reduce tuple.

        Args:
            reduced (tuple[object, ...]): what ``__reduce__`` returns.
        """
        self.reduced = reduced

    def __reduce__(self) -> tuple[object, ...]:
        """Returns the stored reduce tuple.

        Returns:
            tuple[object, ...]: the stored reduce tuple.
        """
        return self.reduced


def _tampered(config: FrozenModel, updates: dict[str, object]) -> bytes:
    """Pickles a config with some of its stored field values changed.

    Args:
        config (FrozenModel): the config to pickle.
        updates (dict[str, object]): stored field values to add or change.

    Returns:
        bytes: the pickle.
    """
    rebuild, (ref, fields) = config.__reduce__()
    return pickle.dumps(_Reduced((rebuild, (ref, {**fields, **updates}))))


def test_discovery_includes_the_parametrized_generics():
    """The pickle sweep holds a `Randomizer[...]` of a vehicle, an aviary and a wind."""
    origins = {
        (type(model).__pydantic_generic_metadata__["origin"], type(model))
        for case_id in _PICKLE_FAST_CASES
        for model in _models(_CASES[case_id]())
    }
    parametrized = {cls for origin, cls in origins if origin is Randomizer}
    assert len(parametrized) >= 3, parametrized


@pytest.mark.parametrize("case_id", _PICKLE_CASE_IDS)
def test_pickle_round_trip(case_id: str):
    """Every protocol gives back an equal, frozen config with the same exact classes."""
    config = _CASES[case_id]()
    for protocol in _PICKLE_PROTOCOLS:
        restored = pickle.loads(pickle.dumps(config, protocol=protocol))

        _assert_same(restored, config)
        assert _exact_classes(restored) == _exact_classes(config)
        assert restored.model_fields_set == config.model_fields_set
        name = next(iter(type(restored).model_fields))
        with pytest.raises(pydantic.ValidationError, match="frozen"):
            setattr(restored, name, getattr(restored, name))


@pytest.mark.parametrize(
    "build", list(_pool_builders().values()), ids=list(_pool_builders())
)
def test_pickle_round_trip_of_a_vehicle_pool(build: Callable[[], object]):
    """A preset vehicle pool (``MORPHOLOGY_FRAMES``) pickles to an equal pool."""
    pool = build()
    assert isinstance(pool, tuple)
    for protocol in _PICKLE_PROTOCOLS:
        restored = pickle.loads(pickle.dumps(pool, protocol=protocol))
        assert restored == pool
        assert [model.hash for model in restored] == [model.hash for model in pool]
        assert _exact_classes(restored) == _exact_classes(pool)


@pytest.mark.parametrize(
    "case_id",
    ["randomizer:fleet", "gym_env:mixed_pool", "gym_env:rocket_landing_wind"],
)
def test_copy_and_cloudpickle_keep_the_config(case_id: str):
    """``copy.copy``, ``copy.deepcopy`` and ``cloudpickle`` give back the same config."""
    config = _CASES[case_id]()
    for restored in (
        copy.deepcopy(config),
        cloudpickle.loads(cloudpickle.dumps(config)),
    ):
        _assert_same(restored, config)
        assert _exact_classes(restored) == _exact_classes(config)
    shallow = copy.copy(config)
    assert shallow == config and shallow.hash == config.hash


def test_pickle_loads_in_a_fresh_process():
    """A new interpreter loads a pickled parametrized randomizer with its hash."""
    config = _rocket_landing_wind_config()
    script = (
        "import pickle, sys; config = pickle.loads(sys.stdin.buffer.read()); "
        "print(config.hash); print(type(config.wind_randomizer).__name__)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        input=pickle.dumps(config),
        capture_output=True,
        check=True,
    )
    assert config.wind_randomizer is not None
    assert result.stdout.decode().splitlines() == [
        config.hash,
        type(config.wind_randomizer).__name__,
    ]


def test_unpickling_rejects_an_unknown_field():
    """Loading validates: a payload with a field the class does not declare raises."""
    config = _rocket_landing_wind_config()
    with pytest.raises(pydantic.ValidationError, match="not_a_field"):
        pickle.loads(_tampered(config, {"not_a_field": 0}))

    randomizer = config.wind_randomizer
    assert randomizer is not None
    with pytest.raises(pydantic.ValidationError, match="matches no field"):
        pickle.loads(
            _tampered(
                randomizer,
                {"rules": {"no_such_path": UniformConfig(low=0.0, high=1.0)}},
            )
        )


def test_unpickling_keeps_the_validated_value_of_a_coerced_field():
    """A stored value that validation changes (a list, a non-unit vector) is not kept."""
    rotor = RotorSpec(link_id=0, thrust_coef=1.0, torque_coef=0.1, max_rpm=100.0)
    restored = pickle.loads(_tampered(rotor, {"thrust_unit": [0.0, 0.0, 2.0]}))
    assert restored.thrust_unit == (0.0, 0.0, 1.0)
    assert type(restored.thrust_unit) is tuple


def test_pickle_keeps_a_unit_vector_bit_identical():
    """A unit vector that a second normalization would change pickles unchanged."""
    rng = np.random.default_rng(0)
    rotor = None
    for _ in range(100):
        x, y, z = rng.normal(size=3)
        draft = RotorSpec(
            link_id=0,
            thrust_coef=1.0,
            torque_coef=0.1,
            max_rpm=100.0,
            thrust_unit=(float(x), float(y), float(z)),
        )
        if draft.replace({"thrust_unit": draft.thrust_unit}) != draft:
            rotor = draft
            break
    assert rotor is not None, "no unit vector changes when normalized again"

    for protocol in _PICKLE_PROTOCOLS:
        restored = pickle.loads(pickle.dumps(rotor, protocol=protocol))
        assert restored.thrust_unit == rotor.thrust_unit
        assert restored.hash == rotor.hash


@pytest.mark.slow
@pytest.mark.parametrize(
    ("env_id", "config"),
    [
        ("PyFlyt/QuadX-Hover-v5", _randomized_env()),
        ("PyFlyt/Rocket-Landing-Wind-v0", None),
    ],
    ids=["quadx_hover_randomized", "rocket_landing_wind"],
)
def test_gymnasium_make_runs_in_a_spawned_async_vector_env(
    env_id: str, config: None | EnvConfig[DroneConfig]
):
    """Two envs from ``gymnasium.make`` step in ``spawn`` workers; the configs come back."""
    make = functools.partial(gym.make, f"PyFlyt.gymnasium_envs:{env_id}", config=config)
    made = gym.make(env_id, config=config)
    assert isinstance(made.unwrapped, PyFlytBaseEnv)
    expected = made.unwrapped.config
    made.close()
    envs = gym.vector.AsyncVectorEnv([make, make], context="spawn")
    try:
        envs.reset(seed=0)
        envs.action_space.seed(0)
        for _ in range(5):
            envs.step(envs.action_space.sample())
        configs = envs.get_attr("config")
        assert len(configs) == 2
        for worker_config in configs:
            assert worker_config == expected
            assert worker_config.hash == expected.hash
            assert _exact_classes(worker_config) == _exact_classes(expected)
    finally:
        envs.close()
