"""Domain randomization over config trees.

Because a config is the *only* input to construction, randomizing a config
randomizes everything downstream — DR is complete by construction. A
:class:`Randomizer` pairs a base config with a set of ``field_path ->
distribution`` rules and produces freshly sampled configs:

>>> import numpy as np
>>> from PyFlyt.base.randomize import Randomizer, ScaledConfig, UniformConfig
>>> from PyFlyt.core.vehicles.presets import quadx_cf2x
>>> rand = Randomizer(
...     base=quadx_cf2x(),
...     rules={
...         "rotors.rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1),
...         "rotors.rotors.*.max_rpm": ScaledConfig(low=0.95, high=1.05),
...         "rotational_drag_coef": UniformConfig(low=0.0, high=2e-4),
...     },
... )
>>> sampled = rand.sample(np.random.default_rng(0))
>>> type(sampled).__name__
'MultirotorConfig'
>>> sampled.rotors.rotors[0].thrust_coef != rand.base.rotors.rotors[0].thrust_coef
True

Field paths are dotted and follow the field names of the config tree, with
``*`` matching every element of a sequence. In the example the vehicle's
``rotors`` field holds a ``RotorsConfig``, whose own ``rotors`` field is the
sequence of per-rotor specs, hence ``"rotors.rotors.*.thrust_coef"``. Sampling
walks the base's ``model_dump()``, replaces every matched leaf, and
re-validates through the config's own (polymorphic) machinery, so nested
variant subconfigs round-trip correctly.

Distributions form the :class:`DistributionConfig` variant family, so a
randomizer is itself serializable and hashable — the randomization *is* part
of the experiment's identity.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np
from pydantic import Field, field_validator, model_validator
from typing_extensions import Self

from PyFlyt.base._narrowing import is_dict, is_list, is_tuple
from PyFlyt.base.config import ClassConfig, FrozenModel
from PyFlyt.base.types import FrozenSequence, PositiveFloat

T = TypeVar("T", bound=ClassConfig)

# Reason for `Any`: `_matched_leaves` returns `(container, key)` slots into a
# `model_dump()` tree. A container is a list (indexed by int) or a dict
# (indexed by str), and which one is known only per slot, so no static type
# makes `container[key]` checkable. The `Any` is confined to this alias.
_DumpContainer = Any
"""A ``list`` or ``dict`` node of a ``model_dump()`` tree, indexable by its key."""


class DistributionConfig(ClassConfig):
    """Family root for scalar sampling distributions.

    A distribution's live form is itself (it is pure data with a ``sample``
    method), so ``instantiate`` returns ``self``; subclasses implement
    ``sample``.
    """

    __variant_family__ = True
    __registry_module__ = "PyFlyt.base.randomize"

    def instantiate(self) -> DistributionConfig:
        """Returns self — a distribution config is its own live form.

        Returns:
            DistributionConfig: this config.
        """
        return self

    @abstractmethod
    def sample(self, np_random: np.random.Generator, base: object) -> float:
        """Draws one sample for a field.

        Args:
            np_random (np.random.Generator): the simulation's generator.
            base (object): the field's current (base-config) value; used by
                relative distributions, ignored by absolute ones.

        Returns:
            float: the sampled value.
        """
        raise NotImplementedError


def _as_scalar(base: object, name: str) -> float:
    """Coerces a base value to a float, or raises a clear error.

    Args:
        base (object): the base-config value at a randomized path.
        name (str): the distribution name, for the error message.

    Returns:
        float: the value as a float.
    """
    if isinstance(base, (int, float)):
        return float(base)
    raise TypeError(
        f"{name} randomizes scalar fields, but the field's base value is "
        f"{type(base).__name__} ({base!r}). Target a scalar leaf, e.g. "
        "`rotors.rotors.*.thrust_coef` rather than `rotors.rotors.*.thrust_unit`."
    )


class BoundedDistributionConfig(DistributionConfig):
    """Intermediate base for distributions drawing from ``U(low, high)``.

    Attributes:
        low (float): lower bound.
        high (float): upper bound; must not be below ``low``.
    """

    __variant_abstract__ = True

    low: float
    high: float

    @model_validator(mode="after")
    def _check_bounds_ordered(self) -> Self:
        """Rejects an inverted interval.

        Returns:
            Self: the validated config.
        """
        if self.low > self.high:
            raise ValueError(
                f"`low` must not exceed `high`, got low={self.low}, high={self.high}."
            )
        return self


class UniformConfig(BoundedDistributionConfig):
    """Absolute uniform sample in ``[low, high]`` (ignores the base value).

    Attributes:
        low (float): lower bound.
        high (float): upper bound.
    """

    def sample(self, np_random: np.random.Generator, base: object) -> float:
        """Draws ``U(low, high)``.

        Args:
            np_random (np.random.Generator): the generator.
            base (object): unused.

        Returns:
            float: the sampled value.
        """
        return float(np_random.uniform(self.low, self.high))


class NormalConfig(DistributionConfig):
    """Absolute normal sample ``N(mean, std)`` (ignores the base value).

    Attributes:
        mean (float): distribution mean.
        std (PositiveFloat): standard deviation.
    """

    mean: float
    std: PositiveFloat

    def sample(self, np_random: np.random.Generator, base: object) -> float:
        """Draws ``N(mean, std)``.

        Args:
            np_random (np.random.Generator): the generator.
            base (object): unused.

        Returns:
            float: the sampled value.
        """
        return float(np_random.normal(self.mean, self.std))


class ScaledConfig(BoundedDistributionConfig):
    """Multiplies the base value by a factor drawn from ``U(low, high)``.

    Attributes:
        low (float): lower factor bound.
        high (float): upper factor bound.
    """

    def sample(self, np_random: np.random.Generator, base: object) -> float:
        """Draws ``base * U(low, high)``.

        Args:
            np_random (np.random.Generator): the generator.
            base (object): the base value to scale.

        Returns:
            float: the sampled value.
        """
        return _as_scalar(base, "ScaledConfig") * float(
            np_random.uniform(self.low, self.high)
        )


class ShiftedConfig(BoundedDistributionConfig):
    """Adds an offset drawn from ``U(low, high)`` to the base value.

    Attributes:
        low (float): lower offset bound.
        high (float): upper offset bound.
    """

    def sample(self, np_random: np.random.Generator, base: object) -> float:
        """Draws ``base + U(low, high)``.

        Args:
            np_random (np.random.Generator): the generator.
            base (object): the base value to shift.

        Returns:
            float: the sampled value.
        """
        return _as_scalar(base, "ShiftedConfig") + float(
            np_random.uniform(self.low, self.high)
        )


class ChoiceConfig(DistributionConfig):
    """Uniformly picks one of a fixed set of values (ignores the base value).

    Attributes:
        choices (FrozenSequence[float]): the candidate values; at least one.
    """

    choices: FrozenSequence[float] = Field(min_length=1)

    def sample(self, np_random: np.random.Generator, base: object) -> float:
        """Uniformly picks a value from ``choices``.

        Args:
            np_random (np.random.Generator): the generator.
            base (object): unused.

        Returns:
            float: the chosen value.
        """
        return float(self.choices[int(np_random.integers(len(self.choices)))])


if TYPE_CHECKING:
    AnyDistributionConfig = DistributionConfig
else:
    from PyFlyt.base.auto_variant import AnyVariant

    AnyDistributionConfig = AnyVariant(DistributionConfig)


def _matched_leaves(
    data: object, segments: Sequence[str]
) -> list[tuple[_DumpContainer, int | str]]:
    """Finds every ``(container, key)`` a dotted path with ``*`` resolves to.

    Args:
        data (object): the (sub)tree of a ``model_dump()`` payload.
        segments (Sequence[str]): remaining path segments.

    Returns:
        list[tuple[_DumpContainer, int | str]]: (container, key) pairs whose
            leaf the path selects. ``container[key]`` is assignable unless
            the container is a tuple; see :func:`_thawed`.
    """
    head, rest = segments[0], segments[1:]

    # descend one level, collecting the (container, key) slots to visit
    slots: list[tuple[_DumpContainer, int | str]] = []
    if is_list(data) or is_tuple(data):
        if head == "*":
            slots.extend((data, i) for i in range(len(data)))
        elif head.lstrip("-").isdigit() and -len(data) <= int(head) < len(data):
            slots.append((data, int(head)))
    elif is_dict(data):
        if head != "*" and head in data:
            slots.append((data, head))

    if not rest:
        return slots

    matches: list[tuple[_DumpContainer, int | str]] = []
    for container, key in slots:
        matches.extend(_matched_leaves(container[key], rest))
    return matches


def _thawed(data: object) -> object:
    """Copies a ``model_dump()`` tree with every tuple turned into a list.

    Sequence-valued config fields are tuples, so that a frozen config is
    immutable all the way down; a dump therefore holds tuples, which cannot
    take a sampled value. Validation coerces the lists back.

    Args:
        data (object): the (sub)tree of a ``model_dump()`` payload.

    Returns:
        object: the same tree, with lists in place of tuples.
    """
    if is_dict(data):
        return {key: _thawed(value) for key, value in data.items()}
    if is_list(data) or is_tuple(data):
        return [_thawed(value) for value in data]
    return data


class Randomizer(FrozenModel, Generic[T]):
    """Samples fresh configs from a base config and per-field distributions.

    The randomizer is typed by its base config, so the sampled config is that
    exact type — ``Randomizer[MultirotorConfig].sample(...)`` returns a
    ``MultirotorConfig``. It is a plain serializable model; its inherited
    ``hash`` (over the base and the rules) identifies the randomization.

    Attributes:
        base (T): the config all samples derive from.
        rules (dict[str, AnyDistributionConfig]): dotted field paths (``*``
            matches every list element) mapped to their sampling distribution.
    """

    base: T
    rules: dict[str, AnyDistributionConfig]

    @field_validator("base", mode="before")
    @classmethod
    def _resolve_unbound_base(cls, value: object) -> object:
        """Loads a dumped ``base`` polymorphically when ``T`` is unbound.

        An unparametrized ``Randomizer`` types ``base`` as the bound,
        :class:`ClassConfig`, which has no fields of its own; a dumped base
        is therefore loaded through the family that registers its
        ``variant``. A parametrized ``Randomizer[XConfig]`` validates
        against ``XConfig`` as usual.

        Args:
            value (object): the raw ``base`` input.

        Returns:
            object: the loaded config, or ``value`` unchanged.
        """
        unbound = not isinstance(cls.model_fields["base"].annotation, type)
        if unbound and is_dict(value):
            return ClassConfig.resolve({str(key): item for key, item in value.items()})
        return value

    @model_validator(mode="after")
    def _check_rule_paths_match(self) -> Self:
        """Rejects a rule whose path matches no field of the base config.

        A path that matches nothing is almost always a typo, and a silent
        no-op is the worst DR failure mode.

        Returns:
            Self: the validated randomizer.
        """
        data = self.base.model_dump()
        for path in self.rules:
            if not _matched_leaves(data, path.split(".")):
                raise ValueError(
                    f"Randomizer rule path `{path}` in `rules` matches no "
                    f"field in {type(self.base).__name__}."
                )
        return self

    def sample(self, np_random: np.random.Generator) -> T:
        """Produces one randomized config.

        Args:
            np_random (np.random.Generator): the simulation's generator; the
                same seed yields the same sampled config.

        Returns:
            T: a freshly sampled config of the base's type.
        """
        data = _thawed(self.base.model_dump())
        for path, dist in self.rules.items():
            for container, key in _matched_leaves(data, path.split(".")):
                container[key] = dist.sample(np_random, container[key])
        return type(self.base).model_validate(data)
