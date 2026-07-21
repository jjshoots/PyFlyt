"""Domain randomization over config trees.

Because a config is the *only* input to construction, randomizing a config
randomizes everything downstream — DR is complete by construction. A
:class:`Randomizer` pairs a base config with a set of ``field_path ->
distribution`` rules and produces freshly sampled configs:

    rand = Randomizer(
        base=QUADX_CF2X,
        rules={
            "rotors.*.thrust_coef": ScaledConfig(low=0.9, high=1.1),
            "rotors.*.max_rpm": ScaledConfig(low=0.95, high=1.05),
            "rotational_drag_coef": UniformConfig(low=0.0, high=2e-4),
        },
    )
    sampled = rand.sample(np_random)     # a new MultirotorConfig

Field paths are dotted, with ``*`` matching every element of a list (e.g.
``"rotors.*.thrust_coef"``). Sampling walks the base's ``model_dump()``,
replaces every matched leaf, and re-validates through the config's own
(polymorphic) machinery, so nested variant subconfigs round-trip correctly.

Distributions form the :class:`DistributionConfig` variant family, so a
randomizer is itself serializable and hashable — the randomization *is* part
of the experiment's identity.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np
from pydantic import BaseModel

from PyFlyt.base.config import ClassConfig
from PyFlyt.base.types import PositiveFloat

T = TypeVar("T", bound=ClassConfig)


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
    def sample(self, np_random: np.random.Generator, base: Any) -> Any:
        """Draws one sample for a field.

        Args:
            np_random (np.random.Generator): the simulation's generator.
            base (Any): the field's current (base-config) value; used by
                relative distributions, ignored by absolute ones.

        Returns:
            Any: the sampled value.
        """
        raise NotImplementedError


def _as_scalar(base: Any, name: str) -> float:
    """Coerces a base value to a float, or raises a clear error.

    Args:
        base (Any): the base-config value at a randomized path.
        name (str): the distribution name, for the error message.

    Returns:
        float: the value as a float.
    """
    if isinstance(base, (int, float)):
        return float(base)
    raise TypeError(
        f"{name} randomizes scalar fields, but the field's base value is "
        f"{type(base).__name__} ({base!r}). Target a scalar leaf, e.g. "
        "`rotors.*.thrust_coef` rather than `rotors.*.thrust_unit`."
    )


class UniformConfig(DistributionConfig):
    """Absolute uniform sample in ``[low, high]`` (ignores the base value).

    Attributes:
        low (float): lower bound.
        high (float): upper bound.
    """

    low: float
    high: float

    def sample(self, np_random: np.random.Generator, base: Any) -> float:
        """Draws ``U(low, high)``.

        Args:
            np_random (np.random.Generator): the generator.
            base (Any): unused.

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

    def sample(self, np_random: np.random.Generator, base: Any) -> float:
        """Draws ``N(mean, std)``.

        Args:
            np_random (np.random.Generator): the generator.
            base (Any): unused.

        Returns:
            float: the sampled value.
        """
        return float(np_random.normal(self.mean, self.std))


class ScaledConfig(DistributionConfig):
    """Multiplies the base value by a factor drawn from ``U(low, high)``.

    Attributes:
        low (float): lower factor bound.
        high (float): upper factor bound.
    """

    low: float
    high: float

    def sample(self, np_random: np.random.Generator, base: Any) -> float:
        """Draws ``base * U(low, high)``.

        Args:
            np_random (np.random.Generator): the generator.
            base (Any): the base value to scale.

        Returns:
            float: the sampled value.
        """
        return _as_scalar(base, "ScaledConfig") * float(
            np_random.uniform(self.low, self.high)
        )


class ShiftedConfig(DistributionConfig):
    """Adds an offset drawn from ``U(low, high)`` to the base value.

    Attributes:
        low (float): lower offset bound.
        high (float): upper offset bound.
    """

    low: float
    high: float

    def sample(self, np_random: np.random.Generator, base: Any) -> float:
        """Draws ``base + U(low, high)``.

        Args:
            np_random (np.random.Generator): the generator.
            base (Any): the base value to shift.

        Returns:
            float: the sampled value.
        """
        return _as_scalar(base, "ShiftedConfig") + float(
            np_random.uniform(self.low, self.high)
        )


class ChoiceConfig(DistributionConfig):
    """Uniformly picks one of a fixed set of values (ignores the base value).

    Attributes:
        choices (list[float]): the candidate values.
    """

    choices: list[float]

    def sample(self, np_random: np.random.Generator, base: Any) -> float:
        """Uniformly picks a value from ``choices``.

        Args:
            np_random (np.random.Generator): the generator.
            base (Any): unused.

        Returns:
            float: the chosen value.
        """
        return float(self.choices[int(np_random.integers(len(self.choices)))])


if TYPE_CHECKING:
    AnyDistributionConfig = DistributionConfig
else:
    from PyFlyt.base.auto_variant import AnyVariant

    AnyDistributionConfig = AnyVariant(DistributionConfig)


def _matched_leaves(data: Any, segments: list[str]) -> list[tuple[Any, Any]]:
    """Finds every ``(container, key)`` a dotted path with ``*`` resolves to.

    Args:
        data (Any): the (sub)tree of a ``model_dump()`` payload.
        segments (list[str]): remaining path segments.

    Returns:
        list[tuple[Any, Any]]: (container, key) pairs whose leaf the path
            selects; ``container[key]`` is assignable.
    """
    head, rest = segments[0], segments[1:]

    # descend one level, collecting the (child, container, key) triples to visit
    to_visit: list[tuple[Any, Any, Any]] = []
    if head == "*":
        if not isinstance(data, list):
            return []
        for i in range(len(data)):
            to_visit.append((data[i], data, i))
    elif isinstance(data, list):
        if not (head.lstrip("-").isdigit()):
            return []
        idx = int(head)
        if -len(data) <= idx < len(data):
            to_visit.append((data[idx], data, idx))
    elif isinstance(data, dict) and head in data:
        to_visit.append((data[head], data, head))

    if not rest:
        return [(container, key) for _, container, key in to_visit]

    matches: list[tuple[Any, Any]] = []
    for child, _, _ in to_visit:
        matches.extend(_matched_leaves(child, rest))
    return matches


class Randomizer(BaseModel, Generic[T]):
    """Samples fresh configs from a base config and per-field distributions.

    The randomizer is typed by its base config, so the sampled config is that
    exact type — ``Randomizer[MultirotorConfig].sample(...)`` returns a
    ``MultirotorConfig``. It is a plain serializable model; its ``hash`` (via
    the base and the rules) identifies the randomization.

    Attributes:
        base (T): the config all samples derive from.
        rules (dict[str, AnyDistributionConfig]): dotted field paths (``*``
            matches every list element) mapped to their sampling distribution.
    """

    base: T
    rules: dict[str, AnyDistributionConfig]

    def model_post_init(self, context: Any, /) -> None:
        """Validates that every rule path matches at least one field.

        A path that matches nothing is almost always a typo, and a silent
        no-op is the worst DR failure mode.

        Args:
            context (Any): pydantic context, unused.
        """
        data = self.base.model_dump()
        for path in self.rules:
            if not _matched_leaves(data, path.split(".")):
                raise ValueError(
                    f"Randomizer rule path {path!r} matches no field in "
                    f"{type(self.base).__name__}."
                )

    def sample(self, np_random: np.random.Generator) -> T:
        """Produces one randomized config.

        Args:
            np_random (np.random.Generator): the simulation's generator; the
                same seed yields the same sampled config.

        Returns:
            T: a freshly sampled config of the base's type.
        """
        data = self.base.model_dump()
        for path, dist in self.rules.items():
            for container, key in _matched_leaves(data, path.split(".")):
                container[key] = dist.sample(np_random, container[key])
        return type(self.base).model_validate(data)

    @property
    def hash(self) -> str:
        """A stable content hash of this randomizer.

        Returns:
            str: hex digest over the base and rules.
        """
        from PyFlyt.base.hashing import hash_basemodel

        return hash_basemodel(self)
