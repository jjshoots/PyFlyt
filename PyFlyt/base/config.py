"""The config instance pattern: serializable specs that instantiate live objects.

Every configurable thing in PyFlyt is expressed as a pair of classes:

- a **Config** — a pydantic model carrying all parameters, with an
  ``instantiate()`` factory method. Configs are pure data: serializable,
  hashable, and the *only* input to construction.
- an **Instance** — the live object, whose ``__init__`` takes exactly that
  config (plus, for simulation objects, a runtime context).

Polymorphic families (drones, components, wind fields, ...) declare
``__variant_family__ = True`` on their base config; every subclass is then
automatically registered under a ``variant`` string derived from its class
name, enabling round-tripping through ``model_dump()`` / ``resolve()``.

Example::

    class ComponentConfig(ClassConfig):
        __variant_family__ = True
        __registry_module__ = "PyFlyt.core.components._registry"

    class RotorsConfig(ComponentConfig):  # variant == "rotors", auto-registered
        ...

    RotorsConfig(...)                                    # build a member directly
    ComponentConfig.resolve({"variant": "rotors", ...})  # a RotorsConfig, from a dict

A family root itself is never constructed: ``ComponentConfig(...)`` raises a
``TypeError`` that points to the member class and to ``resolve``.

All config data — :class:`ClassConfig` and the plain per-element models it
holds (specs, gains, randomizers) — derives from :class:`FrozenModel`: fields
cannot be reassigned after construction and unknown fields are rejected. A
modified config is derived with :meth:`FrozenModel.replace`, which re-validates.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from functools import cached_property
from importlib import import_module
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict
from typing_extensions import Self, TypeIs

from PyFlyt.base._narrowing import is_tuple
from PyFlyt.base.auto_variant import register_auto_variant, resolve_variant_class
from PyFlyt.base.hashing import hash_basemodel
from PyFlyt.base.types import StrictStr


class FrozenModel(BaseModel):
    """The shared base of all config data: immutable, and strict about fields.

    - ``frozen=True``: assigning to a field after construction raises.
    - ``extra="forbid"``: an unknown field raises instead of being dropped, so
      a typo in a field name cannot silently fall back to a default.
    - ``ser_json_inf_nan="constants"``: an infinite or NaN float is written to
      JSON as ``Infinity``, ``-Infinity`` or ``NaN`` (what Python's ``json``
      writes), so it loads back. Pydantic's default writes ``null``, which a
      float field then rejects. The content hash is over the Python dump and
      does not depend on this.

    Immutability is what makes the cached :attr:`hash` sound. A frozen pydantic
    model is only as immutable as its field values, so a sequence-valued field
    is declared as :data:`~PyFlyt.base.types.FrozenSequence`, which stores a
    tuple; do not declare a ``list`` field. A ``dict`` field (the rules of a
    ``Randomizer``) can still be mutated in place. Do not do that; derive a
    new config with :meth:`replace`.

    A model pickles as its class and the fields it was given, and unpickles
    through validation (:meth:`__reduce__`). This also covers a parametrized
    generic class such as ``Randomizer[MultirotorConfig]``, which ``pickle``
    cannot find by its name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")

    @cached_property
    def hash(self) -> str:
        """A stable SHA-256 content hash identifying this model.

        Computed once per object. ``cached_property`` stores the digest in the
        instance ``__dict__`` directly, which the frozen ``__setattr__`` does
        not intercept; pydantic excludes it from fields, equality and dumps.

        Returns:
            str: hex digest.
        """
        return hash_basemodel(self)

    def replace(self, updates: Mapping[str, object]) -> Self:
        """Derives a modified copy, validated like a freshly constructed model.

        This is the one way to change a config. The current field values are
        overlaid with ``updates`` and passed through the concrete class's own
        validation, so field constraints, model validators and
        ``extra="forbid"`` all apply. Every untouched field keeps the very
        value it had (nested models stay the same objects, so polymorphic
        variants keep their concrete class, and a ``UnitVec3`` is not
        normalized a second time), so ``cfg.replace({})`` has ``cfg``'s hash;
        the result is always ``type(self)``.

        A nested model field takes a model, not a dict: to change one field of
        it, write ``cfg.replace({"x": cfg.x.replace({...})})``.

        Args:
            updates (Mapping[str, object]): new values keyed by field name.

        Returns:
            Self: a new model of the same concrete class.

        Raises:
            TypeError: if a dict is given for a field that holds a model.
        """
        fields = type(self).model_fields
        for name, value in updates.items():
            if isinstance(value, Mapping) and isinstance(
                getattr(self, name, None), FrozenModel
            ):
                raise TypeError(
                    f"`replace` got a dict for the nested model field `{name}`; a "
                    "dict would rebuild it from its class defaults and reset the "
                    "fields it does not name. Pass a model instead: "
                    f'`cfg.replace({{"{name}": cfg.{name}.replace({{...}})}})`.'
                )
        current = {name: getattr(self, name) for name in self.model_fields_set}
        replaced = type(self).model_validate({**current, **updates})
        # validation may re-run a lossy normalization (`UnitVec3`) on a value
        # that is already normalized; keep every untouched field bit-identical
        for name in fields:
            if name not in updates:
                replaced.__dict__[name] = self.__dict__[name]
        return replaced

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[ModelClassRef, dict[str, object]], FrozenModel],
        tuple[ModelClassRef, dict[str, object]],
    ]:
        """Pickles the model as its class and the fields it was given.

        Pydantic's default pickles the class by its qualified name and writes
        the instance ``__dict__`` back without validation. A parametrized
        generic class (``Randomizer[MultirotorConfig]``) has a name that no
        module holds, so that fails. Here the class is stored by reference,
        or as its generic origin and type arguments (:class:`ParametrizedClass`),
        and :func:`_unpickle` validates the fields with the concrete class, so
        an unknown field or a bad value raises. Nested models pickle the same
        way. ``copy.copy`` and ``copy.deepcopy`` use pydantic's own hooks and
        do not come here.

        Returns:
            tuple[Callable[[ModelClassRef, dict[str, object]], FrozenModel], tuple[ModelClassRef, dict[str, object]]]:
                the function that rebuilds the model, and its arguments: the
                class reference and the values of the fields that were set.
        """
        fields = {
            name: self.__dict__[name]
            for name in type(self).model_fields
            if name in self.model_fields_set
        }
        return _unpickle, (_class_ref(type(self)), fields)

    def model_copy(
        self, *, update: Mapping[str, object] | None = None, deep: bool = False
    ) -> Self:
        """Copies the model, dropping the cached content hash from the copy.

        Pydantic copies the instance ``__dict__``, which is where
        ``cached_property`` keeps :attr:`hash`, and ``update=`` writes fields
        without validation and regardless of ``frozen``. Without this override
        such a copy would report the original's hash. Prefer :meth:`replace`,
        which validates; this exists only so that :attr:`hash` cannot be stale.

        Args:
            update (None | Mapping[str, object]): field values to change on the
                copy, unvalidated.
            deep (bool): whether to deep-copy.

        Returns:
            Self: the copied model.
        """
        copied = super().model_copy(update=update, deep=deep)
        copied.__dict__.pop("hash", None)
        return copied


class ParametrizedClass(FrozenModel):
    """A parametrized generic model class, as data that ``pickle`` can store.

    Pydantic names a class such as ``Randomizer[MultirotorConfig]`` by its
    parameters, and no module holds that name, so ``pickle`` cannot find it.
    This records the generic origin and the type arguments instead;
    :func:`_class_from_ref` subscripts the origin again, and pydantic returns
    its cached class for the same arguments. It is a pickle record, not a
    config: it has no ``hash`` use and no JSON form.

    Attributes:
        origin (type[BaseModel]): the unparametrized generic class.
        args (tuple[object, ...]): the type arguments; a parametrized model
            class among them is itself a ``ParametrizedClass``.
    """

    origin: type[BaseModel]
    args: tuple[object, ...]


ModelClassRef = type[BaseModel] | ParametrizedClass
"""A model class as ``pickle`` can store it: the class, or its parametrization."""


def _class_ref(cls: type[BaseModel]) -> ModelClassRef:
    """Describes a model class so that ``pickle`` can store it.

    Args:
        cls (type[BaseModel]): the concrete model class.

    Returns:
        ModelClassRef: ``cls`` itself, or its origin and type arguments if it
            is a parametrized generic class.
    """
    metadata = cls.__pydantic_generic_metadata__
    origin = metadata["origin"]
    if origin is None:
        return cls
    args: tuple[object, ...] = tuple(_arg_ref(arg) for arg in metadata["args"])
    return ParametrizedClass(origin=origin, args=args)


def _arg_ref(arg: object) -> object:
    """Describes one type argument so that ``pickle`` can store it.

    Args:
        arg (object): a type argument of a parametrized generic class.

    Returns:
        object: the class reference of a model class, else ``arg`` itself.
    """
    if _is_model_class(arg):
        return _class_ref(arg)
    return arg


def _is_model_class(arg: object) -> TypeIs[type[BaseModel]]:
    """Checks for a pydantic model class.

    Args:
        arg (object): the value to check.

    Returns:
        TypeIs[type[BaseModel]]: whether ``arg`` is a model class.
    """
    return isinstance(arg, type) and issubclass(arg, BaseModel)


def _class_from_ref(ref: ModelClassRef) -> type[BaseModel]:
    """Finds the model class that :func:`_class_ref` described.

    Args:
        ref (ModelClassRef): the stored class reference.

    Returns:
        type[BaseModel]: the model class.

    Raises:
        TypeError: if subscripting the origin does not give a model class.
    """
    if not isinstance(ref, ParametrizedClass):
        return ref
    args = tuple(
        _class_from_ref(arg) if isinstance(arg, ParametrizedClass) else arg
        for arg in ref.args
    )
    # pydantic types the arguments as classes, but an `Annotated` alias such as
    # `AnyVariant(...)` is a valid argument too
    cls = ref.origin.__class_getitem__(args)  # pyright: ignore[reportArgumentType]
    if not isinstance(cls, type):
        raise TypeError(f"{ref.origin.__name__}{list(args)} is not a model class.")
    return cls


def _agrees(stored: object, validated: object) -> bool:
    """Checks that a stored field value is its validated value up to rounding.

    Validation can change the last bits of a float that it computes again: a
    :data:`~PyFlyt.base.types.UnitVec3` is divided by its norm on each pass.
    A value agrees when it has the same type and shape as the validated one
    and each float is within a relative ``1e-12`` of it.

    Args:
        stored (object): the value from the pickle.
        validated (object): the value that validation made from it.

    Returns:
        bool: whether ``stored`` can be kept in place of ``validated``.
    """
    if stored is validated:
        return True
    if type(stored) is not type(validated):
        return False
    if isinstance(stored, float) and isinstance(validated, float):
        return math.isclose(stored, validated, rel_tol=1e-12, abs_tol=0.0)
    if is_tuple(stored) and is_tuple(validated):
        return len(stored) == len(validated) and all(
            _agrees(a, b) for a, b in zip(stored, validated)
        )
    return stored == validated


def _unpickle(ref: ModelClassRef, fields: dict[str, object]) -> FrozenModel:
    """Rebuilds a pickled model through validation.

    The fields go through the concrete class's ``model_validate``, so
    ``extra="forbid"``, strict types, field constraints and model validators
    all apply: an unknown field or a bad value raises. A field then keeps its
    pickled value where that agrees with the validated value up to float
    rounding (:func:`_agrees`), as :meth:`FrozenModel.replace` keeps an
    untouched field, so the model and its hash are bit-identical to the
    pickled one; anything else keeps the validated value.

    Args:
        ref (ModelClassRef): the stored class reference.
        fields (dict[str, object]): the values of the fields that were set.

    Returns:
        FrozenModel: the rebuilt model, of the pickled class.

    Raises:
        TypeError: if the class reference is not a ``FrozenModel`` class.
    """
    cls = _class_from_ref(ref)
    if not issubclass(cls, FrozenModel):
        raise TypeError(f"{cls.__name__} is not a FrozenModel.")
    restored = cls.model_validate(fields)
    for name, value in fields.items():
        if _agrees(value, restored.__dict__[name]):
            restored.__dict__[name] = value
    return restored


_FAMILY_ROOTS: list[type[ClassConfig]] = []
"""Every variant family root defined so far, in definition order."""


class ClassConfig(FrozenModel):
    """A base config that returns a live object upon instantiation.

    Subclasses may declare, in their class body:

    - ``__variant_family__ = True`` — makes this class the root of a new
      polymorphic family: it receives a fresh ``__registry__``, a ``variant``
      field, and ``resolve()`` dispatch on ``variant``. The root itself
      cannot be constructed.
    - ``__registry_module__ = "pkg.mod"`` — dotted path of an import-trigger
      module, lazily imported to populate the registry on a lookup miss.
    - ``__variant_abstract__ = True`` — skips auto-registration for an
      intermediate base class that should never be constructed by variant.
    """

    __variant_root__: ClassVar[type[ClassConfig] | None] = None
    __registry__: ClassVar[dict[str, type[ClassConfig]]]
    __registry_module__: ClassVar[str | None] = None

    def __init_subclass__(cls) -> None:
        """Wires up variant-family machinery for every config subclass.

        Class keyword arguments (pydantic's inline ``ConfigDict`` overrides)
        are deliberately not accepted: the model config of all config data is
        fixed by :class:`FrozenModel`.
        """
        super().__init_subclass__()
        if cls.__dict__.get("__variant_family__", False):
            # this class roots a new family: fresh registry + a `variant` field
            cls.__registry__ = {}
            cls.__variant_root__ = cls
            cls.__annotations__["variant"] = StrictStr
            cls.variant = ""  # pyright: ignore[reportAttributeAccessIssue]
            _FAMILY_ROOTS.append(cls)
        elif cls.__variant_root__ is not None and not cls.__dict__.get(
            "__variant_abstract__", False
        ):
            register_auto_variant(cls, cls.__registry__)

    def __new__(cls, **data: object) -> Self:
        """Refuses to construct a variant family root.

        A root holds only the fields its members share, so constructing it
        cannot describe a real object. The keyword-only signature mirrors
        pydantic's own ``BaseModel.__init__(**data)``, which receives the
        same arguments.

        Args:
            **data (object): the constructor's keyword arguments, unvalidated.

        Returns:
            Self: a new, not yet validated, instance of a non-root class.

        Raises:
            TypeError: if ``cls`` is a variant family root.
        """
        if cls.__variant_root__ is cls:
            raise TypeError(
                f"{cls.__name__} is a variant family root and cannot be "
                "constructed. Construct a member class (e.g. "
                f"{next(iter(cls.__registry__.values()), cls).__name__}(...)), or "
                f"load a dict that has a `variant` key with {cls.__name__}.resolve(data)."
            )
        return super().__new__(cls)

    @classmethod
    def resolve(cls, data: Mapping[str, object]) -> Self:
        """Deserializes a dict polymorphically via the family registry.

        This is the correct way to load a serialized config when only the
        family root is known: ``model_validate`` on the root validates
        against the root's own fields and raises on the member's fields.
        Called on a family member, it also checks that the variant is that
        member or one of its subclasses. Called on :class:`ClassConfig`
        itself, it finds the family whose registry holds the variant, so a
        config of any family loads without naming its root.

        Args:
            data (Mapping[str, object]): a ``model_dump()``-shaped mapping
                containing a ``variant`` key.

        Returns:
            Self: a validated instance of the concrete config subclass.

        Raises:
            TypeError: if this class is not part of a variant family, or the
                variant is registered to a class that is not a ``cls``.
            ValueError: if no family registers the variant.
        """
        variant = str(data.get("variant", ""))
        family: type[ClassConfig] = _owning_root(variant) if cls is ClassConfig else cls
        if family.__variant_root__ is None:
            raise TypeError(f"{cls.__name__} is not part of a variant family.")
        return resolve_variant_class(cls, variant, family=family).model_validate(data)

    @abstractmethod
    def instantiate(self, *args: Any, **kwargs: Any) -> Any:
        """Instantiates the live object this config describes.

        Domain base configs narrow this signature (e.g. components take a
        ``DroneContext``) and its return type. The kernel cannot know a
        domain's runtime arguments or its live class, so this is the one
        deliberately gradual signature: ``(*args: Any, **kwargs: Any) -> Any``
        is what lets a type checker accept every narrower override. Do not
        copy it into a concrete class.

        Args:
            *args (Any): domain-specific runtime arguments.
            **kwargs (Any): domain-specific runtime arguments.

        Returns:
            Any: the instantiated object.
        """
        raise NotImplementedError


def _owning_root(variant: str) -> type[ClassConfig]:
    """Finds the one variant family root whose registry holds ``variant``.

    On a miss, imports every root's ``__registry_module__`` and retries once.

    Args:
        variant (str): the variant discriminator.

    Returns:
        type[ClassConfig]: the family root that registers ``variant``.

    Raises:
        ValueError: if no family, or more than one, registers ``variant``.
    """
    owners = [root for root in _FAMILY_ROOTS if variant in root.__registry__]
    if not owners:
        for root in list(_FAMILY_ROOTS):
            if root.__registry_module__:
                import_module(root.__registry_module__)
        owners = [root for root in _FAMILY_ROOTS if variant in root.__registry__]
    if len(owners) != 1:
        found = ", ".join(root.__name__ for root in owners) or "no family"
        raise ValueError(
            f"Cannot tell which config family the variant '{variant}' belongs "
            f"to ({found} registers it). Load it with the family root's "
            "`resolve`, or parametrize the generic that holds it (e.g. "
            "`Randomizer[MultirotorConfig]`)."
        )
    return owners[0]


class ClassInstance(ABC):
    """A live object constructed from a :class:`ClassConfig`.

    A subclass's ``__init__`` takes its config (narrowed to its own config
    class) plus its runtime context as explicit parameters, and calls
    ``super().__init__(config)``.
    """

    def __init__(self, config: ClassConfig) -> None:
        """Initializes the instance from its config.

        The base stores nothing: a subclass keeps its config as a narrowed
        ``self.config: XConfig = config``.

        Args:
            config (ClassConfig): the config describing this instance.
        """
