"""Automatic variant registration for polymorphic config families.

A *variant family* is a set of config subclasses discriminated by a ``variant``
string that is derived automatically from each subclass's name
(``MultirotorConfig`` -> ``"multirotor"``). The machinery here is deliberately
metaclass-timing sensitive: :func:`register_auto_variant` must be called from
``__init_subclass__`` so that rewriting ``cls.__annotations__["variant"]`` to a
``Literal`` happens *before* pydantic's ``ModelMetaclass`` finishes collecting
the class's fields.
"""

from __future__ import annotations

import importlib
import re
from typing import TYPE_CHECKING, Annotated, Literal, TypeVar

from pydantic import BeforeValidator, SerializeAsAny

from PyFlyt.base._narrowing import is_dict

if TYPE_CHECKING:
    from PyFlyt.base.config import ClassConfig

_T = TypeVar("_T", bound="ClassConfig")


class ConfigRegistrationError(ValueError):
    """Raised when a config subclass cannot be registered in its family."""


def _camel_to_snake(name: str) -> str:
    """Converts CamelCase to snake_case.

    Args:
        name (str): CamelCase name.

    Returns:
        str: snake_case name.
    """
    name = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def derive_variant(cls_name: str) -> str:
    """Derives the variant string for a config class name.

    ``MultirotorConfig`` -> ``"multirotor"``, ``QuadXConfig`` -> ``"quad_x"``.

    Args:
        cls_name (str): the class's ``__name__``.

    Returns:
        str: the derived variant discriminator.
    """
    return _camel_to_snake(cls_name.removesuffix("Config"))


def register_auto_variant(cls: type, registry: dict[str, type]) -> None:
    """Derives a variant from the class name, narrows its type, and registers it.

    Must be called from ``__init_subclass__`` before pydantic's
    ``ModelMetaclass.__new__`` finishes processing the child class's fields, so
    that the ``variant`` field's annotation rewrite is picked up without a
    ``model_rebuild()``.

    Args:
        cls (type): the config subclass being defined.
        registry (dict[str, type]): the family registry to register into.

    Raises:
        ConfigRegistrationError: if a different class (another module or
            qualified name) already holds the derived variant.
    """
    derived = derive_variant(cls.__name__)
    cls.__annotations__["variant"] = Literal[derived]
    cls.variant = derived  # pyright: ignore[reportAttributeAccessIssue]
    previous = registry.get(derived)
    if previous is not None and (
        previous.__module__ != cls.__module__
        or previous.__qualname__ != cls.__qualname__
    ):
        raise ConfigRegistrationError(
            f"Variant '{derived}' is already registered by "
            f"{registry[derived].__module__}.{registry[derived].__qualname__}; "
            f"rename {cls.__module__}.{cls.__qualname__}."
        )
    # the same definition run again (a re-run notebook cell, a reloaded module)
    # replaces its earlier registration
    registry[derived] = cls


def resolve_variant_class(
    base_cls: type[_T],
    variant: str,
    registry_module: str | None = None,
    family: type[ClassConfig] | None = None,
) -> type[_T]:
    """Looks up a variant's config class in a family's registry.

    On a registry miss, lazily imports ``registry_module`` (an import-trigger
    module that imports every subclass of the family) and retries once.

    Args:
        base_cls (type[_T]): the family root class, or a member of the family
            that the variant must be (a subclass of).
        variant (str): the variant discriminator to resolve.
        registry_module (None | str): dotted module path to lazily import on a
            registry miss; defaults to the family's ``__registry_module__``.
        family (None | type[ClassConfig]): the family whose registry is
            searched, when ``base_cls`` is not in it (``ClassConfig`` itself);
            defaults to ``base_cls``.

    Returns:
        type[_T]: the registered config subclass.

    Raises:
        ValueError: if no class is registered under ``variant``.
        TypeError: if the registered class is not a ``base_cls``.
    """
    owner = family or base_cls
    registry = owner.__registry__
    subcls = registry.get(variant)
    if subcls is None:
        registry_module = registry_module or owner.__registry_module__
        if registry_module:
            importlib.import_module(registry_module)
            subcls = registry.get(variant)
    if subcls is None:
        raise ValueError(
            f"Unknown variant '{variant}' for {owner.__name__}. "
            f"Available variants: {sorted(registry)}."
        )
    if not issubclass(subcls, base_cls):
        raise TypeError(
            f"Variant '{variant}' is {subcls.__name__}, which is not a "
            f"{base_cls.__name__}."
        )
    return subcls


class _VariantResolver:
    """The ``BeforeValidator`` that resolves ``{"variant": ...}`` dicts.

    It is a module-level class, not a closure, so that the ``AnyVariant``
    annotation that holds it can be pickled, and two resolvers of one family
    compare equal. A parametrized generic config class, such as
    ``Randomizer[AnyWindFieldConfig]``, is pickled by its origin and its type
    arguments (``PyFlyt.base.config``), and this annotation is one of them;
    the equality lets pydantic return its cached class for it on load.

    Attributes:
        base_cls (type[ClassConfig]): the family root class.
        registry_module (None | str): dotted module path for lazy registration.
    """

    def __init__(
        self, base_cls: type[ClassConfig], registry_module: str | None
    ) -> None:
        """Stores the family root and its registry module.

        Args:
            base_cls (type[ClassConfig]): the family root class.
            registry_module (None | str): dotted module path for lazy
                registration.
        """
        self.base_cls = base_cls
        self.registry_module = registry_module

    def __call__(self, v: object) -> object:
        """Loads a dict that has a ``variant`` key as its member class.

        Args:
            v (object): the raw field input.

        Returns:
            object: the loaded member config, or ``v`` unchanged.
        """
        if is_dict(v) and "variant" in v:
            subcls = resolve_variant_class(
                self.base_cls, str(v["variant"]), self.registry_module
            )
            return subcls.model_validate(v)
        return v

    def __eq__(self, other: object) -> bool:
        """Compares the family root and the registry module.

        Args:
            other (object): the object to compare.

        Returns:
            bool: whether ``other`` resolves the same family in the same way.
        """
        if not isinstance(other, _VariantResolver):
            return NotImplemented
        return (self.base_cls, self.registry_module) == (
            other.base_cls,
            other.registry_module,
        )

    def __hash__(self) -> int:
        """Hashes the family root and the registry module.

        Returns:
            int: the hash.
        """
        return hash((self.base_cls, self.registry_module))


def AnyVariant(base_cls: type[_T], registry_module: str | None = None) -> type[_T]:
    """Type annotation for a config field accepting any registered variant.

    Wraps the family root in ``SerializeAsAny`` (so ``model_dump()`` emits the
    concrete subclass's fields) plus a ``BeforeValidator`` that dispatches
    incoming dicts to the right subclass via the family registry.

    Use behind a ``TYPE_CHECKING`` guard so static analysis sees the plain base
    class::

        if TYPE_CHECKING:
            AnyComponentConfig = ComponentConfig
        else:
            AnyComponentConfig = AnyVariant(ComponentConfig)

    Args:
        base_cls (type[_T]): the family root class.
        registry_module (None | str): dotted module path for lazy registration;
            defaults to the family root's ``__registry_module__``.

    Returns:
        type[_T]: the annotated field type.
    """
    return Annotated[  # pyright: ignore[reportReturnType]
        SerializeAsAny[base_cls],
        BeforeValidator(_VariantResolver(base_cls, registry_module)),
    ]
