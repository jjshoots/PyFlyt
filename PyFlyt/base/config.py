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

    class RotorConfig(ComponentConfig):   # variant == "rotor", auto-registered
        ...

    ComponentConfig(variant="rotor", ...)      # dispatches to RotorConfig
    ComponentConfig.resolve({"variant": "rotor", ...})  # ditto, from a dict
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property
from typing import Any, ClassVar

from pydantic import BaseModel, StrictStr

from PyFlyt.base.auto_variant import register_auto_variant, resolve_variant_class
from PyFlyt.base.hashing import hash_basemodel


class ClassConfig(BaseModel):
    """A base config that returns a live object upon instantiation.

    Subclasses may declare, in their class body:

    - ``__variant_family__ = True`` — makes this class the root of a new
      polymorphic family: it receives a fresh ``__registry__``, a ``variant``
      field, and constructor/``resolve()`` dispatch on ``variant``.
    - ``__registry_module__ = "pkg.mod"`` — dotted path of an import-trigger
      module, lazily imported to populate the registry on a lookup miss.
    - ``__variant_abstract__ = True`` — skips auto-registration for an
      intermediate base class that should never be constructed by variant.
    """

    __variant_root__: ClassVar[type[ClassConfig] | None] = None
    __registry__: ClassVar[dict[str, type[ClassConfig]]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Wires up variant-family machinery for every config subclass.

        Args:
            **kwargs (Any): forwarded to ``super().__init_subclass__``.
        """
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("__variant_family__", False):
            # this class roots a new family: fresh registry + a `variant` field
            cls.__registry__ = {}
            cls.__variant_root__ = cls
            cls.__annotations__["variant"] = StrictStr
            cls.variant = ""  # pyright: ignore[reportAttributeAccessIssue]
        elif cls.__variant_root__ is not None and not cls.__dict__.get(
            "__variant_abstract__", False
        ):
            register_auto_variant(cls, cls.__registry__)

    def __new__(cls, **data: Any):
        """Dispatches family-root construction to the subclass named by `variant`.

        Args:
            **data (Any): the constructor's keyword arguments.

        Returns:
            ClassConfig: an instance of the appropriate config class.
        """
        if cls.__variant_root__ is cls:
            variant = data.get("variant")
            if not variant:
                raise ValueError(
                    f"{cls.__name__} is a variant family root; constructing it "
                    "directly requires a `variant` field."
                )
            subcls = resolve_variant_class(cls, variant)
            return subcls(**data)
        return super().__new__(cls)

    @classmethod
    def resolve(cls, data: dict[str, Any]) -> ClassConfig:
        """Deserializes a dict polymorphically via the family registry.

        This is the correct way to load a serialized config when only the
        family root is known — ``model_validate`` on the root would validate
        against the root's schema and silently drop subclass fields.

        Args:
            data (dict[str, Any]): a ``model_dump()``-shaped dict containing a
                ``variant`` key.

        Returns:
            ClassConfig: a validated instance of the concrete config subclass.
        """
        if cls.__variant_root__ is None:
            raise TypeError(f"{cls.__name__} is not part of a variant family.")
        subcls = resolve_variant_class(cls.__variant_root__, data.get("variant", ""))
        return subcls.model_validate(data)

    @abstractmethod
    def instantiate(self, *args: Any, **kwargs: Any) -> Any:
        """Instantiates the live object this config describes.

        Domain base configs narrow this signature (e.g. components take a
        ``DroneContext``).

        Args:
            *args (Any): domain-specific runtime arguments.
            **kwargs (Any): domain-specific runtime arguments.

        Returns:
            Any: the instantiated object.
        """
        raise NotImplementedError

    @cached_property
    def hash(self) -> str:
        """A stable SHA-256 content hash identifying this config.

        Returns:
            str: hex digest.
        """
        return hash_basemodel(self)

    def model_copy(self, *, update=None, deep: bool = False):
        """Copies the config, invalidating any cached content hash.

        ``cached_property`` values live in ``__dict__`` and would otherwise be
        carried into the copy, so a ``model_copy(update=...)`` mutation would
        report the *original*'s hash. The copy recomputes lazily.

        Args:
            update (None | dict): field values to change on the copy.
            deep (bool): whether to deep-copy.

        Returns:
            ClassConfig: the copied config.
        """
        copied = super().model_copy(update=update, deep=deep)
        copied.__dict__.pop("hash", None)
        return copied


class ClassInstance(ABC):
    """A live object constructed from a :class:`ClassConfig`."""

    @abstractmethod
    def __init__(self, config: ClassConfig, *args: Any, **kwargs: Any) -> None:
        """Initializes the instance from its config.

        Args:
            config (ClassConfig): the config describing this instance.
            *args (Any): domain-specific runtime arguments.
            **kwargs (Any): domain-specific runtime arguments.
        """
        raise NotImplementedError
