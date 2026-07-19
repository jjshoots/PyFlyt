"""Tests the config-instance kernel in ``PyFlyt.base``.

Covers variant auto-derivation and registration, family-root construction and
``resolve()`` dispatch, ``AnyVariant`` polymorphic fields, stable content
hashing, and the shared field types.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from PyFlyt.base import (
    AnyVariant,
    ClassConfig,
    ClassInstance,
    ConfigRegistrationError,
    derive_variant,
    hash_basemodel,
)
from PyFlyt.base.hashing import _qualified_name, _stable_serialize
from PyFlyt.base.types import UnitVec3, Vec3

# ---------------------------------------------------------------------------
# module-scope variant families used across the read-only tests
# ---------------------------------------------------------------------------


class ComponentConfig(ClassConfig):
    """Family root for a small component family used throughout the tests."""

    __variant_family__ = True

    def instantiate(self, *args: Any, **kwargs: Any) -> Any:
        """Family roots dispatch to subclasses and are never instantiated.

        Args:
            *args (Any): unused runtime arguments.
            **kwargs (Any): unused runtime arguments.

        Returns:
            Any: never returns; always raises.
        """
        raise NotImplementedError


class RotorInstance(ClassInstance):
    """A live object built from a :class:`RotorConfig`."""

    def __init__(self, config: RotorConfig, *args: Any, **kwargs: Any) -> None:
        """Stores the config and any runtime context.

        Args:
            config (RotorConfig): the config describing this instance.
            *args (Any): captured runtime context.
            **kwargs (Any): captured runtime context.
        """
        self.config = config
        self.args = args
        self.kwargs = kwargs


class RotorConfig(ComponentConfig):
    """Concrete rotor variant (``variant == "rotor"``)."""

    thrust: float = 1.0

    def instantiate(self, *args: Any, **kwargs: Any) -> RotorInstance:
        """Builds the live rotor.

        Args:
            *args (Any): forwarded runtime context.
            **kwargs (Any): forwarded runtime context.

        Returns:
            RotorInstance: the live rotor holding this config.
        """
        return RotorInstance(self, *args, **kwargs)


class MotorConfig(ComponentConfig):
    """Concrete motor variant (``variant == "motor"``)."""

    power: float = 2.0

    def instantiate(self, *args: Any, **kwargs: Any) -> Any:
        """Builds a trivial live motor.

        Args:
            *args (Any): unused runtime context.
            **kwargs (Any): unused runtime context.

        Returns:
            Any: an opaque marker object.
        """
        return object()


class BaseWheelConfig(ComponentConfig):
    """Abstract intermediate wheel config that must not be registered."""

    __variant_abstract__ = True

    radius: float = 0.1


class FrontWheelConfig(BaseWheelConfig):
    """Concrete wheel variant reached through an abstract intermediate."""

    def instantiate(self, *args: Any, **kwargs: Any) -> Any:
        """Builds a trivial live wheel.

        Args:
            *args (Any): unused runtime context.
            **kwargs (Any): unused runtime context.

        Returns:
            Any: an opaque marker object.
        """
        return object()


if TYPE_CHECKING:
    AnyComponentConfig = ComponentConfig
else:
    AnyComponentConfig = AnyVariant(ComponentConfig)


class AssemblyConfig(ClassConfig):
    """A standalone (non-family) config holding polymorphic component fields."""

    main: AnyComponentConfig
    parts: list[AnyComponentConfig] = []

    def instantiate(self, *args: Any, **kwargs: Any) -> None:
        """No-op instantiation used only to satisfy the abstract contract.

        Args:
            *args (Any): unused.
            **kwargs (Any): unused.
        """
        return None


class MappingConfig(ClassConfig):
    """A standalone config with a plain dict field, for hash-ordering tests."""

    data: dict[str, int]

    def instantiate(self, *args: Any, **kwargs: Any) -> None:
        """No-op instantiation.

        Args:
            *args (Any): unused.
            **kwargs (Any): unused.
        """
        return None


class GeomConfig(ClassConfig):
    """A standalone config exercising the shared vector field types."""

    direction: UnitVec3
    position: Vec3

    def instantiate(self, *args: Any, **kwargs: Any) -> None:
        """No-op instantiation.

        Args:
            *args (Any): unused.
            **kwargs (Any): unused.
        """
        return None


# ---------------------------------------------------------------------------
# 1. variant auto-derivation
# ---------------------------------------------------------------------------


def test_derive_variant_strips_suffixes_and_snake_cases():
    """Class names become snake_case variants with Config/Output stripped."""
    assert derive_variant("MultirotorConfig") == "multirotor"
    assert derive_variant("QuadXConfig") == "quad_x"
    assert derive_variant("WordErrorRateOutput") == "word_error_rate"
    assert derive_variant("RotorConfig") == "rotor"


# ---------------------------------------------------------------------------
# 2. auto-registration + variant narrowed to a Literal
# ---------------------------------------------------------------------------


def test_subclasses_auto_register():
    """Every concrete subclass is registered under its derived variant."""
    assert ComponentConfig.__registry__["rotor"] is RotorConfig
    assert ComponentConfig.__registry__["motor"] is MotorConfig


def test_variant_field_narrowed_to_literal():
    """A wrong variant string is rejected by the narrowed Literal field."""
    assert RotorConfig().variant == "rotor"
    with pytest.raises(ValidationError):
        RotorConfig(**{"variant": "not_a_rotor"})


# ---------------------------------------------------------------------------
# 3. family-root constructor dispatch
# ---------------------------------------------------------------------------


def test_root_constructor_dispatches_to_subclass():
    """Constructing the root with a variant returns the subclass instance."""
    cfg = ComponentConfig(**{"variant": "rotor", "thrust": 3.0})
    assert type(cfg) is RotorConfig
    assert isinstance(cfg, RotorConfig)
    assert cfg.thrust == 3.0


def test_root_constructor_missing_variant_raises():
    """Constructing a family root without a variant is an error."""
    with pytest.raises(ValueError, match="requires a `variant` field"):
        ComponentConfig()


def test_root_constructor_unknown_variant_lists_available():
    """An unknown variant raises listing the available variants."""
    with pytest.raises(ValueError, match="Unknown variant") as excinfo:
        ComponentConfig(**{"variant": "nope"})
    message = str(excinfo.value)
    assert "rotor" in message
    assert "motor" in message


# ---------------------------------------------------------------------------
# 4. resolve()
# ---------------------------------------------------------------------------


def test_resolve_polymorphic_round_trip():
    """model_dump -> resolve reconstructs an equal concrete instance."""
    cfg = ComponentConfig(**{"variant": "rotor", "thrust": 4.5})
    restored = ComponentConfig.resolve(cfg.model_dump())
    assert type(restored) is RotorConfig
    assert restored == cfg


def test_resolve_on_non_family_raises_type_error():
    """Resolve on a config outside any family is a TypeError."""
    with pytest.raises(TypeError, match="not part of a variant family"):
        GeomConfig.resolve({"direction": (0, 0, 1), "position": (0, 0, 0)})


def test_resolve_from_subclass_dispatches_via_root():
    """Resolve called on a subclass still dispatches through the family root."""
    cfg = ComponentConfig(**{"variant": "motor", "power": 9.0})
    restored = RotorConfig.resolve(cfg.model_dump())
    assert type(restored) is MotorConfig
    assert restored == cfg


# ---------------------------------------------------------------------------
# 5. AnyVariant fields
# ---------------------------------------------------------------------------


def test_any_variant_resolves_single_and_list_dicts():
    """Nested variant dicts resolve to concrete subclasses in every field."""
    asm = AssemblyConfig.model_validate(
        {
            "main": {"variant": "rotor", "thrust": 7.0},
            "parts": [
                {"variant": "rotor", "thrust": 1.0},
                {"variant": "motor", "power": 5.0},
            ],
        }
    )
    assert isinstance(asm.main, RotorConfig)
    assert asm.main.thrust == 7.0
    assert isinstance(asm.parts[0], RotorConfig)
    assert isinstance(asm.parts[1], MotorConfig)


def test_any_variant_passes_through_constructed_instances():
    """Already-constructed config instances pass through untouched."""
    rotor = RotorConfig(thrust=2.5)
    asm = AssemblyConfig(main=rotor, parts=[MotorConfig(power=3.0)])
    assert asm.main is rotor
    assert isinstance(asm.parts[0], MotorConfig)


def test_any_variant_serialize_as_any_preserves_subclass_fields():
    """SerializeAsAny emits the concrete subclass fields through model_dump."""
    asm = AssemblyConfig(main=RotorConfig(thrust=6.0))
    dumped = asm.model_dump()
    assert dumped["main"]["variant"] == "rotor"
    assert dumped["main"]["thrust"] == 6.0


def test_any_variant_full_nested_round_trip():
    """A full nested tree round-trips through model_dump / model_validate."""
    asm = AssemblyConfig(
        main=RotorConfig(thrust=8.0),
        parts=[RotorConfig(thrust=1.0), MotorConfig(power=2.0)],
    )
    restored = AssemblyConfig.model_validate(asm.model_dump())
    assert restored == asm


# ---------------------------------------------------------------------------
# 6. hash
# ---------------------------------------------------------------------------


def test_hash_stable_for_equal_content():
    """Two instances with identical content hash identically."""
    assert RotorConfig(thrust=1.0).hash == RotorConfig(thrust=1.0).hash


def test_hash_changes_with_content():
    """A content change changes the hash."""
    assert RotorConfig(thrust=1.0).hash != RotorConfig(thrust=2.0).hash


def test_hash_insensitive_to_dict_key_order():
    """Dict-field key insertion order does not affect the hash."""
    a = MappingConfig(data={"x": 1, "y": 2, "z": 3})
    b = MappingConfig(data={"z": 3, "y": 2, "x": 1})
    assert a.hash == b.hash


def test_hash_stable_for_nested_config():
    """A config holding a nested config hashes stably across instances."""
    a = AssemblyConfig(main=RotorConfig(thrust=3.0), parts=[MotorConfig(power=1.0)])
    b = AssemblyConfig(main=RotorConfig(thrust=3.0), parts=[MotorConfig(power=1.0)])
    assert a.hash == b.hash


# ---------------------------------------------------------------------------
# 7. hash_basemodel canonicalization
# ---------------------------------------------------------------------------


def _sample_factory() -> int:
    """A callable used as a hashable field value.

    Returns:
        int: a constant.
    """
    return 0


class _HashProbe(BaseModel):
    """A tiny model exercising set and type/callable canonicalization."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tags: set[str]
    factory: Any = None


def test_hash_canonicalizes_sets_deterministically():
    """Sets serialize as sorted lists regardless of construction order."""
    a = _HashProbe(tags={"a", "b", "c"})
    b = _HashProbe(tags={"c", "b", "a"})
    assert hash_basemodel(a) == hash_basemodel(b)
    payload = _stable_serialize(a.model_dump())
    assert payload["tags"] == ["a", "b", "c"]


def test_hash_serializes_type_and_callable_as_qualname():
    """A type or callable field serializes as its module.qualname."""
    payload = _stable_serialize(
        _HashProbe(tags=set(), factory=_sample_factory).model_dump()
    )
    assert payload["factory"] == _qualified_name(_sample_factory)

    type_payload = _stable_serialize(_HashProbe(tags=set(), factory=dict).model_dump())
    assert type_payload["factory"] == "builtins.dict"


# ---------------------------------------------------------------------------
# 8. __variant_abstract__ intermediate classes
# ---------------------------------------------------------------------------


def test_abstract_intermediate_not_registered_but_child_is():
    """An abstract intermediate is skipped; its concrete child is registered."""
    assert "base_wheel" not in ComponentConfig.__registry__
    assert ComponentConfig.__registry__["front_wheel"] is FrontWheelConfig


# ---------------------------------------------------------------------------
# 9. duplicate name in a family vs. reuse across families
# ---------------------------------------------------------------------------


def test_duplicate_variant_in_same_family_raises():
    """A duplicate variant name within one family is a registration error."""

    class DupFamilyConfig(ClassConfig):
        """A throwaway family root defined at function scope."""

        __variant_family__ = True

        def instantiate(self, *args: Any, **kwargs: Any) -> None:
            """No-op.

            Args:
                *args (Any): unused.
                **kwargs (Any): unused.
            """
            return None

    class WidgetConfig(DupFamilyConfig):  # pyright: ignore[reportRedeclaration]
        """First widget registration."""

        def instantiate(self, *args: Any, **kwargs: Any) -> None:
            """No-op.

            Args:
                *args (Any): unused.
                **kwargs (Any): unused.
            """
            return None

    with pytest.raises(ConfigRegistrationError):

        class WidgetConfig(DupFamilyConfig):  # noqa: F811
            """Second widget registration collides on the 'widget' variant."""

            def instantiate(self, *args: Any, **kwargs: Any) -> None:
                """No-op.

                Args:
                    *args (Any): unused.
                    **kwargs (Any): unused.
                """
                return None


def test_same_class_name_in_two_families_is_independent():
    """The same class name registers cleanly in two separate families."""

    class FamilyOneConfig(ClassConfig):
        """First throwaway family root."""

        __variant_family__ = True

        def instantiate(self, *args: Any, **kwargs: Any) -> None:
            """No-op.

            Args:
                *args (Any): unused.
                **kwargs (Any): unused.
            """
            return None

    class FamilyTwoConfig(ClassConfig):
        """Second throwaway family root."""

        __variant_family__ = True

        def instantiate(self, *args: Any, **kwargs: Any) -> None:
            """No-op.

            Args:
                *args (Any): unused.
                **kwargs (Any): unused.
            """
            return None

    class GizmoConfig(FamilyOneConfig):  # pyright: ignore[reportRedeclaration]
        """Gizmo in the first family."""

        def instantiate(self, *args: Any, **kwargs: Any) -> None:
            """No-op.

            Args:
                *args (Any): unused.
                **kwargs (Any): unused.
            """
            return None

    class GizmoConfig(FamilyTwoConfig):  # noqa: F811
        """Gizmo in the second family; independent registry, no collision."""

        def instantiate(self, *args: Any, **kwargs: Any) -> None:
            """No-op.

            Args:
                *args (Any): unused.
                **kwargs (Any): unused.
            """
            return None

    assert "gizmo" in FamilyOneConfig.__registry__
    assert "gizmo" in FamilyTwoConfig.__registry__
    assert (
        FamilyOneConfig.__registry__["gizmo"]
        is not FamilyTwoConfig.__registry__["gizmo"]
    )


# ---------------------------------------------------------------------------
# 10. abstract instantiate is enforced
# ---------------------------------------------------------------------------


def test_concrete_less_subclass_cannot_be_constructed():
    """A subclass that never implements instantiate cannot be constructed."""

    class BrokenFamilyConfig(ClassConfig):
        """A family root that leaves instantiate abstract."""

        __variant_family__ = True

    class BrokenConfig(BrokenFamilyConfig):
        """A concrete-less variant; still abstract, so uninstantiable."""

        value: int = 0

    ctor: type[ClassConfig] = BrokenConfig
    with pytest.raises(TypeError):
        ctor(value=1)


# ---------------------------------------------------------------------------
# 11. shared field types
# ---------------------------------------------------------------------------


def test_unit_vec3_normalizes_and_coerces():
    """UnitVec3 normalizes non-unit input and coerces int tuples."""
    cfg = GeomConfig(direction=(0, 0, 2), position=(1, 2, 3))
    assert cfg.direction == (0.0, 0.0, 1.0)

    coerced = GeomConfig(direction=(0, 0, 1), position=(0, 0, 0))
    assert coerced.direction == (0.0, 0.0, 1.0)
    assert all(isinstance(v, float) for v in coerced.direction)


def test_unit_vec3_rejects_zero_vector():
    """The zero vector cannot be normalized to a unit vector."""
    with pytest.raises(ValidationError):
        GeomConfig(direction=(0, 0, 0), position=(0, 0, 0))


def test_vec3_rejects_wrong_arity():
    """Vec3 rejects tuples of the wrong length."""
    with pytest.raises(ValidationError):
        GeomConfig(direction=(0, 0, 1), position=(1, 2))


# ---------------------------------------------------------------------------
# 12. ClassInstance wiring
# ---------------------------------------------------------------------------


def test_class_instance_wiring():
    """instantiate(ctx) returns the instance holding its config and context."""
    cfg = RotorConfig(thrust=5.0)
    inst = cfg.instantiate("drone_ctx")
    assert isinstance(inst, RotorInstance)
    assert inst.config is cfg
    assert inst.args == ("drone_ctx",)
