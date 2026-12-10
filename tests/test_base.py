"""Tests the config-instance kernel in ``PyFlyt.base``.

Covers variant auto-derivation and registration, family-root construction and
``resolve()`` dispatch, ``AnyVariant`` polymorphic fields, stable content
hashing, the frozen / extra-forbidding config contract and ``replace``, the JSON
round trip of non-finite floats, and the shared field types.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from typing_extensions import Self

from PyFlyt.base import (
    AnyVariant,
    ClassConfig,
    ClassInstance,
    ConfigRegistrationError,
    FrozenModel,
    derive_variant,
    hash_basemodel,
)
from PyFlyt.base.hashing import _qualified_name, _stable_serialize
from PyFlyt.base.randomize import (
    ChoiceConfig,
    DistributionConfig,
    Randomizer,
    ScaledConfig,
    ShiftedConfig,
    UniformConfig,
)
from PyFlyt.base.types import PositiveFloat, UnitVec3, Vec3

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
        super().__init__(config)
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


class BladeSpec(FrozenModel):
    """A plain per-element spec: config data that is not a ``ClassConfig``."""

    chord: PositiveFloat
    pitch: float = 0.0


# ---------------------------------------------------------------------------
# 1. variant auto-derivation
# ---------------------------------------------------------------------------


def test_derive_variant_strips_suffixes_and_snake_cases():
    """Class names become snake_case variants with the Config suffix stripped."""
    assert derive_variant("MultirotorConfig") == "multirotor"
    assert derive_variant("QuadXConfig") == "quad_x"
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
        RotorConfig.model_validate({"variant": "not_a_rotor"})


# ---------------------------------------------------------------------------
# 3. family-root constructor dispatch
# ---------------------------------------------------------------------------


def test_root_constructor_raises_pointing_to_resolve():
    """Constructing a family root raises once, naming a member and `resolve`."""
    with pytest.raises(TypeError, match=r"family root.*ComponentConfig\.resolve"):
        ComponentConfig(**{"variant": "rotor", "thrust": 3.0})
    with pytest.raises(TypeError, match="cannot be constructed"):
        ComponentConfig()


def test_root_model_validate_raises_on_member_fields():
    """`Root.model_validate` raises on a member's dump; it drops nothing."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ComponentConfig.model_validate(RotorConfig(thrust=3.0).model_dump())
    with pytest.raises(TypeError, match="family root"):
        ComponentConfig.model_validate({"variant": "front_wheel"})


def test_member_constructor_validates_once():
    """Constructing a member runs its validators exactly once."""
    calls: list[float] = []

    class CountedConfig(ComponentConfig):
        """A member that counts its validator runs."""

        thrust: float = 1.0

        @model_validator(mode="after")
        def _check_counted(self) -> Self:
            """Records the run.

            Returns:
                Self: this config.
            """
            calls.append(self.thrust)
            return self

        def instantiate(self, *args: Any, **kwargs: Any) -> None:
            """No-op.

            Args:
                *args (Any): unused.
                **kwargs (Any): unused.
            """
            return None

    CountedConfig(thrust=2.0)
    assert calls == [2.0]
    ComponentConfig.resolve({"variant": "counted", "thrust": 3.0})
    assert calls == [2.0, 3.0]


def test_resolve_unknown_variant_lists_available():
    """An unknown variant raises listing the available variants."""
    with pytest.raises(ValueError, match="Unknown variant") as excinfo:
        ComponentConfig.resolve({"variant": "nope"})
    message = str(excinfo.value)
    assert "rotor" in message
    assert "motor" in message


# ---------------------------------------------------------------------------
# 4. resolve()
# ---------------------------------------------------------------------------


def test_resolve_polymorphic_round_trip():
    """model_dump -> resolve reconstructs an equal concrete instance."""
    cfg = RotorConfig(thrust=4.5)
    restored = ComponentConfig.resolve(cfg.model_dump())
    assert type(restored) is RotorConfig
    assert restored == cfg


def test_resolve_on_non_family_raises_type_error():
    """Resolve on a config outside any family is a TypeError."""
    with pytest.raises(TypeError, match="not part of a variant family"):
        GeomConfig.resolve({"direction": (0, 0, 1), "position": (0, 0, 0)})


def test_resolve_on_a_member_checks_the_variant_is_that_member():
    """Resolve on a member returns that member and rejects a sibling's variant."""
    restored = RotorConfig.resolve(RotorConfig(thrust=9.0).model_dump())
    assert type(restored) is RotorConfig
    with pytest.raises(TypeError, match="not a RotorConfig"):
        RotorConfig.resolve(MotorConfig(power=9.0).model_dump())


def test_resolve_on_class_config_finds_the_owning_family():
    """`ClassConfig.resolve` loads a member of any family by its variant."""
    restored = ClassConfig.resolve(MotorConfig(power=9.0).model_dump())
    assert type(restored) is MotorConfig
    with pytest.raises(ValueError, match="no family registers it"):
        ClassConfig.resolve({"variant": "no_such_variant"})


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


class _DupFamilyConfig(ClassConfig):
    """A throwaway family root for the registration tests."""

    __variant_family__ = True

    def instantiate(self, *args: Any, **kwargs: Any) -> None:
        """No-op.

        Args:
            *args (Any): unused.
            **kwargs (Any): unused.
        """
        return None


def _define_widget() -> type[_DupFamilyConfig]:
    """Runs one class definition, as a re-run notebook cell would.

    Returns:
        type[_DupFamilyConfig]: the class just defined.
    """

    class WidgetConfig(_DupFamilyConfig):
        """A widget; same module and qualified name on every call."""

        size: float = 1.0

    return WidgetConfig


def _define_other_widget() -> type[_DupFamilyConfig]:
    """Defines a different class that derives the same variant name.

    Returns:
        type[_DupFamilyConfig]: the class just defined.
    """

    class WidgetConfig(_DupFamilyConfig):
        """Another widget: same name, different qualified name."""

    return WidgetConfig


def test_duplicate_variant_in_same_family_raises():
    """Two different classes with one variant name in a family collide."""
    _define_widget()
    with pytest.raises(ConfigRegistrationError, match="already registered"):
        _define_other_widget()


def test_rerunning_a_class_definition_replaces_its_registration():
    """Re-running the same class definition replaces the earlier registration."""
    first = _define_widget()
    second = _define_widget()
    assert first is not second
    assert _DupFamilyConfig.resolve({"variant": "widget"}).__class__ is second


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
        # the abstract instantiation is the behaviour under test
        ctor(value=1)  # pyright: ignore[reportAbstractUsage]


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
        GeomConfig.model_validate({"direction": (0, 0, 1), "position": (1, 2)})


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


# ---------------------------------------------------------------------------
# 13. configs are frozen and forbid unknown fields
# ---------------------------------------------------------------------------


def test_assigning_a_config_field_raises():
    """A field of a ClassConfig cannot be reassigned after construction."""
    cfg = RotorConfig(thrust=1.0)
    with pytest.raises(ValidationError, match="Instance is frozen"):
        cfg.thrust = 2.0
    assert cfg.thrust == 1.0


def test_assigning_a_spec_field_raises():
    """A plain FrozenModel spec is immutable too, not only ClassConfigs."""
    spec = BladeSpec(chord=0.1)
    with pytest.raises(ValidationError, match="Instance is frozen"):
        spec.chord = 0.2
    assert spec.chord == 0.1


def test_unknown_field_raises_on_config_and_spec():
    """A misspelled field is rejected instead of silently dropped."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RotorConfig.model_validate({"thurst": 2.0})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        BladeSpec.model_validate({"chord": 0.1, "twist": 0.0})


def test_unknown_field_raises_in_nested_variant():
    """extra="forbid" also applies to a variant resolved from a nested dict."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        AssemblyConfig.model_validate({"main": {"variant": "rotor", "thurst": 2.0}})


def test_randomizer_is_frozen_and_forbids_unknown_fields():
    """The Randomizer shares the config contract through FrozenModel."""
    rand = Randomizer(
        base=RotorConfig(thrust=1.0), rules={"thrust": ScaledConfig(low=0.9, high=1.1)}
    )
    with pytest.raises(ValidationError, match="Instance is frozen"):
        rand.rules = {}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Randomizer.model_validate({"base": RotorConfig(), "rules": {}, "seed": 0})


# ---------------------------------------------------------------------------
# 14. replace(): the one validated way to derive a modified config
# ---------------------------------------------------------------------------


def test_replace_returns_modified_copy_and_leaves_original():
    """Replace changes only the named field, on a new object."""
    cfg = RotorConfig(thrust=1.0)
    changed = cfg.replace({"thrust": 3.0})
    assert changed is not cfg
    assert changed.thrust == 3.0
    assert cfg.thrust == 1.0


def test_replace_validates_field_constraints():
    """An update that violates a field constraint is rejected."""
    spec = BladeSpec(chord=0.1)
    with pytest.raises(ValidationError, match="greater than 0"):
        spec.replace({"chord": -1.0})
    with pytest.raises(ValidationError, match="valid number"):
        spec.replace({"pitch": "steep"})


def test_replace_rejects_unknown_field():
    """An update naming a field the model does not have is rejected."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RotorConfig(thrust=1.0).replace({"thurst": 2.0})


def test_replace_rejects_changing_the_variant():
    """The variant discriminator is fixed by the concrete class."""
    with pytest.raises(ValidationError, match="Input should be 'rotor'"):
        RotorConfig(thrust=1.0).replace({"variant": "motor"})


def test_replace_preserves_concrete_subclass():
    """Replace on a config held as its family root keeps the concrete class."""
    cfg: ComponentConfig = ComponentConfig.resolve({"variant": "front_wheel"})
    changed = cfg.replace({"radius": 0.5})
    assert type(changed) is FrontWheelConfig
    assert changed.radius == 0.5


def test_replace_preserves_untouched_nested_variants():
    """Nested polymorphic fields that are not updated keep their classes."""
    asm = AssemblyConfig(
        main=RotorConfig(thrust=8.0),
        parts=[RotorConfig(thrust=1.0), MotorConfig(power=2.0)],
    )
    changed = asm.replace({"main": MotorConfig(power=4.0)})
    assert type(changed) is AssemblyConfig
    assert isinstance(changed.main, MotorConfig)
    assert [type(p) for p in changed.parts] == [RotorConfig, MotorConfig]
    assert changed.parts == asm.parts
    assert changed.parts[1] is asm.parts[1]


def test_replace_resolves_nested_variant_dicts():
    """An update given as a variant dict is dispatched like any input."""
    asm = AssemblyConfig(main=RotorConfig(thrust=8.0))
    changed = asm.replace({"parts": [{"variant": "motor", "power": 6.0}]})
    assert changed.parts == [MotorConfig(power=6.0)]


def test_replace_with_no_updates_is_equal_and_hash_equal():
    """An empty replace re-validates to an equal config with the same hash."""
    asm = AssemblyConfig(main=RotorConfig(thrust=3.0), parts=[MotorConfig(power=1.0)])
    same = asm.replace({})
    assert same == asm
    assert same.hash == asm.hash
    assert same.model_fields_set == asm.model_fields_set


def test_replace_keeps_untouched_unit_vectors_bit_identical():
    """Replace does not normalize an already-normalized `UnitVec3` again."""
    # (0.3, 0.4, 0.5) normalized twice differs from normalized once in the last bit
    geom = GeomConfig(direction=(0.3, 0.4, 0.5), position=(0.0, 0.0, 0.0))
    same = geom.replace({})
    moved = geom.replace({"position": (1.0, 0.0, 0.0)})
    assert same.direction == geom.direction
    assert moved.direction == geom.direction
    assert same.hash == geom.hash


def test_replace_rejects_a_dict_for_a_nested_model_field():
    """A dict for a nested model field raises, naming the `replace` idiom."""
    asm = AssemblyConfig(main=RotorConfig(thrust=3.0))
    with pytest.raises(
        TypeError, match=r"cfg\.replace\(\{\"main\": cfg\.main\.replace"
    ):
        asm.replace({"main": {"variant": "rotor"}})
    complete = asm.replace({"main": asm.main.replace({"thrust": 4.0})})
    assert complete.main == RotorConfig(thrust=4.0)


def test_replace_changes_the_hash():
    """The derived config reports its own hash, not the cached original."""
    cfg = RotorConfig(thrust=1.0)
    original_hash = cfg.hash
    changed = cfg.replace({"thrust": 2.0})
    assert changed.hash != original_hash
    assert changed.hash == RotorConfig(thrust=2.0).hash
    assert cfg.hash == original_hash


def test_replace_of_nested_field_changes_the_parent_hash():
    """A parent's hash follows a change made to one of its nested configs."""
    asm = AssemblyConfig(main=RotorConfig(thrust=3.0))
    original_hash = asm.hash
    changed = asm.replace({"main": asm.main.replace({"thrust": 9.0})})
    assert changed.hash != original_hash


# ---------------------------------------------------------------------------
# 15. the cached hash
# ---------------------------------------------------------------------------


def test_hash_is_cached_and_excluded_from_content():
    """The digest is computed once and never leaks into fields or equality."""
    cfg = RotorConfig(thrust=1.0)
    fresh = RotorConfig(thrust=1.0)
    assert cfg.hash is cfg.hash
    assert "hash" not in cfg.model_dump()
    assert cfg == fresh
    assert cfg.hash == hash_basemodel(cfg)


def test_hash_available_on_plain_frozen_models():
    """Specs and randomizers hash through the same FrozenModel property."""
    assert BladeSpec(chord=0.1).hash == BladeSpec(chord=0.1).hash
    assert BladeSpec(chord=0.1).hash != BladeSpec(chord=0.2).hash
    rules: dict[str, DistributionConfig] = {"thrust": UniformConfig(low=0.0, high=1.0)}
    rand = Randomizer(base=RotorConfig(), rules=rules)
    assert rand.hash == Randomizer(base=RotorConfig(), rules=rules).hash


def test_model_copy_does_not_carry_a_stale_hash():
    """A pydantic copy recomputes its hash, with or without an update."""
    cfg = RotorConfig(thrust=1.0)
    original_hash = cfg.hash
    assert cfg.model_copy().hash == original_hash
    assert cfg.model_copy(update={"thrust": 2.0}).hash == RotorConfig(thrust=2.0).hash


def test_non_finite_floats_round_trip_through_json():
    """An infinite or NaN field survives a JSON round trip, value and hash."""

    class Limits(FrozenModel):
        ceiling: float = math.inf
        floor: float = -math.inf
        unknown: float = math.nan

    original = Limits()
    loaded = Limits.model_validate_json(original.model_dump_json())
    assert loaded.ceiling == math.inf
    assert loaded.floor == -math.inf
    assert math.isnan(loaded.unknown)
    assert loaded.hash == original.hash
    # the text is what Python's own `json` writes and reads for these values
    assert json.loads(original.model_dump_json())["ceiling"] == math.inf


# ---------------------------------------------------------------------------
# 16. distribution invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dist_cls", [UniformConfig, ScaledConfig, ShiftedConfig])
def test_bounded_distribution_rejects_inverted_bounds(
    dist_cls: type[UniformConfig] | type[ScaledConfig] | type[ShiftedConfig],
):
    """A bounded distribution requires ``low <= high``; equality is allowed."""
    with pytest.raises(ValidationError, match="`low` must not exceed `high`"):
        dist_cls(low=1.0, high=0.5)
    assert dist_cls(low=1.0, high=1.0).low == 1.0


def test_choice_rejects_empty_choices():
    """A choice distribution needs at least one candidate value."""
    with pytest.raises(ValidationError, match="at least 1 item"):
        ChoiceConfig(choices=[])
