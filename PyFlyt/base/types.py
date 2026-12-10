"""Shared field types for PyFlyt configs.

Type policy (a deliberate deviation from fully-strict pydantic):

- Strings and bools are **strict** (``StrictStr``/``StrictBool``) — coercion
  there hides real bugs.
- Physics quantities are **lax floats** — ``(0, 0, 1)`` must be accepted where
  a vector is expected; int -> float coercion is harmless for physical values.
- Unit vectors use :data:`UnitVec3`, which normalizes on validation. This
  replaces PyFlyt 1.0's scattered warn-and-normalize blocks with a single
  well-defined behavior.

Sequence-valued fields use :data:`FrozenSequence`, which stores a tuple.

Runtime array aliases (:data:`FloatArray`, :data:`IntArray`,
:data:`BoolArray`, :data:`VectorLike`) annotate live numpy arrays in instances and functions. They
are never config field types: a config holds plain Python values (``Vec3``
tuples, floats), and arrays exist only at runtime.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Generic, TypeVar

import numpy as np
import numpy.typing as npt
from annotated_types import Ge, Gt, Le
from pydantic import AfterValidator, Strict

# defined locally (identically to pydantic's own aliases) rather than
# re-exported: pyright cannot follow pydantic's lazily-exported aliases
# across a re-export chain, but resolves locally-defined ones fine.
PositiveFloat = Annotated[float, Gt(0)]
NonNegativeFloat = Annotated[float, Ge(0)]
PositiveInt = Annotated[int, Gt(0)]
NonNegativeInt = Annotated[int, Ge(0)]
UnitInterval = Annotated[float, Ge(0), Le(1)]
StrictStr = Annotated[str, Strict()]
StrictInt = Annotated[int, Strict()]
StrictBool = Annotated[bool, Strict()]

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Vec4 = tuple[float, float, float, float]
NonNegativeVec3 = tuple[NonNegativeFloat, NonNegativeFloat, NonNegativeFloat]


def _normalized(v: Vec3) -> Vec3:
    """Normalizes a 3-vector to unit length.

    Args:
        v (Vec3): the vector to normalize.

    Returns:
        Vec3: the unit-length vector.
    """
    norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if norm == 0.0:
        raise ValueError("Unit vector cannot be the zero vector.")
    return (v[0] / norm, v[1] / norm, v[2] / norm)


UnitVec3 = Annotated[Vec3, AfterValidator(_normalized)]
"""A 3-vector normalized to unit length at validation time."""

_T = TypeVar("_T")

if TYPE_CHECKING:

    class FrozenSequence(Generic[_T]):
        """What a type checker sees of a ``FrozenSequence`` field.

        Pydantic coerces a list to a tuple at validation, but a type checker
        gives a field one type for both its constructor argument and its
        stored value. A descriptor is the one construct for which it uses
        two: the ``__set__`` value type for the argument and the ``__get__``
        return type for the attribute. Nothing of this class exists at
        runtime, where the field type is ``tuple[_T, ...]``.
        """

        def __get__(
            self, instance: object, owner: None | type = None
        ) -> tuple[_T, ...]:
            """Types the stored field value.

            Args:
                instance (object): the config the field is read from.
                owner (None | type): the config class.

            Returns:
                tuple[_T, ...]: the stored elements.
            """
            ...

        def __set__(self, instance: object, value: Sequence[_T]) -> None:
            """Types the constructor argument.

            Args:
                instance (object): the config being constructed.
                value (Sequence[_T]): the elements, as a list or a tuple.
            """
            ...

else:
    FrozenSequence = tuple[_T, ...]
    """A sequence-valued config field: any sequence in, a tuple stored.

    Use in place of ``list[X]`` for a config field, so that a frozen config
    is immutable all the way down. Pydantic coerces a list (or any other
    sequence) to the tuple that is stored. To change one element, build a new
    sequence and pass it to ``config.replace``.
    """

FloatArray = npt.NDArray[np.float64]
"""A float64 array: states, positions, velocities, forces, commands.

Use in place of a bare ``np.ndarray`` in annotations; put the shape in the
docstring (``(n, 3) array of ...``), since the alias fixes only the dtype.
"""

IntArray = npt.NDArray[np.int64]
"""An int64 array: indices and counts (e.g. link ids, step counters)."""

BoolArray = npt.NDArray[np.bool_]
"""A boolean array: masks and flags (e.g. the aviary's contact matrix)."""

VectorLike = Sequence[float] | FloatArray
"""A vector argument that is only read: any float sequence or a float array.

Use for a parameter that accepts a tuple, a list or an array alike (e.g. a
force handed to PyBullet). Return and attribute types should be exact:
``FloatArray`` or a ``Vec3`` tuple.
"""

__all__ = [
    "BoolArray",
    "FloatArray",
    "FrozenSequence",
    "IntArray",
    "NonNegativeFloat",
    "NonNegativeInt",
    "NonNegativeVec3",
    "PositiveFloat",
    "PositiveInt",
    "StrictBool",
    "StrictInt",
    "StrictStr",
    "UnitInterval",
    "UnitVec3",
    "Vec2",
    "Vec3",
    "Vec4",
    "VectorLike",
]
