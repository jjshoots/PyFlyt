"""Shared field types for PyFlyt configs.

Type policy (a deliberate deviation from fully-strict pydantic):

- Strings and bools are **strict** (``StrictStr``/``StrictBool``) — coercion
  there hides real bugs.
- Physics quantities are **lax floats** — ``(0, 0, 1)`` must be accepted where
  a vector is expected; int -> float coercion is harmless for physical values.
- Unit vectors use :data:`UnitVec3`, which normalizes on validation. This
  replaces PyFlyt 1.0's scattered warn-and-normalize blocks with a single
  well-defined behavior.
"""

from __future__ import annotations

import math
from typing import Annotated

from annotated_types import Ge, Gt
from pydantic import AfterValidator, Strict

# defined locally (identically to pydantic's own aliases) rather than
# re-exported: pyright cannot follow pydantic's lazily-exported aliases
# across a re-export chain, but resolves locally-defined ones fine.
PositiveFloat = Annotated[float, Gt(0)]
NonNegativeFloat = Annotated[float, Ge(0)]
PositiveInt = Annotated[int, Gt(0)]
NonNegativeInt = Annotated[int, Ge(0)]
StrictStr = Annotated[str, Strict()]
StrictInt = Annotated[int, Strict()]
StrictBool = Annotated[bool, Strict()]

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Vec4 = tuple[float, float, float, float]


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

__all__ = [
    "NonNegativeFloat",
    "NonNegativeInt",
    "PositiveFloat",
    "PositiveInt",
    "StrictBool",
    "StrictInt",
    "StrictStr",
    "UnitVec3",
    "Vec2",
    "Vec3",
    "Vec4",
]
