"""Type-narrowing predicates for walking untyped ``model_dump()`` payloads.

``isinstance(x, dict)`` narrows an ``object`` to a ``dict`` of *unknown* key
and value types, which a strict type checker then refuses to read from. Each
predicate here performs the same runtime check and tells the checker the one
thing that is true of the result: its keys and elements are ``object``.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet

from typing_extensions import TypeIs


def is_dict(value: object) -> TypeIs[dict[object, object]]:
    """Checks for a ``dict``.

    Args:
        value (object): the value to check.

    Returns:
        TypeIs[dict[object, object]]: whether ``value`` is a ``dict``.
    """
    return isinstance(value, dict)


def is_list(value: object) -> TypeIs[list[object]]:
    """Checks for a ``list``.

    Args:
        value (object): the value to check.

    Returns:
        TypeIs[list[object]]: whether ``value`` is a ``list``.
    """
    return isinstance(value, list)


def is_tuple(value: object) -> TypeIs[tuple[object, ...]]:
    """Checks for a ``tuple``.

    Args:
        value (object): the value to check.

    Returns:
        TypeIs[tuple[object, ...]]: whether ``value`` is a ``tuple``.
    """
    return isinstance(value, tuple)


def is_set(value: object) -> TypeIs[AbstractSet[object]]:
    """Checks for a ``set`` or a ``frozenset``.

    Args:
        value (object): the value to check.

    Returns:
        TypeIs[AbstractSet[object]]: whether ``value`` is a set.
    """
    return isinstance(value, (set, frozenset))
