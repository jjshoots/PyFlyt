"""Stable content hashing for pydantic models.

A config's hash is a SHA-256 over a canonicalized serialization of its
``model_dump()``. Canonicalization sorts dictionary keys recursively, converts
sets to sorted lists, and serializes classes and callables as their fully
qualified ``module.qualname`` so that hashes are stable across processes and
platforms.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from types import BuiltinFunctionType, FunctionType

from pydantic import BaseModel

from PyFlyt.base._narrowing import is_dict, is_list, is_set, is_tuple

Canonical = None | bool | int | float | str | list["Canonical"] | dict[str, "Canonical"]
"""A canonical, JSON-serializable value: what a config is hashed over."""


def _qualified_name(obj: object) -> str:
    """Serializes a class or callable as a fully qualified name.

    A class or a function is named by itself. Any other callable (a
    ``functools.partial``, an instance with ``__call__``) has no stable name
    of its own and is named by its class.

    Args:
        obj (object): a class or callable.

    Returns:
        str: ``module.qualname`` of the object.
    """
    if isinstance(obj, (type, FunctionType, BuiltinFunctionType)):
        return f"{obj.__module__}.{obj.__qualname__}"
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _canonical(obj: object) -> Canonical:
    """Recursively canonicalizes one value of a ``model_dump()`` payload.

    Args:
        obj (object): any value appearing in a ``model_dump()`` payload.

    Returns:
        Canonical: a canonical, JSON-serializable representation.
    """
    if is_dict(obj):
        return {str(k): _canonical(obj[k]) for k in sorted(obj, key=str)}
    if is_list(obj) or is_tuple(obj):
        return [_canonical(v) for v in obj]
    if is_set(obj):
        # a set has no order: sort its members by their serialized form, which
        # is defined for every canonical value (mixed types included)
        return sorted((_canonical(v) for v in obj), key=_serialized)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, type) or callable(obj):
        return _qualified_name(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    # fall back to str for anything exotic (Paths, Enums already dumped, etc.)
    return str(obj)


def _serialized(value: Canonical) -> str:
    """Serializes a canonical value to its one JSON text.

    Args:
        value (Canonical): the canonical value.

    Returns:
        str: compact JSON with sorted keys.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _stable_serialize(payload: Mapping[str, object]) -> dict[str, Canonical]:
    """Canonicalizes a ``model_dump()`` payload for hashing.

    Args:
        payload (Mapping[str, object]): a ``model_dump()`` payload.

    Returns:
        dict[str, Canonical]: the payload with sorted string keys, sets as
            sorted lists, and classes and callables as qualified names.
    """
    return {key: _canonical(payload[key]) for key in sorted(payload)}


def hash_basemodel(model: BaseModel) -> str:
    """Computes a stable SHA-256 content hash of a pydantic model.

    Args:
        model (BaseModel): the model to hash.

    Returns:
        str: hex digest identifying the model's content.
    """
    serialized = _serialized(_stable_serialize(model.model_dump()))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
