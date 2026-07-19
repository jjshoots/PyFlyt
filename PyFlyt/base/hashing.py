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
from typing import Any

from pydantic import BaseModel


def _qualified_name(obj: Any) -> str:
    """Serializes a class or callable as its fully qualified name.

    Args:
        obj (Any): a class or callable.

    Returns:
        str: ``module.qualname`` of the object.
    """
    module = getattr(obj, "__module__", "<unknown>")
    qualname = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", repr(obj))
    return f"{module}.{qualname}"


def _stable_serialize(obj: Any) -> Any:
    """Recursively canonicalizes a ``model_dump()`` payload for hashing.

    Args:
        obj (Any): any value appearing in a ``model_dump()`` payload.

    Returns:
        Any: a canonical, JSON-serializable representation.
    """
    if isinstance(obj, dict):
        return {str(k): _stable_serialize(obj[k]) for k in sorted(obj, key=str)}
    if isinstance(obj, (list, tuple)):
        return [_stable_serialize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_stable_serialize(v) for v in obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, type) or callable(obj):
        return _qualified_name(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    # fall back to str for anything exotic (Paths, Enums already dumped, etc.)
    return str(obj)


def hash_basemodel(model: BaseModel) -> str:
    """Computes a stable SHA-256 content hash of a pydantic model.

    Args:
        model (BaseModel): the model to hash.

    Returns:
        str: hex digest identifying the model's content.
    """
    payload = _stable_serialize(model.model_dump())
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
