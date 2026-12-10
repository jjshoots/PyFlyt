"""Helpers for splitting parametrized sweeps into the fast and slow test tiers."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import pytest


def slow_except(values: Sequence[Any], fast_indices: Collection[int]) -> list[Any]:
    """Marks every parameter of a sweep ``slow`` except a few representatives.

    The parameter values and their order are unchanged, so the full run is the
    same sweep as before; ``--fast`` keeps only the representatives.

    Args:
        values (Sequence[Any]): the parameter values of the sweep.
        fast_indices (Collection[int]): indices of the values kept in the fast tier.

    Returns:
        list[Any]: one ``pytest.param`` per value, ``slow``-marked unless its
            index is in `fast_indices`.
    """
    return [
        pytest.param(value, marks=() if i in fast_indices else pytest.mark.slow)
        for i, value in enumerate(values)
    ]
