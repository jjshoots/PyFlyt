"""Golden-fixture helpers: locate, save, and load canonical ``.npz`` trajectories.

The 2.0 test suite no longer compares against a live PyFlyt 1.0 stack (which is
being removed). Instead, canonical seeded trajectories are captured once from the
*current* 2.0 stack — proven bit-exact to 1.0 in git history, except where 2.0
changed behaviour on purpose (the hover-thrust feedforward) — into
compact ``.npz`` fixtures under ``tests/golden/data/``, and the tests assert
future 2.0 output reproduces them exactly.

The rollout logic that produces these arrays lives in :mod:`golden.rollouts` and
is shared verbatim between the capture script and the tests, so the two can never
drift: a test literally re-runs the same function the fixture was captured with.
"""

from __future__ import annotations

import os

import numpy as np

FLOAT_RTOL = FLOAT_ATOL = 1e-11  # default float tolerance, on every platform

_DATA_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")


def _exact_required() -> bool:
    """Returns whether golden float comparison must be bitwise exact.

    Returns:
        bool: True only when ``PYFLYT_GOLDEN_EXACT=1`` is set.
    """
    return os.environ.get("PYFLYT_GOLDEN_EXACT") == "1"


def data_dir() -> str:
    """Returns the absolute path to the golden fixture data directory.

    Returns:
        str: the absolute ``tests/golden/data`` directory path.
    """
    return _DATA_DIR


def _fixture_path(name: str, base_dir: None | str = None) -> str:
    """Resolves a fixture's ``.npz`` path from its base name.

    Args:
        name (str): the fixture base name, without extension.
        base_dir (None | str): directory to resolve against; the default data
            directory if omitted.

    Returns:
        str: the absolute ``.npz`` file path.
    """
    root = base_dir if base_dir is not None else _DATA_DIR
    return os.path.join(root, f"{name}.npz")


def save_golden(
    name: str, arrays: dict[str, np.ndarray], base_dir: None | str = None
) -> str:
    """Saves a set of named arrays as a compressed golden fixture.

    Args:
        name (str): the fixture base name, without extension.
        arrays (dict[str, np.ndarray]): the arrays to store.
        base_dir (None | str): directory to write to; the default data
            directory if omitted.

    Returns:
        str: the absolute ``.npz`` path written.
    """
    root = base_dir if base_dir is not None else _DATA_DIR
    os.makedirs(root, exist_ok=True)
    path = _fixture_path(name, base_dir)
    # numpy's stub matches a `**dict[str, ndarray]` against its keyword-only
    # `allow_pickle: bool`; the fixture keys are array names, never that one
    np.savez_compressed(path, **arrays)  # pyright: ignore[reportArgumentType]
    return path


def load_golden(name: str, base_dir: None | str = None) -> dict[str, np.ndarray]:
    """Loads a golden fixture into a dict of arrays.

    Args:
        name (str): the fixture base name, without extension.
        base_dir (None | str): directory to read from; the default data
            directory if omitted.

    Returns:
        dict[str, np.ndarray]: the stored arrays, keyed by name.
    """
    with np.load(_fixture_path(name, base_dir)) as data:
        return {key: data[key] for key in data.files}


def assert_matches_golden(name: str, result: dict[str, np.ndarray]) -> None:
    """Asserts a freshly computed rollout matches its stored golden fixture.

    Floating-point results are bit-reproducible only on the toolchain that
    captured the fixtures (one Linux x86_64 machine), not across compilers, libm
    or CPU architectures. Measured: pybullet built by GCC 14 on GitHub's
    ``ubuntu-latest`` differs by at most 9.99e-14, macOS arm64 by at most
    2.3e-13. So on every platform float arrays are compared with
    ``assert_allclose`` at ``FLOAT_RTOL``/``FLOAT_ATOL`` (1e-11), with NaN
    positions matching exactly; integer and bool arrays, shapes, dtypes and keys
    always match exactly. Set ``PYFLYT_GOLDEN_EXACT=1`` to compare floats bitwise,
    which holds only on the capture machine.

    Args:
        name (str): the fixture base name, without extension.
        result (dict[str, np.ndarray]): the freshly computed rollout arrays.

    Raises:
        AssertionError: if the key sets, shapes or dtypes differ, or any array
            differs beyond the active comparison mode, naming the fixture, key
            and max abs diff.
    """
    golden = load_golden(name)
    assert set(result) == set(golden), (
        f"golden {name!r} keys {sorted(golden)} != rollout keys {sorted(result)}"
    )
    exact = _exact_required()
    for key in golden:
        got, want = np.asarray(result[key]), golden[key]
        where = f"golden {name!r} array {key!r}"
        assert got.shape == want.shape, f"{where} shape {got.shape} != {want.shape}"
        assert got.dtype == want.dtype, f"{where} dtype {got.dtype} != {want.dtype}"
        if exact or want.dtype.kind not in "fc":
            np.testing.assert_array_equal(got, want, err_msg=f"{where} differs")
            continue
        diff = np.max(np.abs(got - want), initial=0.0)
        np.testing.assert_allclose(
            got,
            want,
            rtol=FLOAT_RTOL,
            atol=FLOAT_ATOL,
            equal_nan=True,
            err_msg=f"{where} differs (max abs diff {diff:.3e})",
        )
