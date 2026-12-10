"""Tests that every script in ``examples/`` runs to completion without a display.

An example is user-facing code that nothing else imports, so it breaks silently
when the API moves. Each one is run here the way a user runs it: as a script, in
its own interpreter, from its own directory.

The examples are short, bounded step loops with ``render=False``; none needs a
step budget from outside. One quick script stays in the fast tier; the others
take one to three seconds each (interpreter start and JIT warm-up included) and
are ``slow``.

Covers:
- discovery: the scripts are globbed, with a floor on their count (section 1)
- no example asks for a window (section 1)
- every example exits with code 0 (section 2)
"""

from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys

import pytest

_EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "examples"
_SCRIPTS = sorted(_EXAMPLES.rglob("*.py"))
_SCRIPT_IDS = [str(script.relative_to(_EXAMPLES)) for script in _SCRIPTS]

# the count on the day this file was written; discovery may grow, never shrink
_MIN_SCRIPTS = 14

# the scripts quick enough for the fast tier
_FAST_SCRIPTS = {"core/07_custom_uav.py"}

_TIMEOUT_SECONDS = 120

_TIERED_SCRIPT_IDS = [
    pytest.param(
        script_id,
        marks=() if script_id in _FAST_SCRIPTS else pytest.mark.slow,
    )
    for script_id in _SCRIPT_IDS
]


def _opens_a_window(tree: ast.AST) -> list[int]:
    """Finds the lines of a script that ask for a GUI.

    Args:
        tree (ast.AST): the parsed script.

    Returns:
        list[int]: line numbers of every ``render=True`` and
            ``render_mode="human"`` keyword argument.
    """
    return [
        keyword.value.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if isinstance(keyword.value, ast.Constant)
        and (keyword.arg, keyword.value.value)
        in (("render", True), ("render_mode", "human"))
    ]


# ===========================================================================
# 1. discovery and headlessness
# ===========================================================================


def test_discovery_finds_at_least_the_known_examples():
    """The glob finds the examples, and the fast-tier names still exist."""
    assert len(_SCRIPT_IDS) >= _MIN_SCRIPTS, _SCRIPT_IDS
    assert _FAST_SCRIPTS <= set(_SCRIPT_IDS)


@pytest.mark.parametrize("script_id", _SCRIPT_IDS)
def test_example_does_not_open_a_window(script_id: str):
    """No example passes ``render=True`` or ``render_mode="human"``."""
    tree = ast.parse((_EXAMPLES / script_id).read_text())

    assert not _opens_a_window(tree), "an example must run without a display"


# ===========================================================================
# 2. every example runs
# ===========================================================================


@pytest.mark.parametrize("script_id", _TIERED_SCRIPT_IDS)
def test_example_runs_to_completion(script_id: str):
    """The script exits with code 0 when run from its own directory."""
    script = _EXAMPLES / script_id

    result = subprocess.run(
        [sys.executable, script.name],
        cwd=script.parent,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_SECONDS,
        # no display, and no window from matplotlib either
        env={**os.environ, "MPLBACKEND": "Agg"},
    )

    assert result.returncode == 0, f"{script_id} failed:\n{result.stderr[-4000:]}"
