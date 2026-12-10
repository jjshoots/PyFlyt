"""Tests for the drift ratchet, `precommit/check_drift.py`.

Covers:
    1. A count below its baseline fails, naming the number to write.
    2. A count above its baseline fails; an exact baseline passes.
    3. A missing census script fails the mirror check closed.
    4. The self-check holds on the repository's own fingerprints and allowlist.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "precommit" / "check_drift.py"
ONE_ANY = "from typing import Any\n\nx: Any = 1\n"


def _ratchet() -> ModuleType:
    """Loads the ratchet script as a module.

    Returns:
        ModuleType: the loaded `check_drift` module.
    """
    spec = importlib.util.spec_from_file_location("check_drift", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(source: str, baseline: int, gardener: None | Path = None) -> int:
    """Runs the ratchet on a one-file library against a one-entry baseline.

    Args:
        source (str): the text of `PyFlyt/x.py` in a scratch tree.
        baseline (int): the allowed count of `any` in that file; 0 for none.
        gardener (None | Path): the census script; the real one by default.

    Returns:
        int: the ratchet's exit code.
    """
    ratchet = _ratchet()
    real = json.loads(ratchet.ALLOWLIST.read_text(encoding="utf-8"))
    allowlist: dict[str, object] = {"_ratchet_exempt": real["_ratchet_exempt"]}
    if baseline:
        allowlist["any"] = {
            "PyFlyt/x.py": {"count": baseline, "reason": "a test baseline entry"}
        }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "PyFlyt"
        root.mkdir()
        (root / "x.py").write_text(source, encoding="utf-8")
        path = Path(tmp) / "allowlist.json"
        path.write_text(json.dumps(allowlist), encoding="utf-8")
        return ratchet.check(
            False, root=root, allowlist=path, gardener=gardener or ratchet.GARDENER
        )


# ==== 1. counts below the baseline ====


def test_count_below_baseline_fails_and_names_the_new_number(capsys) -> None:
    """Freed slack must be removed from the baseline in the same change."""
    assert _run(ONE_ANY, baseline=2) == 1
    assert '"count": 1' in capsys.readouterr().out


def test_count_falling_to_zero_asks_to_delete_the_entry(capsys) -> None:
    """A baseline whose sites are all gone must be deleted."""
    assert _run("x = 1\n", baseline=1) == 1
    assert "delete the `PyFlyt/x.py` entry" in capsys.readouterr().out


# ==== 2. counts above and at the baseline ====


def test_count_above_baseline_fails() -> None:
    """A new banned site fails the hook."""
    assert _run(ONE_ANY, baseline=0) == 1


def test_count_equal_to_baseline_passes() -> None:
    """An exact baseline passes."""
    assert _run(ONE_ANY, baseline=1) == 0


# ==== 3. the mirror check fails closed ====


def test_missing_census_script_fails_closed(capsys) -> None:
    """Without the gardener's script the mirror check fails instead of skipping."""
    assert _run(ONE_ANY, baseline=1, gardener=REPO / "no_such_script.py") == 1
    assert "census script is missing" in capsys.readouterr().out


# ==== 4. the self-check ====


def test_self_check_holds() -> None:
    """The fingerprints, the allowlist and the census mirror agree."""
    assert _ratchet().self_check() == 0
