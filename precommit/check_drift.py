#!/usr/bin/env python3
"""Drift ratchet: fails when a banned code shape becomes more common in PyFlyt/.

The pattern contract (`.ruler/skills/fanout-gardener/reference/patterns.md`,
ruling R13 and rows 1.1, 1.10, 1.12, 1.14, 1.15) bans a set of shapes in
library code. This hook counts each one per file with the standard library's
`ast` and `tokenize`, and compares the counts with the baseline in
`drift_allowlist.json`. A file with no entry has a baseline of zero. Every
baseline entry carries the reason the existing sites may stay. The baseline
must equal the counts: a count above its baseline fails the hook (a banned
shape was added), and so does a count below it (lower the baseline in the same
change, so the freed slack cannot be spent on a new site).

The fingerprints mirror the ones of the gardener's census,
`.ruler/skills/fanout-gardener/scripts/measure_drift.py` (named in brackets
below), kept deliberately small. `MIRRORS` holds the mapping, and every run
loads the census script (a missing script fails the hook) and scans the
self-check snippets with both: a fingerprint that fires here must fire there
and the other way round, so the two cannot diverge silently. Every drift
fingerprint the census flags in library code (on its own self-check snippet
and on PyFlyt/) is either mirrored here or named, with its reason, under
`_ratchet_exempt` in the allowlist. When you change a fingerprint, change both
files.

- `any`: every use of `Any` outside an import, aliases included [type:any-annotation]
- `dict-str-any`: `dict[str, Any]` [type:dict-str-any]
- `mutable-default`: a list, dict, set or array as a default argument
  [sig:mutable-default, sig:ndarray-default]
- `var-args`, `var-kwargs`: `*args` / `**kwargs` in a signature [sig:var-args, sig:var-kwargs]
- `bare-suppression`: `# type: ignore` in any form, and `# pyright: ignore` or
  `# noqa` with no rule [suppress:type-ignore, suppress:pyright-ignore-bare, suppress:noqa]
- `basemodel-not-frozen`: a class deriving `BaseModel` directly [shape:basemodel-not-frozen]
- `model-copy-update`: `model_copy(update=...)` [call:model_copy(update=)]
- `module-np-random`: `np.random.<function>` or `RandomState`
  [rng:module-level-np-random, rng:RandomState]
- `unseeded-rng`: `np.random.default_rng()` with no seed [rng:unseeded-default-rng]
- `bare-ndarray`: `np.ndarray` with no shape or dtype parameters in an
  annotation [type:bare-ndarray]

Usage:
    python precommit/check_drift.py              # self-check, then check PyFlyt/ against the baseline
    python precommit/check_drift.py --list       # also print every counted site
    python precommit/check_drift.py --self-check # only assert each fingerprint on fixed snippets
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import importlib.util
import io
import json
import re
import sys
import tokenize
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[1]
TARGET = "PyFlyt"
ALLOWLIST = Path(__file__).with_name("drift_allowlist.json")
GARDENER = REPO / ".ruler/skills/fanout-gardener/scripts/measure_drift.py"

FINGERPRINTS = (
    "any",
    "dict-str-any",
    "mutable-default",
    "var-args",
    "var-kwargs",
    "bare-suppression",
    "basemodel-not-frozen",
    "model-copy-update",
    "module-np-random",
    "unseeded-rng",
    "bare-ndarray",
)
# each fingerprint here, and the census fingerprints of `GARDENER` it mirrors
MIRRORS: dict[str, tuple[str, ...]] = {
    "any": ("type:any-annotation",),
    "dict-str-any": ("type:dict-str-any",),
    "mutable-default": ("sig:mutable-default", "sig:ndarray-default"),
    "var-args": ("sig:var-args",),
    "var-kwargs": ("sig:var-kwargs",),
    "bare-suppression": (
        "suppress:type-ignore",
        "suppress:pyright-ignore-bare",
        "suppress:noqa",
    ),
    "basemodel-not-frozen": ("shape:basemodel-not-frozen",),
    "model-copy-update": ("call:model_copy(update=)",),
    "module-np-random": ("rng:module-level-np-random", "rng:RandomState"),
    "unseeded-rng": ("rng:unseeded-default-rng",),
    "bare-ndarray": ("type:bare-ndarray",),
}
NDARRAY_NAMES = ("np.ndarray", "numpy.ndarray", "ndarray")
DEFAULT_RNG_NAMES = ("np.random.default_rng", "numpy.random.default_rng")
RNG_OK = {"default_rng", "Generator", "SeedSequence", "BitGenerator", "PCG64"}
MUTABLE_CALLS = {"list", "dict", "set", "array", "zeros", "ones", "empty", "full"}
BARE_SUPPRESSION = re.compile(
    r"#\s*(type:\s*ignore|pyright:\s*ignore(?!\[)|noqa(?!:\s*[A-Z]))"
)

Site = tuple[int, str]


def _dotted(node: ast.AST) -> str:
    """Renders a `Name` / `Attribute` chain as dotted text.

    Args:
        node (ast.AST): the expression.

    Returns:
        str: e.g. ``"np.random.rand"``, or ``""`` for any other expression.
    """
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return f"{head}.{node.attr}" if head else ""
    return ""


def _annotations(tree: ast.AST) -> Iterator[ast.expr]:
    """Yields every annotation expression in a module.

    Args:
        tree (ast.AST): the parsed module.

    Yields:
        ast.expr: one annotation: of an argument, a return, or a variable.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.annotation is not None:
            yield node.annotation
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation


def _is_mutable_default(node: ast.expr) -> bool:
    """Tells whether a default-argument expression builds a mutable value.

    Args:
        node (ast.expr): the default expression.

    Returns:
        bool: True for a list, dict or set display or comprehension, and for a
            call such as ``dict()`` or ``np.array(...)``.
    """
    if isinstance(
        node, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)
    ):
        return True
    if isinstance(node, ast.Call):
        return _dotted(node.func).rsplit(".", 1)[-1] in MUTABLE_CALLS
    return False


def scan(source: str) -> list[Site]:
    """Finds every fingerprinted site in one module.

    Args:
        source (str): the module's source text.

    Returns:
        list[Site]: ``(line, fingerprint)`` pairs, one per site.
    """
    tree = ast.parse(source)
    sites: list[Site] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "Any":
            sites.append((node.lineno, "any"))
        elif isinstance(node, ast.Attribute):
            dotted = _dotted(node)
            if dotted in ("typing.Any", "t.Any"):
                sites.append((node.lineno, "any"))
            head, _, last = dotted.rpartition(".")
            if last == "RandomState" or (
                head in ("np.random", "numpy.random") and last not in RNG_OK
            ):
                sites.append((node.lineno, "module-np-random"))
        elif isinstance(node, ast.Subscript):
            if ast.unparse(node).replace("typing.", "") in (
                "dict[str, Any]",
                "Dict[str, Any]",
            ):
                sites.append((node.lineno, "dict-str-any"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            if args.vararg is not None:
                sites.append((node.lineno, "var-args"))
            if args.kwarg is not None:
                sites.append((node.lineno, "var-kwargs"))
            for default in (*args.defaults, *args.kw_defaults):
                if default is not None and _is_mutable_default(default):
                    sites.append((default.lineno, "mutable-default"))
        elif isinstance(node, ast.ClassDef):
            if any(_dotted(base).endswith("BaseModel") for base in node.bases):
                sites.append((node.lineno, "basemodel-not-frozen"))
        elif isinstance(node, ast.Call):
            is_model_copy = (
                isinstance(node.func, ast.Attribute) and node.func.attr == "model_copy"
            )
            if is_model_copy and any(
                keyword.arg == "update" for keyword in node.keywords
            ):
                sites.append((node.lineno, "model-copy-update"))
            unseeded = not node.keywords and (
                not node.args
                or (
                    isinstance(node.args[0], ast.Constant)
                    and node.args[0].value is None
                )
            )
            if _dotted(node.func) in DEFAULT_RNG_NAMES and unseeded:
                sites.append((node.lineno, "unseeded-rng"))

    for annotation in _annotations(tree):
        # `np.ndarray[shape, dtype]` is parametrized; anything else is bare
        parametrized = {
            id(node.value)
            for node in ast.walk(annotation)
            if isinstance(node, ast.Subscript)
        }
        if any(
            _dotted(node) in NDARRAY_NAMES and id(node) not in parametrized
            for node in ast.walk(annotation)
            if isinstance(node, (ast.Name, ast.Attribute))
        ):
            sites.append((annotation.lineno, "bare-ndarray"))

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and BARE_SUPPRESSION.search(token.string):
            sites.append((token.start[0], "bare-suppression"))

    return sorted(sites)


def count(
    root: Path,
) -> tuple[Counter[tuple[str, str]], dict[tuple[str, str], list[int]]]:
    """Counts the fingerprinted sites of every module under a directory.

    Args:
        root (Path): the directory to scan; paths are reported relative to its
            parent (the repository for ``PyFlyt/``).

    Returns:
        tuple[Counter[tuple[str, str]], dict[tuple[str, str], list[int]]]: the
            count and the line numbers per ``(fingerprint, relative path)``.
    """
    counts: Counter[tuple[str, str]] = Counter()
    lines: dict[tuple[str, str], list[int]] = {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent).as_posix()
        for line, fingerprint in scan(path.read_text(encoding="utf-8")):
            counts[(fingerprint, rel)] += 1
            lines.setdefault((fingerprint, rel), []).append(line)
    return counts, lines


def _read_json(path: Path) -> dict[str, object]:
    """Reads the allowlist file as a JSON object.

    Args:
        path (Path): the allowlist file.

    Returns:
        dict[str, object]: the parsed object.

    Raises:
        ValueError: when the file does not hold a JSON object.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: expected a JSON object.")
    return raw


def load_allowlist(path: Path) -> dict[tuple[str, str], int]:
    """Reads and validates the baseline.

    Args:
        path (Path): the allowlist file, shaped
            ``{fingerprint: {path: {"count": int, "reason": str}}}``; keys
            starting with ``_`` are not baselines.

    Returns:
        dict[tuple[str, str], int]: the allowed count per
            ``(fingerprint, repo-relative path)``.

    Raises:
        ValueError: on an unknown fingerprint, a count below one, or an entry
            with no reason.
    """
    allowed: dict[tuple[str, str], int] = {}
    for fingerprint, entries in _read_json(path).items():
        if fingerprint.startswith("_"):
            continue
        if fingerprint not in FINGERPRINTS or not isinstance(entries, dict):
            raise ValueError(f"{path.name}: unknown fingerprint `{fingerprint}`.")
        for rel, entry in entries.items():
            baseline = entry.get("count") if isinstance(entry, dict) else None
            reason = entry.get("reason") if isinstance(entry, dict) else None
            if not isinstance(baseline, int) or baseline < 1:
                raise ValueError(
                    f"{path.name}: `{fingerprint}` / `{rel}` needs an integer "
                    "`count` of at least 1; delete the entry when it reaches 0."
                )
            if not isinstance(reason, str) or len(reason.strip()) < 10:
                raise ValueError(
                    f"{path.name}: `{fingerprint}` / `{rel}` needs a `reason` "
                    "saying why the existing sites may stay."
                )
            allowed[(fingerprint, rel)] = baseline
    return allowed


def load_exemptions(path: Path) -> dict[str, str]:
    """Reads the census fingerprints that the ratchet deliberately does not count.

    Args:
        path (Path): the allowlist file; its ``_ratchet_exempt`` object maps a
            census fingerprint, or an ``fnmatch`` pattern of them, to a reason.

    Returns:
        dict[str, str]: reason per census fingerprint pattern.

    Raises:
        ValueError: on a missing section or an entry with no reason.
    """
    section = _read_json(path).get("_ratchet_exempt")
    if not isinstance(section, dict):
        raise ValueError(f"{path.name}: needs a `_ratchet_exempt` object.")
    exempt: dict[str, str] = {}
    for pattern, reason in section.items():
        if not isinstance(reason, str) or len(reason.strip()) < 10:
            raise ValueError(
                f"{path.name}: `_ratchet_exempt` / `{pattern}` needs a reason."
            )
        exempt[pattern] = reason
    return exempt


def _load_gardener(gardener: Path) -> ModuleType:
    """Loads the gardener's census script as a module.

    Args:
        gardener (Path): the path of `measure_drift.py`.

    Returns:
        ModuleType: the loaded module.

    Raises:
        FileNotFoundError: when the script is not there; the mirror check
            fails closed rather than being skipped.
        ImportError: when the script cannot be loaded.
    """
    if not gardener.is_file():
        raise FileNotFoundError(
            f"{gardener}: the gardener's census script is missing, so the "
            "mirror check cannot run; restore it (the ratchet fails closed)."
        )
    spec = importlib.util.spec_from_file_location("measure_drift", gardener)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {gardener}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mirror_problems(
    gardener: Path = GARDENER, allowlist: Path = ALLOWLIST, target: Path = REPO / TARGET
) -> list[str]:
    """Compares this hook's fingerprints with the gardener's census.

    Both scanners read the self-check snippets as library code. On the bad
    snippet every fingerprint of this hook fires, and so must every census
    fingerprint that `MIRRORS` names for it; on the good snippet none of them
    may fire in either scanner. Then every drift fingerprint the census flags
    in library code (on its own drift snippet and on ``target``) must be
    mirrored here or match a ``_ratchet_exempt`` pattern of the allowlist, and
    no exemption may match a mirrored fingerprint.

    Args:
        gardener (Path): the census script.
        allowlist (Path): the allowlist file holding ``_ratchet_exempt``.
        target (Path): the library directory the census also scans.

    Returns:
        list[str]: one line per disagreement; empty when the two agree. A
            missing census script is a disagreement.
    """
    try:
        census = _load_gardener(gardener)
    except (FileNotFoundError, ImportError) as error:
        return [str(error)]

    problems: list[str] = []
    if set(MIRRORS) != set(FINGERPRINTS):
        problems.append("MIRRORS and FINGERPRINTS name different fingerprints")
    for label, snippet in (("bad", _BAD), ("good", _GOOD)):
        ours = {fingerprint for _, fingerprint in scan(snippet)}
        theirs = {
            fingerprint
            for _, fingerprint, _ in census.scan(snippet, "PyFlyt/_mirror_/x.py")
        }
        for fingerprint, mirrored in MIRRORS.items():
            for census_name in mirrored:
                if (fingerprint in ours) != (census_name in theirs):
                    problems.append(
                        f"{label} snippet: `{fingerprint}` here "
                        f"{'fires' if fingerprint in ours else 'is quiet'}, "
                        f"`{census_name}` in measure_drift.py "
                        f"{'fires' if census_name in theirs else 'is quiet'}"
                    )

    # the census's drift vocabulary: its own drift snippet, plus what it flags today
    flagged = {
        fingerprint
        for _, fingerprint, is_hack in census.scan(
            census._DRIFT, "PyFlyt/_self_check_/x.py"
        )
        if is_hack
    }
    for path in sorted(target.rglob("*.py")):
        rel = path.relative_to(target.parent).as_posix()
        source = path.read_text(encoding="utf-8")
        flagged |= {fp for _, fp, is_hack in census.scan(source, rel) if is_hack}
    mirrored = {name for names in MIRRORS.values() for name in names}
    exempt = load_exemptions(allowlist)
    for fingerprint in sorted(flagged - mirrored):
        if not any(fnmatch.fnmatchcase(fingerprint, p) for p in exempt):
            problems.append(
                f"census fingerprint `{fingerprint}` is neither counted by this "
                f"ratchet nor listed under `_ratchet_exempt` in {allowlist.name}"
            )
    for pattern in sorted(exempt):
        if any(fnmatch.fnmatchcase(name, pattern) for name in mirrored):
            problems.append(
                f"`_ratchet_exempt` / `{pattern}` matches a fingerprint this "
                "ratchet counts; delete the exemption"
            )
    return problems


def compare(
    counts: Counter[tuple[str, str]],
    lines: dict[tuple[str, str], list[int]],
    allowed: dict[tuple[str, str], int],
    list_sites: bool = False,
) -> tuple[list[str], list[str]]:
    """Compares counted sites with the baseline.

    Args:
        counts (Counter[tuple[str, str]]): sites per ``(fingerprint, path)``.
        lines (dict[tuple[str, str], list[int]]): line numbers per key.
        allowed (dict[tuple[str, str], int]): the baseline per key.
        list_sites (bool): whether to print every counted site.

    Returns:
        tuple[list[str], list[str]]: the counts above their baseline, and the
            counts below it, each line naming the number to write.
    """
    grown: list[str] = []
    fallen: list[str] = []
    for key in sorted(set(counts) | set(allowed)):
        fingerprint, rel = key
        found, baseline = counts.get(key, 0), allowed.get(key, 0)
        where = ", ".join(f"{rel}:{line}" for line in lines.get(key, []))
        if list_sites and found:
            print(f"{fingerprint:22} {found:3} (allowed {baseline})  {where}")
        if found > baseline:
            grown.append(
                f"  {fingerprint}: {found} in {rel}, allowed {baseline}  ->  {where}"
            )
        elif found < baseline:
            fix = (
                f'set "count": {found}'
                if found
                else f"delete the `{rel}` entry under `{fingerprint}`"
            )
            fallen.append(
                f"  {fingerprint}: {found} in {rel}, allowed {baseline}  ->  {fix}"
            )
    return grown, fallen


def check(
    list_sites: bool,
    root: Path = REPO / TARGET,
    allowlist: Path = ALLOWLIST,
    gardener: Path = GARDENER,
) -> int:
    """Compares the counts under ``root`` with the baseline.

    Args:
        list_sites (bool): whether to print every counted site.
        root (Path): the library directory to scan.
        allowlist (Path): the baseline file.
        gardener (Path): the census script the fingerprints mirror.

    Returns:
        int: the process exit code; 1 when the hook and the census disagree,
            or when any count differs from its baseline.
    """
    problems = mirror_problems(gardener, allowlist, root)
    if problems:
        print(
            "drift ratchet: this hook and the gardener's measure_drift.py "
            "disagree; change both together"
        )
        print("\n".join(f"  {problem}" for problem in problems))
        return 1
    counts, lines = count(root)
    grown, fallen = compare(counts, lines, load_allowlist(allowlist), list_sites)
    if fallen:
        print(
            "drift ratchet: counts fell below their baseline; tighten "
            f"precommit/{allowlist.name} in this change so the slack cannot be re-spent"
        )
        print("\n".join(fallen))
    if grown:
        print(
            "drift ratchet: a banned shape was added to PyFlyt/ (see patterns.md, R13)"
        )
        print("\n".join(grown))
        print(
            "Give the code a real type or shape. If the new site is a ruled "
            f"exception, raise its baseline in precommit/{allowlist.name} with a reason."
        )
    return 1 if grown or fallen else 0


_BAD = """
import typing
from typing import Any
import numpy as np
from pydantic import BaseModel

Payload = dict[str, Any]

class Loose(BaseModel):
    x: int = 0

def f(a: Any, b: typing.Any, c: np.ndarray, d: list = [], e=dict(), p: dict[str, Any] = {}, q=np.zeros(3), *args, **kwargs) -> None | np.ndarray:
    g = np.random.rand(3)  # type: ignore
    h = np.random.RandomState(0)  # noqa
    k = np.random.default_rng()
    cfg.model_copy(update={"x": 1})  # pyright: ignore
    return super().model_copy(update={"x": 1})
"""
_BAD_EXPECT = {
    "any": 4,
    "dict-str-any": 2,
    "mutable-default": 4,
    "var-args": 1,
    "var-kwargs": 1,
    "bare-suppression": 3,
    "basemodel-not-frozen": 1,
    "model-copy-update": 2,
    "module-np-random": 2,
    "unseeded-rng": 1,
    "bare-ndarray": 2,
}
_GOOD = """
from collections.abc import Sequence
import numpy as np
import numpy.typing as npt
from PyFlyt.base import FrozenModel

class Tight(FrozenModel):
    x: int = 0

def f(a: object, c: npt.NDArray[np.float64], d: Sequence[int] = (), e: None | int = None) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    rng = np.random.default_rng(0)  # noqa: E501
    gen: np.random.Generator = rng  # pyright: ignore[reportAssignmentType]
    return cfg.model_copy(deep=True)
"""


def self_check() -> int:
    """Asserts every fingerprint on fixed snippets, the allowlist, and the mirror.

    Returns:
        int: the process exit code; 0 when every assertion holds, 1 otherwise.
    """
    found = Counter(fingerprint for _, fingerprint in scan(_BAD))
    failures: list[str] = []
    if dict(found) != _BAD_EXPECT:
        failures.append(f"bad snippet: {dict(found)} != {_BAD_EXPECT}")
    if set(_BAD_EXPECT) != set(FINGERPRINTS):
        failures.append("a fingerprint has no self-check")
    clean = scan(_GOOD)
    if clean:
        failures.append(f"good snippet has sites: {clean}")
    load_allowlist(ALLOWLIST)
    failures += [f"mirror: {problem}" for problem in mirror_problems()]
    if failures:
        print("drift ratchet self-check failed:")
        print("\n".join(f"  {failure}" for failure in failures))
        return 1
    print(f"self-check ok: {len(FINGERPRINTS)} fingerprints")
    return 0


def main() -> int:
    """Parses the command line and runs the check.

    Without ``--self-check`` the self-check runs first, so the hook never
    counts with a broken fingerprint.

    Returns:
        int: the process exit code.
    """
    parser = argparse.ArgumentParser(
        description=(__doc__ or "Drift ratchet.").splitlines()[0]
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="only assert every fingerprint on fixed snippets",
    )
    parser.add_argument("--list", action="store_true", help="print every counted site")
    options = parser.parse_args()
    if options.self_check:
        return self_check()
    return self_check() or check(options.list)


if __name__ == "__main__":
    sys.exit(main())
