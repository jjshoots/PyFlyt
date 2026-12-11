"""Deterministic drift census for `/fanout-gardener`.

Drift is a way of doing something that the rest of the repo does differently.
Whether a shape is "the way the repo does it" is a count, not an opinion, so
this script counts. It fingerprints every target file with an AST pass, then
counts how many committed `PyFlyt/`, `tests/`, `tools/` and `examples/` files
carry each fingerprint, and how many north-star files
(`reference/north_star.md`) do.

Reviewers quote these lines as evidence. They never re-count. Stdlib only.

Usage:
    uv run python .ruler/skills/fanout-gardener/scripts/measure_drift.py <path> [<path> ...]
    uv run python .ruler/skills/fanout-gardener/scripts/measure_drift.py --age --diff master <path> ...
    uv run python .ruler/skills/fanout-gardener/scripts/measure_drift.py --census [<path> ...]
    uv run python .ruler/skills/fanout-gardener/scripts/measure_drift.py --self-check

`--diff REF` reports only fingerprints on lines added since REF.
`--age` adds the date each fingerprint first entered the repo.
`--census` prints the repo-wide table (files, sites, class, fingerprint, areas).
`--self-check` asserts every fingerprint on fixed snippets (run it after editing a check).

Output lines:
    HACK   file:line[,line...]  fingerprint  [repo=N ns=M first=DATE]  copies: a.py, b.py
    RARE   file:line[,line...]  fingerprint  [repo=N ns=M]  copies: a.py
    DUP    file:line  same function body as: other.py:line, ...
    SHAPE  file  lines=N configs=N specs=N instances=N models_inline=N non_pydantic=... public_functions=N validators=N presets=N
    ALLOWED fingerprint  path:line  (reason)
    PARSE-ERROR file  message           (pre-pass failure, not a finding)

Fingerprint families (each maps to a row in reference/patterns.md):
    suppress: noqa, type: ignore, pyright: ignore with no rule, ...
    type:     `Any` and `dict[str, Any]` in annotations; bare `np.ndarray` (counted only)
    sig:      `*args` / `**kwargs`, mutable and ndarray default arguments
    shape:    Config / instantiate / validator / field structure, plain-BaseModel config data,
              hand-written registries
    stmt:     assert as validation, module-level assert, function-local import, global
    call:     getattr fallbacks, model_copy(update=), private reach-ins, dict splats, print
    import:   constrained types straight from pydantic, private symbols, rare frameworks
    rng:      module-level `np.random.*`, `RandomState`, unseeded `default_rng()`
    env:      string-keyed info / options writes, per-substep result accumulation
    test:     pytest.raises without match, MANIFEST shape, disconnect outside finally
    DUP:      a function body identical to one elsewhere

The pre-commit ratchet `precommit/check_drift.py` counts a small subset of these
fingerprints in `PyFlyt/` against a baseline. Its `MIRRORS` table names, for
each of its fingerprints, the ones here that it mirrors, and it runs both
scanners on the same snippets on every run: the two must fire together. When a
mirrored fingerprint changes here, change it there too (and the other way round).

`repo` counts committed files that carry the fingerprint, the target files
excluded. `ns` counts north-star files that carry it. A RARE line has
repo <= --rare (default 2). A HACK line is a fixed drift signal and is printed
whatever its count.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import fnmatch
import hashlib
import io
import re
import subprocess
import sys
import tokenize
from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[4]
ALLOWED_FILE = Path(__file__).resolve().parents[1] / "reference" / "allowed.yaml"
CORPUS_DIRS = ("PyFlyt", "tests", "tools", "examples")

# Mirrors reference/north_star.md. Keep the two in step.
NORTH_STAR_GLOBS = (
    "PyFlyt/base/*.py",
    "PyFlyt/core/components/base.py",
    "PyFlyt/core/components/boosters.py",
    "PyFlyt/core/vehicles/base.py",
    "PyFlyt/core/vehicles/airship.py",
    "PyFlyt/env_base/env_config.py",
    "PyFlyt/env_base/env_payloads.py",
    "PyFlyt/gymnasium_envs/base_env.py",
    "PyFlyt/gymnasium_envs/quadx_envs/quadx_waypoints_base_env.py",
    "PyFlyt/gymnasium_envs/quadx_envs/quadx_waypoints_env.py",
    "PyFlyt/pettingzoo_envs/ma_base_env.py",
    "PyFlyt/pettingzoo_envs/quadx_envs/ma_quadx_hover_env.py",
    "tests/test_vehicles_quadplane.py",
)
# Census areas, most specific first (the chunks of SKILL.md step 1).
AREAS = (
    "PyFlyt/base",
    "PyFlyt/core/components",
    "PyFlyt/core/vehicles",
    "PyFlyt/core",
    "PyFlyt/env_base",
    "PyFlyt/gymnasium_envs",
    "PyFlyt/pettingzoo_envs",
    "tests",
    "tools",
    "examples",
)
# Fingerprints that only mean drift in library code (see `is_library`).
LIBRARY_ONLY = (
    "type:",
    "sig:",
    "env:",
    "stmt:local-import",
    "stmt:init-assert",
    "stmt:module-assert",
    "call:print",
    "call:model_copy(update=)",
    "call:private-attr",
    "call:hasattr-self",
    "call:getattr-default",
    "shape:lax-field",
    "shape:basemodel-not-frozen",
    "shape:config-without-attributes-doc",
    "shape:hook-raises-notimplemented",
    "shape:component-config-built-in-init",
)
# Counted everywhere, but a drift signal only in library code.
HACK_IN_LIBRARY_ONLY = ("import:private-symbol",)
# Constrained aliases that `PyFlyt.base.types` owns (R4).
PYDANTIC_CONSTRAINED = {
    "PositiveFloat",
    "NonNegativeFloat",
    "NegativeFloat",
    "NonPositiveFloat",
    "FiniteFloat",
    "PositiveInt",
    "NonNegativeInt",
    "NegativeInt",
    "NonPositiveInt",
    "StrictStr",
    "StrictInt",
    "StrictBool",
    "StrictFloat",
    "StrictBytes",
    "confloat",
    "conint",
    "constr",
    "conlist",
}
# The roots of config data: pydantic's, and the kernel's frozen one (`PyFlyt/base/config.py`).
DATA_ROOTS = {"BaseModel", "FrozenModel"}
RNG_OK = {"default_rng", "Generator", "SeedSequence", "BitGenerator", "PCG64"}
INFO_NAMES = {"info", "infos", "options", "drone_options"}
DYNAMIC_BUILTINS = {"getattr", "setattr", "delattr"}
RISKY_BUILTINS = {"globals", "locals", "vars", "exec", "eval", "__import__"}
HACK_CALL_PREFIXES = (
    "sys.path.",
    "importlib.import_module",
    "importlib.reload",
    "warnings.filterwarnings",
)
MIN_DUP_STATEMENTS = 3
SUPPRESSION_RE = re.compile(
    r"#\s*(noqa(?::\s*[A-Z0-9, ]+)?|type:\s*ignore(?:\s*\[[^\]]*\])?|pyright:\s*ignore(?:\[[^\]]*\])?|"
    r"pragma:\s*no cover|nosec|codespell:ignore|fmt:\s*(?:off|skip)|isort:\s*skip)"
)
Fingerprint = tuple[int, str, bool]


def is_north_star(rel: str) -> bool:
    """Whether a repo-relative path is a north-star file. `*` stays inside one directory level."""
    path = PurePosixPath(rel)
    return any(
        path.match(g) and len(path.parts) == len(PurePosixPath(g).parts)
        for g in NORTH_STAR_GLOBS
    )


def is_library(rel: str) -> bool:
    """Whether a path is library code: `PyFlyt/`, or the example vehicles users copy."""
    return rel.startswith(("PyFlyt/", "examples/core/custom_uavs/"))


def area_of(rel: str) -> str:
    """The census area (review chunk) a path belongs to."""
    return next((a for a in AREAS if rel.startswith(a + "/")), rel.split("/")[0])


def _dotted(node: ast.AST | None) -> str | None:
    """`a.b.c` for a Name/Attribute chain, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _base(node: ast.expr) -> str | None:
    """Dotted name of a class base, unwrapping a subscript (`Generic[T]` -> `Generic`)."""
    return _dotted(node.value if isinstance(node, ast.Subscript) else node)


def _module_aliases(tree: ast.Module) -> dict[str, str]:
    """Local name -> imported module path, for `import x [as y]` and `from a import b`."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = (
                    a.name if a.asname else a.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    return aliases


def _resolve(dotted: str | None, aliases: dict[str, str]) -> str:
    """Rewrite the head of a dotted name through the import aliases."""
    if not dotted:
        return ""
    head, _, rest = dotted.partition(".")
    if head in aliases:
        return aliases[head] + ("." + rest if rest else "")
    return dotted


def _last(dotted: str | None) -> str:
    """Last segment of a dotted name ('' for None)."""
    return (dotted or "").rsplit(".", 1)[-1]


def _body(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> list[ast.stmt]:
    """A body with its docstring dropped."""
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
    ):
        return body[1:]
    return body


def _decorators(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> set[str]:
    """Last segment of each decorator name (`pydantic.model_validator(...)` -> `model_validator`)."""
    return {
        _last(_dotted(d.func if isinstance(d, ast.Call) else d))
        for d in node.decorator_list
    }


def _is_configlike(cls: ast.ClassDef) -> bool:
    """A pydantic config or spec, matched by name: `*Config`, `*Spec`, or a `BaseModel` / `*Config` base."""
    if cls.name.endswith(("Config", "Spec")):
        return True
    return any(
        _last(_base(b)).endswith(("BaseModel", "FrozenModel", "Config", "Spec"))
        for b in cls.bases
    )


def _is_narrowing(test: ast.expr) -> bool:
    """An assert that only narrows a type: `x is not None`, `isinstance(...)`, `callable(...)`."""
    if isinstance(test, ast.Compare) and any(
        isinstance(o, (ast.Is, ast.IsNot)) for o in test.ops
    ):
        return True
    return isinstance(test, ast.Call) and _dotted(test.func) in {
        "isinstance",
        "callable",
    }


def _only_raises_not_implemented(body: list[ast.stmt]) -> bool:
    """Whether a docstring-stripped body is empty, `pass`, `...`, or `raise NotImplementedError`."""
    for stmt in body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        exc = stmt.exc if isinstance(stmt, ast.Raise) else None
        name = _dotted(exc.func if isinstance(exc, ast.Call) else exc)
        if name != "NotImplementedError":
            return False
    return True


def _annotations(tree: ast.AST) -> Iterator[ast.expr]:
    """Every annotation expression in a tree: arguments, returns, annotated assignments."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]:
                if arg is not None and arg.annotation is not None:
                    yield arg.annotation
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation


def _is_stdlib(module: str) -> bool:
    """Whether a module is in the standard library (a plain tool, not a framework choice)."""
    return module.split(".")[0] in sys.stdlib_module_names


def _generic(tree: ast.Module, aliases: dict[str, str]) -> list[Fingerprint]:
    """Framework-level imports, decorators and bases: RARE candidates, never HACK by themselves."""
    out: list[Fingerprint] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if not a.name.startswith("PyFlyt") and not _is_stdlib(a.name):
                    out.append(
                        (
                            node.lineno,
                            f"import:{'.'.join(a.name.split('.')[:2])}",
                            False,
                        )
                    )
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if not node.module.startswith("PyFlyt") and not _is_stdlib(node.module):
                out.append(
                    (
                        node.lineno,
                        f"import:{'.'.join(node.module.split('.')[:2])}",
                        False,
                    )
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for d in node.decorator_list:
                full = _resolve(
                    _dotted(d.func if isinstance(d, ast.Call) else d), aliases
                )
                if full and not full.startswith("PyFlyt") and full not in dir(builtins):
                    out.append((d.lineno, f"deco:{full}", False))
            if isinstance(node, ast.ClassDef):
                for b in node.bases:
                    name = _base(b)
                    foreign = name is not None and (
                        name.split(".")[0] in aliases or name in dir(builtins)
                    )
                    full = _resolve(name, aliases) if foreign else ""
                    if full and not full.startswith("PyFlyt"):
                        out.append((node.lineno, f"base:{full}", False))
    return out


def _typing(tree: ast.Module) -> list[Fingerprint]:
    """`Any` / `dict[str, Any]` annotations and signature shapes (R9, R13)."""
    out: list[Fingerprint] = []
    for ann in _annotations(tree):
        text = ast.unparse(ann)
        rest = re.sub(r"\b[dD]ict\[str, (typing\.)?Any\]", "", text)
        if rest != text:
            out.append((ann.lineno, "type:dict-str-any", True))
        if re.search(r"\bAny\b", rest):
            out.append((ann.lineno, "type:any-annotation", True))
        if re.search(r"\b(?:(?:np|numpy)\.)?ndarray\b(?!\[)", text):
            # counted, not a drift signal: typed array aliases exist, old code is open (R13)
            out.append((ann.lineno, "type:bare-ndarray", False))
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.args.kwarg is not None:
            out.append((node.args.kwarg.lineno, "sig:var-kwargs", True))
        if node.args.vararg is not None:
            out.append((node.args.vararg.lineno, "sig:var-args", True))
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is None:
                continue
            called = _dotted(default.func) if isinstance(default, ast.Call) else None
            if isinstance(default, (ast.List, ast.Dict, ast.Set)) or called in {
                "dict",
                "list",
                "set",
            }:
                out.append((default.lineno, "sig:mutable-default", True))
            elif called and called.split(".")[0] in {"np", "numpy"}:
                out.append((default.lineno, "sig:ndarray-default", True))
    return out


def _calls(tree: ast.Module, aliases: dict[str, str]) -> list[Fingerprint]:
    """Call-level signals: getattr fallbacks, rng, model_copy(update=), reach-ins, splats."""
    out: list[Fingerprint] = []
    module_dicts = {
        t.id
        for stmt in tree.body
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None
        for t in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
        if isinstance(t, ast.Name)
        and (
            isinstance(stmt.value, ast.Dict)
            or (isinstance(stmt.value, ast.Call) and _dotted(stmt.value.func) == "dict")
        )
    }
    local_classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    main_lines: set[int] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.If) and "__name__" in ast.unparse(stmt.test):
            main_lines.update(range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _resolve(
            _dotted(node), aliases
        ).startswith("pydantic."):
            if node.attr in PYDANTIC_CONSTRAINED:
                out.append((node.lineno, "import:pydantic-constrained", True))
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        full = _resolve(name, aliases)
        line = node.lineno
        if name in DYNAMIC_BUILTINS:
            if not (len(node.args) > 1 and isinstance(node.args[1], ast.Constant)):
                out.append((line, f"call:{name}(dynamic)", True))
            elif name == "getattr" and len(node.args) == 3:
                out.append((line, "call:getattr-default", True))
            elif name == "setattr":
                out.append((line, "call:setattr", True))
        elif name == "hasattr" and node.args and _dotted(node.args[0]) == "self":
            out.append((line, "call:hasattr-self", True))
        elif name in RISKY_BUILTINS:
            out.append((line, f"call:{name}", True))
        elif name == "print" and line not in main_lines:
            out.append((line, "call:print", True))
        elif full.startswith(HACK_CALL_PREFIXES):
            out.append((line, f"call:{full}", True))
        elif full.startswith("numpy.random."):
            tail = _last(full)
            unseeded = not node.keywords and (
                not node.args
                or (
                    isinstance(node.args[0], ast.Constant)
                    and node.args[0].value is None
                )
            )
            if tail == "RandomState":
                out.append((line, "rng:RandomState", True))
            elif tail == "default_rng" and unseeded:
                out.append((line, "rng:unseeded-default-rng", True))
            elif tail not in RNG_OK:
                out.append((line, "rng:module-level-np-random", True))
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            receiver = node.func.value
            if attr == "model_copy" and any(k.arg == "update" for k in node.keywords):
                out.append((line, "call:model_copy(update=)", True))
            # a class of this module calling its own private static by name is not a reach-in
            own = _dotted(receiver) in {"self", "cls", *local_classes} or (
                isinstance(receiver, ast.Call) and _dotted(receiver.func) == "super"
            )
            if attr.startswith("_") and not attr.startswith("__") and not own:
                out.append((line, "call:private-attr", True))
        if (
            any(k.arg == "discriminator" for k in node.keywords)
            or _last(name) == "Discriminator"
        ):
            out.append((line, "shape:hand-discriminated-union", True))
        for k in node.keywords:
            if (
                k.arg is None
                and isinstance(k.value, ast.Name)
                and k.value.id in module_dicts
            ):
                out.append((line, "call:module-dict-splat", True))
    return out


def _statements(tree: ast.Module, rel: str) -> list[Fingerprint]:
    """Statement-level signals: imports, assignments to info dicts, excepts, registries."""
    out: list[Fingerprint] = []
    local_classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    for node in tree.body:
        if isinstance(node, ast.Assert):
            out.append((node.lineno, "stmt:module-assert", True))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "pydantic" and not rel.startswith("PyFlyt/base/"):
                if any(a.name in PYDANTIC_CONSTRAINED for a in node.names):
                    out.append((node.lineno, "import:pydantic-constrained", True))
            if node.module != "__future__":
                for a in node.names:
                    if a.name.startswith("_") and not a.name.startswith("__"):
                        out.append((node.lineno, "import:private-symbol", True))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    out.append((sub.lineno, "stmt:local-import", True))
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            out.append((node.lineno, f"stmt:{type(node).__name__.lower()}", True))
        elif isinstance(node, ast.ExceptHandler):
            caught = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
            broad = node.type is None or any(
                _dotted(t) in {"Exception", "BaseException"} for t in caught if t
            )
            swallow = all(isinstance(s, (ast.Pass, ast.Continue)) for s in node.body)
            if broad:
                out.append(
                    (
                        node.lineno,
                        "except:broad" + ("+swallow" if swallow else ""),
                        swallow,
                    )
                )
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if (
                    isinstance(t, ast.Subscript)
                    and _last(_dotted(t.value)) in INFO_NAMES
                    and isinstance(t.slice, ast.Constant)
                    and isinstance(t.slice.value, str)
                ):
                    out.append((node.lineno, "env:info-key-write", True))
            value = node.value
            if (
                isinstance(value, ast.Call)
                and _last(_dotted(value.func)) == "AnyVariant"
                and value.args
            ):
                root = _dotted(value.args[0])
                if root and root not in local_classes:
                    # counted, not a drift signal: where the alias lives is open (patterns.md)
                    out.append((node.lineno, "shape:anyvariant-away-from-root", False))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "update"
                and _last(_dotted(node.func.value)) in INFO_NAMES
                and node.args
                and isinstance(node.args[0], ast.Dict)
            ):
                out.append((node.lineno, "env:info-key-write", True))
        elif isinstance(node, ast.Dict) and len(node.keys) >= 2:
            values = [_last(_dotted(v)) for v in node.values]
            classes = all(v[:1].isupper() and not v.isupper() for v in values)
            if classes and all(
                isinstance(k, ast.Constant) and isinstance(k.value, str)
                for k in node.keys
            ):
                out.append((node.lineno, "shape:class-dict-registry", True))
    has_defs = any(
        isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in ast.walk(tree)
    )
    future = any(
        isinstance(n, ast.ImportFrom) and n.module == "__future__" for n in tree.body
    )
    if has_defs and not future and not rel.endswith("__init__.py"):
        out.append((1, "shape:missing-future-import", True))
    return out


def _lax_kind(annotation: ast.expr) -> str | None:
    """`bool`, `str` or `int` when a field annotation is that bare builtin (alone or in a `|` union)."""
    parts: list[ast.expr] = []
    stack = [annotation]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            stack += [node.left, node.right]
        else:
            parts.append(node)
    kinds = [
        p.id
        for p in parts
        if isinstance(p, ast.Name) and p.id in {"bool", "str", "int"}
    ]
    plain = all(isinstance(p, (ast.Name, ast.Constant)) for p in parts)
    return kinds[0] if kinds and plain else None


def _config_class(cls: ast.ClassDef, aliases: dict[str, str]) -> list[Fingerprint]:
    """Signals on one config-like class: base, fields, validators, instantiate (R1, R2, R4, R5)."""
    out: list[Fingerprint] = []
    bases = {_resolve(_base(b), aliases) for b in cls.bases}
    methods = {
        m.name: m
        for m in cls.body
        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    kernel = cls.name in {"FrozenModel", "ClassConfig"}  # the kernel roots themselves
    named = cls.name.endswith("Config")
    data_root = any(_last(b) in DATA_ROOTS for b in bases)
    if data_root and not kernel and (named or "instantiate" in methods):
        out.append((cls.lineno, "shape:config-not-classconfig", True))
    if "pydantic.BaseModel" in bases and cls.name != "FrozenModel":
        # config data derives from the kernel's frozen, extra-forbidding base (R1)
        out.append((cls.lineno, "shape:basemodel-not-frozen", True))
    fields = [
        s
        for s in cls.body
        if isinstance(s, ast.AnnAssign)
        and isinstance(s.target, ast.Name)
        and not s.target.id.startswith("_")
        and "ClassVar" not in ast.unparse(s.annotation)
    ]
    if fields and "Attributes:" not in (ast.get_docstring(cls) or ""):
        out.append((cls.lineno, "shape:config-without-attributes-doc", True))
    for field in fields:
        kind = _lax_kind(field.annotation)
        if kind:
            out.append((field.lineno, f"shape:lax-field({kind})", True))
    for name, method in methods.items():
        decos = _decorators(method)
        if decos & {"model_validator", "field_validator"} and not name.startswith(
            "_check_"
        ):
            out.append((method.lineno, "shape:validator-name", True))
        for sub in ast.walk(method):
            if isinstance(sub, ast.Assert) and not _is_narrowing(sub.test):
                out.append((sub.lineno, "stmt:config-assert", True))
        if name == "model_post_init" and any(
            isinstance(s, (ast.Raise, ast.Assert)) for s in ast.walk(method)
        ):
            out.append((method.lineno, "shape:post-init-validation", True))
        if name == "instantiate" and "abstractmethod" not in decos:
            body = _body(method)
            if _only_raises_not_implemented(body):
                continue
            returns = [s for s in ast.walk(method) if isinstance(s, ast.Return)]
            built = [
                isinstance(r.value, ast.Call)
                and _last(_dotted(r.value.func))[:1].isupper()
                for r in returns
            ]
            if not returns or not all(built):
                out.append((method.lineno, "shape:instantiate-not-constructor", True))
            elif len(body) > 1:
                out.append((method.lineno, "shape:instantiate-does-work", True))
    return out


def _plain_class(cls: ast.ClassDef) -> list[Fingerprint]:
    """Signals on a class that is not a config: asserts and config construction in `__init__`, hooks."""
    out: list[Fingerprint] = []
    for stmt in cls.body:
        # a PettingZoo base that opts into per-substep results (patterns.md, Open)
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            names = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            flag = any(_dotted(t) == "results_per_substep" for t in names)
            if (
                flag
                and isinstance(stmt.value, ast.Constant)
                and stmt.value.value is True
            ):
                out.append((stmt.lineno, "env:per-substep-results", True))
    for method in cls.body:
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if method.name == "__getattr__":
            out.append((method.lineno, "shape:dunder-getattr", True))
        raises_only = bool(_body(method)) and all(
            isinstance(s, ast.Raise) for s in _body(method)
        )
        if raises_only and _only_raises_not_implemented(_body(method)):
            if "abstractmethod" not in _decorators(method):
                out.append((method.lineno, "shape:hook-raises-notimplemented", True))
        if method.name == "__init__":
            for sub in ast.walk(method):
                if isinstance(sub, ast.Assert) and not _is_narrowing(sub.test):
                    out.append((sub.lineno, "stmt:init-assert", True))
                built = _last(_dotted(sub.func)) if isinstance(sub, ast.Call) else ""
                # `XConfig()` with no argument is the default for an optional
                # `config` parameter (patterns.md 5.2), not a config assembled here
                assembled = isinstance(sub, ast.Call) and bool(sub.args or sub.keywords)
                if built.endswith("Config") and built[:1].isupper() and assembled:
                    out.append(
                        (sub.lineno, "shape:component-config-built-in-init", True)
                    )
        if method.name == "step":
            for outer in ast.walk(method):
                if not isinstance(outer, (ast.For, ast.While)):
                    continue
                inner = [
                    n for s in outer.body for n in ast.walk(s) if isinstance(n, ast.For)
                ]
                calls = [
                    c
                    for loop in inner
                    for c in ast.walk(loop)
                    if isinstance(c, ast.Call)
                ]
                if any(_last(_dotted(c.func)).endswith("_by_id") for c in calls):
                    out.append((outer.lineno, "env:per-substep-results", True))
    return out


def _tests(tree: ast.Module, aliases: dict[str, str]) -> list[Fingerprint]:
    """Test-suite signals (R12): raises without match, MANIFEST entries, disconnect outside finally."""
    out: list[Fingerprint] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and _resolve(_dotted(node.func), aliases) == "pytest.raises"
        ):
            if not any(k.arg == "match" for k in node.keywords):
                out.append((node.lineno, "test:raises-without-match", True))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            guarded = {
                id(n)
                for t in ast.walk(node)
                if isinstance(t, ast.Try)
                for s in t.finalbody
                for n in ast.walk(s)
            }
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "disconnect"
                    and id(sub) not in guarded
                ):
                    out.append((sub.lineno, "test:disconnect-outside-finally", True))
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(
            node.value, ast.Dict
        ):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(t, ast.Name) and t.id == "MANIFEST" for t in targets):
                continue
            for key, value in zip(node.value.keys, node.value.values):
                if key is None or isinstance(value, ast.Lambda):
                    out.append((value.lineno, "test:manifest-lambda", True))
                elif (
                    isinstance(key, ast.Constant)
                    and _dotted(value) != f"rollout_{key.value}"
                ):
                    out.append((value.lineno, "test:manifest-name-mismatch", True))
    return out


def scan(source: str, rel: str) -> list[Fingerprint]:
    """Every (line, fingerprint, is_hack) of one module, given its repo-relative path."""
    tree = ast.parse(source, filename=rel)
    aliases = _module_aliases(tree)
    out = (
        _generic(tree, aliases)
        + _typing(tree)
        + _calls(tree, aliases)
        + _statements(tree, rel)
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            out += (
                _config_class(node, aliases)
                if _is_configlike(node)
                else _plain_class(node)
            )
    out += [(line, fp, True) for line, fp in shape(source)[1]]
    if rel.startswith("tests/"):
        out += _tests(tree, aliases)
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            m = SUPPRESSION_RE.search(tok.string)
            if not m:
                continue
            text = re.sub(r"\s+", " ", m.group(1)).strip()
            if text.startswith("type:"):
                out.append((tok.start[0], "suppress:type-ignore", True))
            elif text == "pyright: ignore":
                out.append((tok.start[0], "suppress:pyright-ignore-bare", True))
            else:
                # a rule-scoped pyright ignore is the canonical form (R13): counted, RARE at most
                out.append(
                    (tok.start[0], f"suppress:{text}", not text.startswith("pyright:"))
                )
    library = is_library(rel)
    scoped: set[Fingerprint] = set()
    for line, fp, hack in out:
        if fp.startswith(LIBRARY_ONLY) and not library:
            continue
        if fp.startswith("rng:unseeded") and not (library or rel.startswith("tests/")):
            continue
        scoped.add(
            (line, fp, hack and (library or not fp.startswith(HACK_IN_LIBRARY_ONLY)))
        )
    return sorted(scoped)


def fingerprints(path: Path) -> list[Fingerprint]:
    """Every (line, fingerprint, is_hack) in one file."""
    return scan(path.read_text(), str(path.relative_to(REPO)))


def body_hashes(source: str) -> list[tuple[int, str]]:
    """(line, hash) for every function body of `MIN_DUP_STATEMENTS`+ statements, docstring and name stripped."""
    out: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = _body(node)
            if len(body) >= MIN_DUP_STATEMENTS:
                digest = hashlib.sha256(
                    "".join(ast.dump(s) for s in body).encode()
                ).hexdigest()[:10]
                out.append((node.lineno, digest))
    return out


def shape(source: str) -> tuple[dict[str, object], list[tuple[int, str]]]:
    """How one file is built: configs, specs, instances, data models, presets.

    Names are matched, not resolved across files: a `*Config` class is a
    config, a `*Spec` class is a spec, a class whose `__init__` takes `config`
    is an instance, any other class on `BaseModel` is an inline model.

    Args:
        source (str): the module source.

    Returns:
        tuple[dict[str, object], list[tuple[int, str]]]: the SHAPE summary and
            the (line, fingerprint) structural signals.
    """
    tree = ast.parse(source)
    aliases = _module_aliases(tree)
    counts = {
        "configs": 0,
        "specs": 0,
        "instances": 0,
        "models_inline": 0,
        "validators": 0,
    }
    non_pydantic: list[str] = []
    signals: list[tuple[int, str]] = []
    for c in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        bases = {_resolve(_base(b), aliases) for b in c.bases}
        decos = {
            _resolve(_dotted(d.func if isinstance(d, ast.Call) else d), aliases)
            for d in c.decorator_list
        }
        kind = next(
            (
                b.split(".")[-1]
                for b in sorted(bases)
                if b in {"typing.NamedTuple", "typing.TypedDict"}
            ),
            None,
        )
        kind = "dataclass" if "dataclasses.dataclass" in decos else kind
        if c.name.endswith("Config"):
            counts["configs"] += 1
        elif c.name.endswith("Spec"):
            counts["specs"] += 1
        elif any(_last(b) in DATA_ROOTS for b in bases):
            counts["models_inline"] += 1
        elif kind:
            non_pydantic.append(f"{c.name}({kind})")
            # a `*Context` NamedTuple of runtime handles is the canonical shape (patterns.md §1)
            if not (kind == "NamedTuple" and c.name.endswith("Context")):
                signals.append((c.lineno, f"shape:non-pydantic-data({kind})"))
        init = next(
            (
                m
                for m in c.body
                if isinstance(m, ast.FunctionDef) and m.name == "__init__"
            ),
            None,
        )
        if (
            init is not None
            and len(init.args.args) > 1
            and init.args.args[1].arg == "config"
        ):
            counts["instances"] += 1
        counts["validators"] += sum(
            1
            for m in c.body
            if isinstance(m, ast.FunctionDef)
            and _decorators(m) & {"model_validator", "field_validator"}
        )
    presets = sum(
        1
        for n in tree.body
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        and isinstance(n.value, ast.Call)
        and _last(_dotted(n.value.func)).endswith("Config")
    )
    loose = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
    ]
    summary: dict[str, object] = {
        "lines": len(source.splitlines()),
        **{k: counts[k] for k in ("configs", "specs", "instances", "models_inline")},
        "non_pydantic": ",".join(non_pydantic) or "-",
        "public_functions": len(loose),
        "validators": counts["validators"],
        "presets": presets,
    }
    return summary, signals


def corpus() -> list[Path]:
    """Committed Python files under `CORPUS_DIRS`."""
    files = subprocess.run(
        ["git", "ls-files", "--", *CORPUS_DIRS],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return sorted(
        {REPO / f for f in files if f.endswith(".py") and (REPO / f).exists()}
    )


def added_lines(ref: str, path: Path) -> set[int]:
    """Line numbers added in `path` since `ref` (whole file if untracked)."""
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(path)], cwd=REPO, capture_output=True
    )
    if tracked.returncode != 0:
        return set(range(1, len(path.read_text().splitlines()) + 1))
    diff = subprocess.run(
        ["git", "diff", "-U0", ref, "--", str(path)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lines: set[int] = set()
    for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", diff, re.M):
        start, count = int(m.group(1)), int(m.group(2) or 1)
        lines.update(range(start, start + count))
    return lines


def _source_token(fp: str) -> str | None:
    """The literal source text a fingerprint stands for, or None when the fingerprint is a label."""
    family, _, rest = fp.partition(":")
    if family == "import" and rest not in {"private-symbol", "pydantic-constrained"}:
        return rest
    if family in {"deco", "base"}:
        return rest.split(".")[-1]
    if family == "rng" and rest == "RandomState":
        return rest
    return None


def _line_date(rel: str, line: int) -> str | None:
    """Commit date of one line (`git blame`), or None when the line is not committed."""
    out = subprocess.run(
        ["git", "blame", "--porcelain", "-L", f"{line},{line}", "--", rel],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout
    m = re.search(r"^committer-time (\d+)$", out, re.M)
    if not out or out.startswith("0000000000") or not m:
        return None
    return datetime.fromtimestamp(int(m.group(1)), tz=timezone.utc).strftime("%Y-%m-%d")


def first_seen(fp: str, sites: list[tuple[str, int]]) -> str:
    """Date the fingerprint first entered the repo (best effort).

    A fingerprint that names source text (`import:<module>`, `deco:`, `base:`)
    is dated by the first commit whose diff adds that text. A label fingerprint
    (`shape:`, `stmt:`, `call:`, ...) is dated by the earliest committed line
    among `sites`. `new` means no site is committed yet.

    Args:
        fp (str): the fingerprint.
        sites (list[tuple[str, int]]): (repo-relative path, line) of target and repo copies.

    Returns:
        str: an ISO date, or `new`.
    """
    token = _source_token(fp)
    if token is not None:
        out = subprocess.run(
            [
                "git",
                "log",
                "--reverse",
                "--format=%cs",
                "-S",
                token,
                "--",
                *CORPUS_DIRS,
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
        ).stdout.split()
        return out[0] if out else "new"
    dates = [d for rel, line in sites if (d := _line_date(rel, line))]
    return min(dates) if dates else "new"


def parse_allowed(text: str) -> list[dict[str, str]]:
    """Parse `allowed.yaml`: a flat list of `- key: value` maps (stdlib only, no inline comments)."""
    entries: list[dict[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- "):
            entries.append({})
            line = line[2:]
        key, sep, value = line.partition(":")
        if not sep or not entries:
            raise ValueError(f"allowed.yaml: cannot parse line {raw!r}")
        value = value.strip()
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        entries[-1][key.strip()] = value
    return entries


def load_allowed() -> list[dict[str, str]]:
    """Entries of reference/allowed.yaml."""
    return parse_allowed(ALLOWED_FILE.read_text()) if ALLOWED_FILE.exists() else []


def resolve_targets(paths: list[str]) -> list[Path]:
    """Target .py files, each resolved to an absolute path inside the repo.

    A relative path is taken from the current directory when it exists there,
    else from the repo root. Missing paths and paths outside the repo are
    skipped with a `SKIPPED` line, never a crash.

    Args:
        paths (list[str]): files or directories.

    Returns:
        list[Path]: the Python files to census.
    """
    targets: list[Path] = []
    for p in paths:
        raw = Path(p)
        path = (
            raw.resolve()
            if raw.is_absolute() or raw.exists()
            else (REPO / raw).resolve()
        )
        if not path.is_relative_to(REPO):
            print(f"SKIPPED {p} (outside the repo)")
            continue
        if not path.exists():
            print(f"SKIPPED {p} (missing)")
            continue
        targets += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return [t for t in targets if "__pycache__" not in t.parts]


def census_table(paths: list[str]) -> int:
    """Print every fingerprint with its file and site counts, split by area, most common first.

    Args:
        paths (list[str]): restrict the table to these paths; empty means the whole corpus.

    Returns:
        int: process exit code.
    """
    files = resolve_targets(paths) if paths else corpus()
    by_fp: dict[str, dict[Path, int]] = defaultdict(lambda: defaultdict(int))
    hack: dict[str, bool] = {}
    for f in files:
        try:
            for _, fp, is_hack in fingerprints(f):
                by_fp[fp][f] += 1
                hack[fp] = hack.get(fp, False) or is_hack
        except (SyntaxError, UnicodeDecodeError) as e:
            print(f"PARSE-ERROR {f.relative_to(REPO)}  {e}")
    print(
        f"# census of {len(files)} files: files  sites  class  fingerprint  [area=files]"
    )
    for fp, sites in sorted(by_fp.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        areas: dict[str, int] = defaultdict(int)
        for f in sites:
            areas[area_of(str(f.relative_to(REPO)))] += 1
        top = ", ".join(
            f"{a}={n}" for a, n in sorted(areas.items(), key=lambda kv: -kv[1])
        )
        kind = "HACK" if hack[fp] else "seen"
        print(f"{len(sites):>4}  {sum(sites.values()):>5}  {kind}  {fp}  [{top}]")
    return 0


_DRIFT = '''
"""Drift shapes, one per fingerprint."""
import numpy as np
from typing import Any
from pydantic import BaseModel, PositiveFloat, model_validator
from PyFlyt.core.thing import _helper
from PyFlyt.core.vehicles.multirotor import MixerConfig
_PARAMS = {"a": 1.0}
KINDS = {"rotor": RotorsConfig, "wing": WingsConfig}
AnyMixerConfig = AnyVariant(MixerConfig)
class GainsConfig(BaseModel):
    kp: float
    flag: bool
    def model_post_init(self, context: Any, /) -> None:
        if self.kp < 0:
            raise ValueError("kp")
    @model_validator(mode="after")
    def _validate_kp(self) -> GainsConfig:
        assert self.kp > 0, "kp"
        return self
    def instantiate(self):
        return self
class WorkConfig(ClassConfig):
    """Work.

    Attributes:
        n (int): count.
    """
    n: int
    def instantiate(self, ctx: DroneContext) -> Work:
        if self.n > 3:
            raise ValueError("n")
        return Work(self, ctx)
class Work(ClassInstance):
    def __init__(self, config: WorkConfig, ctx: DroneContext, opts: dict[str, Any] = dict()) -> None:
        assert config.n > 0, f"{config.n=}"
        self.rotors = RotorsConfig(rotors=config.rotors).instantiate(ctx)
        self.spec = RotorSpec(**_PARAMS)
        self.rng = np.random.RandomState(0)
    def reset(self, *args, **kwargs):
        state = getattr(self, "state", None)
        if hasattr(self, "aviary"):
            self.other._poke()
        self.info["collision"] = True
        self.noise = np.random.uniform(0, 1)
        self.rng2 = np.random.default_rng()
        return self.config.model_copy(update={"n": 2})  # type: ignore
    def hook(self):
        raise NotImplementedError
    def step(self, actions):
        for _ in range(self.ratio):
            for ag in self.agents:
                self.compute_observation_by_id(ag)
        x = 1  # pyright: ignore
        y = 2  # noqa
class SubstepEnv(BaseEnv):
    results_per_substep = True
'''
_CANONICAL = '''
"""Canonical shapes: none of the drift fingerprints fire."""
from __future__ import annotations
import numpy as np
from pydantic import Field, model_validator
from PyFlyt.base import FrozenModel
from PyFlyt.base.types import PositiveFloat, StrictBool
class ThingSpec(FrozenModel):
    """One thing.

    Attributes:
        tau (PositiveFloat): lag.
        on (StrictBool): flag.
    """
    tau: PositiveFloat
    on: StrictBool
    @model_validator(mode="after")
    def _check_tau(self) -> ThingSpec:
        """Checks tau."""
        if self.tau > 10:
            raise ValueError("`tau`")
        return self
class ThingsConfig(ComponentConfig):
    """Things.

    Attributes:
        things (list[ThingSpec]): one per thing.
    """
    things: list[ThingSpec] = Field(min_length=1)
    def instantiate(self, ctx: DroneContext) -> Things:
        """Builds."""
        return Things(self, ctx)
class Things(ComponentInstance):
    """Live things."""
    def __init__(self, config: ThingsConfig, ctx: DroneContext) -> None:
        """Stacks."""
        super().__init__(config, ctx)
        self.tau = np.array([t.tau for t in config.things])
        assert self.tau is not None
    def physics_update(self, pwm: np.ndarray) -> None:
        """Hot path: a command assert with a message is legit (R11)."""
        assert np.all(pwm >= 0.0), f"{pwm=}"
        pwm += self.ctx.np_random.normal(size=pwm.shape)
        Things._jitted_scale(pwm)
    def step(self, actions: np.ndarray) -> None:
        """Results once, after the physics loop."""
        for _ in range(self.ratio):
            self.aviary.step()
        for ag in self.agents:
            self.pop_obs_by_id(ag)
class ThingEnv(BaseEnv):
    """An env takes its config, or builds the default one."""
    results_per_substep: bool = False
    def __init__(self, config: None | ThingsConfig = None) -> None:
        """Builds."""
        super().__init__(config if config is not None else ThingsConfig())
if TYPE_CHECKING:
    AnyThingConfig = ComponentConfig
else:
    AnyThingConfig = AnyVariant(ThingsConfig)
'''
_TEST = '''
"""Test shapes."""
from __future__ import annotations
import pytest
MANIFEST = {"a": rollout_a, "b": (lambda: _rollout(B)), "comp_c": rollout_c}
def test_x():
    """Docstring."""
    env = _make_env()
    with pytest.raises(ValueError):
        env.set_mode(9)
    with pytest.raises(ValueError, match="mode"):
        env.set_mode(9)
    env.disconnect()
def test_y():
    """Docstring."""
    env = _make_env()
    try:
        env.step()
    finally:
        env.disconnect()
'''
_EXPECT_DRIFT = {
    "call:getattr-default": [41],
    "call:hasattr-self": [42],
    "call:model_copy(update=)": [47],
    "call:module-dict-splat": [38],
    "call:private-attr": [43],
    "env:info-key-write": [44],
    "env:per-substep-results": [51, 57],
    "import:private-symbol": [6],
    "import:pydantic-constrained": [5],
    "rng:RandomState": [39],
    "rng:module-level-np-random": [45],
    "rng:unseeded-default-rng": [46],
    "shape:class-dict-registry": [9],
    "shape:component-config-built-in-init": [37],
    "shape:basemodel-not-frozen": [11],
    "shape:config-not-classconfig": [11],
    "shape:config-without-attributes-doc": [11],
    "shape:hook-raises-notimplemented": [48],
    "shape:instantiate-does-work": [30],
    "shape:instantiate-not-constructor": [21],
    "shape:lax-field(bool)": [13],
    "shape:lax-field(int)": [29],
    "shape:missing-future-import": [1],
    "shape:post-init-validation": [14],
    "shape:validator-name": [18],
    "sig:mutable-default": [35],
    "sig:var-args": [40],
    "sig:var-kwargs": [40],
    "stmt:config-assert": [19],
    "stmt:init-assert": [36],
    "suppress:noqa": [55],
    "suppress:pyright-ignore-bare": [54],
    "suppress:type-ignore": [47],
    "type:any-annotation": [14],
    "type:dict-str-any": [35],
}
_EXPECT_TEST = {
    "test:disconnect-outside-finally": [13],
    "test:manifest-lambda": [5],
    "test:manifest-name-mismatch": [5],
    "test:raises-without-match": [9],
}


def self_check() -> int:
    """Assert every fingerprint fires on its drift shape and stays quiet on the canonical one.

    Returns:
        int: process exit code.
    """

    def hits(source: str, rel: str) -> dict[str, list[int]]:
        found: dict[str, list[int]] = defaultdict(list)
        for line, fp, is_hack in scan(source, rel):
            if is_hack:
                found[fp].append(line)
        return dict(found)

    drift = hits(_DRIFT, "PyFlyt/_self_check_/x.py")
    assert drift == _EXPECT_DRIFT, {
        k: (drift.get(k), _EXPECT_DRIFT.get(k))
        for k in drift.keys() | _EXPECT_DRIFT
        if drift.get(k) != _EXPECT_DRIFT.get(k)
    }
    canonical = hits(_CANONICAL, "PyFlyt/_self_check_/y.py")
    assert canonical == {}, canonical
    counted = {fp for _, fp, is_hack in scan(_CANONICAL, "PyFlyt/x.py") if not is_hack}
    assert "type:bare-ndarray" in counted, counted
    # tiers: library-only fingerprints vanish outside library code; the kernel may import from pydantic
    script = hits(_DRIFT, "tools/_self_check_.py")
    assert not [fp for fp in script if fp.startswith(LIBRARY_ONLY)], script
    assert "import:private-symbol" not in script and "rng:RandomState" in script, script
    assert "import:pydantic-constrained" not in hits(_DRIFT, "PyFlyt/base/x.py")
    tests = hits(_TEST, "tests/test_self_check.py")
    assert tests == _EXPECT_TEST, tests
    assert not [fp for fp in hits(_TEST, "PyFlyt/x.py") if fp.startswith("test:")]
    twin = "def f(a):\n    b = a + 1\n    c = b * 2\n    return c\n"
    assert body_hashes(twin)[0][1] == body_hashes(twin.replace("def f", "def g"))[0][1]
    assert body_hashes("def f(a):\n    return a\n") == []
    allowed = parse_allowed(
        '# c\n- fingerprint: "shape:x"\n  path: "tests/*"\n  reason: r: s\n  date: 2026-12-10\n'
    )
    assert allowed == [
        {
            "fingerprint": "shape:x",
            "path": "tests/*",
            "reason": "r: s",
            "date": "2026-12-10",
        }
    ]
    assert is_north_star("PyFlyt/base/types.py") and not is_north_star(
        "PyFlyt/core/simulation.py"
    )
    assert (
        area_of("PyFlyt/core/wind/base.py") == "PyFlyt/core"
        and area_of("tests/golden/x.py") == "tests"
    )
    print("self-check: ok")
    return 0


def main() -> int:
    """Print the drift census for the target paths.

    Returns:
        int: process exit code.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="assert every fingerprint on fixed snippets",
    )
    parser.add_argument(
        "--census",
        action="store_true",
        help="repo-wide fingerprint table instead of a target report",
    )
    parser.add_argument("--diff", metavar="REF")
    parser.add_argument("--rare", type=int, default=2)
    parser.add_argument("--age", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        return self_check()
    if args.census:
        return census_table(args.paths)

    targets = resolve_targets(args.paths)
    target_set = set(targets)
    files = corpus()
    north_star = {f for f in files if is_north_star(str(f.relative_to(REPO)))}
    repo_files: dict[str, set[Path]] = defaultdict(set)
    repo_first_line: dict[tuple[str, Path], int] = {}
    # every function body in the repo and in the targets: a copy inside one target file, or across two
    # target files, is a DUP too. Only which sites get reported is narrowed by --diff.
    all_bodies: dict[str, list[str]] = defaultdict(list)
    for f in sorted(set(files) | target_set):
        try:
            if f not in target_set:
                for line, fp, _ in fingerprints(f):
                    repo_files[fp].add(f)
                    repo_first_line.setdefault((fp, f), line)
            for line, digest in body_hashes(f.read_text()):
                all_bodies[digest].append(f"{f.relative_to(REPO)}:{line}")
        except (SyntaxError, UnicodeDecodeError):
            continue
    reported_bodies: dict[str, list[str]] = defaultdict(list)

    allowed = load_allowed()
    allowed_hits: list[str] = []
    rows: list[tuple[str, str, int, str, int, int, list[str]]] = []
    for t in targets:
        rel = str(t.relative_to(REPO))
        try:
            source = t.read_text()
            fps = scan(source, rel)
        except (SyntaxError, UnicodeDecodeError) as e:
            print(f"PARSE-ERROR {rel}  {e}")
            continue
        summary, _ = shape(source)
        if int(str(summary["lines"])) > 20:
            print(f"SHAPE  {rel}  " + " ".join(f"{k}={v}" for k, v in summary.items()))
        keep = added_lines(args.diff, t) if args.diff else None
        for line, digest in body_hashes(source):
            if keep is None or line in keep:
                reported_bodies[digest].append(f"{rel}:{line}")
        for line, fp, is_hack in fps:
            if keep is not None and line not in keep:
                continue
            users = repo_files.get(fp, set())
            if not is_hack and len(users) > args.rare:
                continue
            rule = next(
                (
                    a
                    for a in allowed
                    if a.get("fingerprint") == fp
                    and fnmatch.fnmatch(rel, a.get("path", "*"))
                ),
                None,
            )
            if rule:
                allowed_hits.append(
                    f"ALLOWED {fp}  {rel}:{line}  ({rule.get('reason', '')})"
                )
                continue
            copies = sorted(str(u.relative_to(REPO)) for u in users)[:5]
            rows.append(
                (
                    "HACK" if is_hack else "RARE",
                    rel,
                    line,
                    fp,
                    len(users),
                    len(users & north_star),
                    copies,
                )
            )

    grouped: dict[tuple[str, str, str], list[tuple[int, int, int, list[str]]]] = (
        defaultdict(list)
    )
    for kind, rel, line, fp, n, ns, copies in rows:
        grouped[(kind, rel, fp)].append((line, n, ns, copies))
    ages: dict[str, str] = {}
    for (kind, rel, fp), found in sorted(grouped.items()):
        lines = ",".join(str(n) for n in sorted({h[0] for h in found}))
        _, n, ns, copies = found[0]
        age = ""
        if args.age:
            if fp not in ages:
                sites = [
                    (r, h[0])
                    for (_, r, f), hs in grouped.items()
                    if f == fp
                    for h in hs
                ]
                sites += [(c, repo_first_line[(fp, REPO / c)]) for c in copies]
                ages[fp] = first_seen(fp, sites)
            age = f" first={ages[fp]}"
        tail = f"  copies: {', '.join(copies)}" if copies else ""
        print(f"{kind:<6} {rel}:{lines}  {fp}  [repo={n} ns={ns}{age}]{tail}")
    for digest, sites in sorted(reported_bodies.items()):
        twins = [s for s in all_bodies[digest] if s != sites[0]]
        if twins:
            print(f"DUP    {sites[0]}  same function body as: {', '.join(twins[:5])}")
    for line in allowed_hits:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
