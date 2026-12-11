"""Tests that every task environment is isolated from the other task environments.

Owner ruling R20 (2026-12-11): a task env module does not import another task
env module, so no task env or task env config subclasses another. Shared logic
lives in the family base or in a module that is not a task env. The check reads
the source with ``ast``; it imports nothing.

A task env module is a ``*_env.py`` file in a family package
(``PyFlyt/gymnasium_envs/<family>_envs/`` or ``PyFlyt/pettingzoo_envs/<family>_envs/``) whose
name does not end in ``_base_env.py``. A new task env is covered with no edit
here.

Covers:
    1. No task env module of the repository imports another task env module.
    2. The check finds the task envs: a floor on their count.
    3. The check flags the two former shapes, a task config on a task config and
       a task base in a task env module, and passes a `_base_env` import.
"""

from __future__ import annotations

import ast
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# the count on the day this file was written (15 Gymnasium, 6 PettingZoo);
# discovery may grow, never shrink
_MIN_TASK_ENV_MODULES = 21


def _task_env_modules(root: Path) -> dict[str, Path]:
    """Finds every task env module under a source root.

    Args:
        root (Path): the directory that holds the `PyFlyt` package.

    Returns:
        dict[str, Path]: the file of each task env module, by dotted name.
    """
    modules: dict[str, Path] = {}
    for layer in ("gymnasium_envs", "pettingzoo_envs"):
        for path in sorted((root / "PyFlyt" / layer).glob("*_envs/*_env.py")):
            if path.name.endswith("_base_env.py"):
                continue
            dotted = ".".join(path.relative_to(root).with_suffix("").parts)
            modules[dotted] = path
    return modules


def _imported_modules(path: Path, module: str) -> set[str]:
    """Lists every module a source file may import, by dotted name.

    For ``from a.b import c`` both ``a.b`` and ``a.b.c`` are listed, since
    ``c`` can be a submodule. A relative import is resolved against `module`.

    Args:
        path (Path): the source file.
        module (str): the dotted name of the module in `path`.

    Returns:
        set[str]: the dotted names.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = module.split(".")[: -node.level]
                base = ".".join([*package, node.module] if node.module else package)
            else:
                base = node.module or ""
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def _cross_imports(root: Path) -> list[tuple[str, str]]:
    """Finds every task env module that imports another task env module.

    Args:
        root (Path): the directory that holds the `PyFlyt` package.

    Returns:
        list[tuple[str, str]]: the (importer, imported) pairs, sorted.
    """
    modules = _task_env_modules(root)
    return sorted(
        (importer, imported)
        for importer, path in modules.items()
        for imported in _imported_modules(path, importer)
        if imported in modules and imported != importer
    )


def _write(root: Path, relative: str, text: str) -> None:
    """Writes one source file of a fake source tree.

    Args:
        root (Path): the root of the fake tree.
        relative (str): the file path under `root`.
        text (str): the source.
    """
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_no_task_env_imports_another_task_env() -> None:
    """Each task env depends on its family base only, never on a sibling task env."""
    assert _cross_imports(REPO) == []


def test_the_check_finds_the_task_envs() -> None:
    """The discovery sees every task env, so the check is not vacuous."""
    modules = _task_env_modules(REPO)

    assert len(modules) >= _MIN_TASK_ENV_MODULES
    assert "PyFlyt.gymnasium_envs.quadx_envs.quadx_waypoints_env" in modules
    assert "PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_hover_env" in modules
    assert "PyFlyt.gymnasium_envs.quadx_envs.quadx_waypoints_base_env" not in modules


def test_the_check_flags_a_task_env_that_imports_another() -> None:
    """The two former sites fail the check; an import of a `_base_env` passes."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        rocket = "PyFlyt/gymnasium_envs/rocket_envs"
        quadx = "PyFlyt/gymnasium_envs/quadx_envs"
        _write(root, f"{rocket}/rocket_base_env.py", "")
        _write(root, f"{rocket}/rocket_landing_env.py", "")
        # a task config on a task config
        _write(
            root,
            f"{rocket}/rocket_landing_wind_env.py",
            "from PyFlyt.gymnasium_envs.rocket_envs.rocket_landing_env import (\n"
            "    RocketLandingEnvConfig,\n)\n",
        )
        # a task base in a task env module, imported relatively
        _write(root, f"{quadx}/quadx_waypoints_env.py", "")
        _write(
            root,
            f"{quadx}/multirotor_waypoints_env.py",
            "from . import quadx_waypoints_env\n"
            "from .quadx_base_env import QuadXBaseEnv\n",
        )
        _write(root, f"{quadx}/quadx_base_env.py", "")

        assert _cross_imports(root) == [
            (
                "PyFlyt.gymnasium_envs.quadx_envs.multirotor_waypoints_env",
                "PyFlyt.gymnasium_envs.quadx_envs.quadx_waypoints_env",
            ),
            (
                "PyFlyt.gymnasium_envs.rocket_envs.rocket_landing_wind_env",
                "PyFlyt.gymnasium_envs.rocket_envs.rocket_landing_env",
            ),
        ]
