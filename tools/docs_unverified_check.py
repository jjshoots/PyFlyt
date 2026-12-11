"""Checks that each unverified environment has a docs page with the mark.

An environment is unverified when no trained policy confirms that an agent can
learn its task. ``PyFlyt.gymnasium_envs.UNVERIFIED_ENV_IDS`` lists the Gymnasium ids
and ``PyFlyt.pettingzoo_envs.UNVERIFIED_ENVS`` lists the PettingZoo names
(``metadata["name"]``). The check fails when:

- a listed id or name has no page in ``docs_source/environments/`` that names
  it and carries the ``pyflyt-unverified`` directive;
- a page uses the directive anywhere but directly below its title;
- a page carries the directive but names no listed id or name (a stale mark);
- a tuple lists the same id twice.

A page names an id when its title is the id (``# PyFlyt/X-v0``) or when the
page has the id as inline code (`` `ma_x_v0` ``). The mark is directly below
the title when the first line after the title that is not blank and not a
MyST comment (``%``) opens the ``{pyflyt-unverified}`` fence. Files whose name
starts with ``_`` (the page template) are not environment pages.

The tuples are read from the source with ``ast``, so the script uses only the
standard library and does not import PyFlyt.

Usage::

    python3 tools/docs_unverified_check.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = ROOT / "docs_source" / "environments"
GYM_INIT = ROOT / "PyFlyt" / "gymnasium_envs" / "__init__.py"
PZ_INIT = ROOT / "PyFlyt" / "pettingzoo_envs" / "__init__.py"
GYM_NAME = "UNVERIFIED_ENV_IDS"
PZ_NAME = "UNVERIFIED_ENVS"

DIRECTIVE = "pyflyt-unverified"
OPENING = f"```{{{DIRECTIVE}}}"


def registered(init_path: Path, name: str) -> tuple[str, ...]:
    """Reads a module-level tuple of strings from a Python file.

    Args:
        init_path (Path): the Python file.
        name (str): the name of the tuple.

    Returns:
        tuple[str, ...]: the value of the tuple.

    Raises:
        ValueError: if the file has no such assignment, or its value is not a
            literal tuple of strings.
    """
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, source = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, source = node.targets, node.value
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == name for t in targets):
            continue
        value = ast.literal_eval(source)
        if not (isinstance(value, tuple) and all(isinstance(v, str) for v in value)):
            raise ValueError(f"{init_path}: {name} must be a literal tuple of str")
        return value
    raise ValueError(f"{init_path}: no module-level assignment of {name}")


def title_of(text: str) -> tuple[int, str]:
    """Finds the title of a markdown page.

    Args:
        text (str): the content of the page.

    Returns:
        tuple[int, str]: the 0-based line index of the first ``# `` heading
            and its text, or ``(-1, "")`` if the page has no title.
    """
    for index, line in enumerate(text.splitlines()):
        if line.startswith("# "):
            return index, line[2:].strip()
    return -1, ""


def has_mark(text: str) -> bool:
    """Decides whether the directive is directly below the title of a page.

    Args:
        text (str): the content of the page.

    Returns:
        bool: ``True`` if the first line after the title that is not blank
            and not a comment opens a ``pyflyt-unverified`` fence.
    """
    index, _ = title_of(text)
    if index < 0:
        return False
    for line in text.splitlines()[index + 1 :]:
        # a MyST comment line does not render, so it does not count
        if line.strip() and not line.startswith("%"):
            return line.strip() == OPENING
    return False


def names(text: str, env_id: str) -> bool:
    """Decides whether a page names an environment id.

    Args:
        text (str): the content of the page.
        env_id (str): a Gymnasium id or a PettingZoo name.

    Returns:
        bool: ``True`` if the title is the id or the page has it as inline code.
    """
    return title_of(text)[1] == env_id or f"`{env_id}`" in text


def check(ids: tuple[str, ...], pages: dict[str, str]) -> list[str]:
    """Checks the unverified ids against the environment pages.

    Args:
        ids (tuple[str, ...]): each Gymnasium id and PettingZoo name that is
            listed as unverified.
        pages (dict[str, str]): the content of each environment page, by name.

    Returns:
        list[str]: one message for each failure; empty if the check passes.
    """
    errors: list[str] = []
    for env_id in sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"{env_id}: listed more than one time")
    for env_id in dict.fromkeys(ids):
        if not any(has_mark(text) and names(text, env_id) for text in pages.values()):
            errors.append(
                f"{env_id}: no page in docs_source/environments/ names it and "
                f"carries the {DIRECTIVE} directive directly below its title"
            )
    for page, text in sorted(pages.items()):
        if f"{{{DIRECTIVE}}}" not in text:
            continue
        if not has_mark(text):
            errors.append(
                f"{page}: the {DIRECTIVE} directive must be the first block "
                f"directly below the title"
            )
        if not any(names(text, env_id) for env_id in ids):
            errors.append(
                f"{page}: carries the {DIRECTIVE} directive, but names no id of "
                f"{GYM_NAME} or {PZ_NAME}; list the id or remove the directive"
            )
    return errors


def environment_pages(directory: Path = PAGES) -> dict[str, str]:
    """Reads each environment page; a file whose name starts with ``_`` is not one.

    Args:
        directory (Path): the directory of the environment pages.

    Returns:
        dict[str, str]: the content of each page, by its path from the root.
    """
    out: dict[str, str] = {}
    for path in sorted(directory.glob("*.md")):
        if path.name.startswith("_"):
            continue
        try:
            name = str(path.relative_to(ROOT))
        except ValueError:
            name = str(path)
        out[name] = path.read_text(encoding="utf-8")
    return out


def main() -> int:
    """Runs the check on the repository.

    Returns:
        int: 0 if the check passes, else 1.
    """
    ids = registered(GYM_INIT, GYM_NAME) + registered(PZ_INIT, PZ_NAME)
    pages = environment_pages()
    errors = check(ids, pages)
    for error in errors:
        print(f"error: {error}")
    print(
        f"{len(ids)} unverified environments, {len(pages)} environment pages: "
        f"{len(errors)} errors."
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
