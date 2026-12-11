"""Checks that each unverified environment has a docs page with the mark.

An environment is unverified when no trained policy confirms that an agent can
learn its task. ``PyFlyt.gymnasium_envs.UNVERIFIED_ENV_IDS`` lists the Gymnasium ids
and ``PyFlyt.pettingzoo_envs.UNVERIFIED_ENVS`` lists the PettingZoo names
(``metadata["name"]``). The check fails when:

- a listed id or name has no page in ``docs_source/environments/`` that names
  it and carries the ``pyflyt-unverified`` directive;
- a page uses the directive anywhere but directly below its title;
- a page carries the directive but names no listed id or name (a stale mark);
- a tuple lists the same id twice;
- a card of ``docs_source/environments.md`` has the footer ``Unverified`` and
  its page has no mark, or the other way round; a registered Gymnasium id or
  a PettingZoo env class has no card;
- a page states a count of environments (``16 Gymnasium environments and 6
  PettingZoo environments``, ``12 of them are unverified``) that is not the
  count of the code.

A page names an id when its title is the id (``# PyFlyt/X-v0``) or when its
fact table has the row ``| PettingZoo name | `ma_x_v0` |``. The mark is
directly below the title when the first line after the title that is not
blank and not a MyST comment (``%``) opens the ``{pyflyt-unverified}`` fence.
Files whose name starts with ``_`` (the page template) are not environment
pages.

The Gymnasium ids are the ``register(id=...)`` calls of
``PyFlyt/gymnasium_envs/__init__.py``; the PettingZoo envs are the names in
``__all__`` of ``PyFlyt/pettingzoo_envs/__init__.py`` that end in ``Env``.
The tuples, the calls and ``__all__`` are read from the source with ``ast``,
so the script uses only the standard library and does not import PyFlyt.

Usage::

    python3 tools/docs_unverified_check.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs_source"
PAGES = DOCS / "environments"
CATALOGUE = DOCS / "environments.md"
GYM_INIT = ROOT / "PyFlyt" / "gymnasium_envs" / "__init__.py"
PZ_INIT = ROOT / "PyFlyt" / "pettingzoo_envs" / "__init__.py"
GYM_NAME = "UNVERIFIED_ENV_IDS"
PZ_NAME = "UNVERIFIED_ENVS"

DIRECTIVE = "pyflyt-unverified"
OPENING = f"```{{{DIRECTIVE}}}"

# a card of the environment catalogue: its link text, its page, its footer
CARD_RE = re.compile(
    r"^:::\{grid-item-card\} \[([^\]]+)\]\(environments/([\w-]+)\)\n((?::[\w-]+:.*\n)*)",
    re.MULTILINE,
)
UNVERIFIED_FOOTER = ":footer: Unverified"
# a count of environments in the prose of a page
PAIR_RE = re.compile(r"(\d+) Gymnasium environments and (\d+) PettingZoo environments")
UNVERIFIED_TOTAL_RE = re.compile(r"(\d+) of them are unverified")


class Counts(NamedTuple):
    """The counts of environments in the code.

    Attributes:
        gym (int): the registered Gymnasium ids.
        pz (int): the PettingZoo env classes.
        gym_unverified (int): the unverified Gymnasium ids.
        pz_unverified (int): the unverified PettingZoo names.
    """

    gym: int
    pz: int
    gym_unverified: int
    pz_unverified: int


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


def registered_gym_ids(init_path: Path = GYM_INIT) -> tuple[str, ...]:
    """Reads the id of each ``register(id=...)`` call of a Python file.

    Args:
        init_path (Path): the Python file.

    Returns:
        tuple[str, ...]: the ids, in the order of the calls.
    """
    ids: list[str] = []
    for node in ast.walk(ast.parse(init_path.read_text(encoding="utf-8"))):
        if not (
            isinstance(node, ast.Call) and getattr(node.func, "id", "") == "register"
        ):
            continue
        for keyword in node.keywords:
            if keyword.arg == "id" and isinstance(keyword.value, ast.Constant):
                ids.append(str(keyword.value.value))
    return tuple(ids)


def exported_envs(init_path: Path = PZ_INIT) -> tuple[str, ...]:
    """Reads the names in ``__all__`` of a Python file that end in ``Env``.

    Args:
        init_path (Path): the Python file.

    Returns:
        tuple[str, ...]: the env class names.
    """
    for node in ast.parse(init_path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        ):
            names = ast.literal_eval(node.value)
            return tuple(name for name in names if name.endswith("Env"))
    raise ValueError(f"{init_path}: no module-level assignment of __all__")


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
    """Decides whether a page is the page of an environment id.

    The id in backticks elsewhere on the page, for example in a link to
    another environment, does not count.

    Args:
        text (str): the content of the page.
        env_id (str): a Gymnasium id or a PettingZoo name.

    Returns:
        bool: ``True`` if the title is the id, or if the fact table of the
            page has the row ``| PettingZoo name | `<id>` |``.
    """
    row = rf"^\|\s*PettingZoo name\s*\|\s*`{re.escape(env_id)}`\s*\|"
    return title_of(text)[1] == env_id or re.search(row, text, re.MULTILINE) is not None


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


def card_errors(
    catalogue: str,
    pages: dict[str, str],
    gym_ids: tuple[str, ...],
    pz_envs: tuple[str, ...],
) -> list[str]:
    """Checks the cards of the environment catalogue against the pages.

    Args:
        catalogue (str): the content of ``environments.md``.
        pages (dict[str, str]): the content of each environment page, by its
            path; a path ends in ``<page>.md``.
        gym_ids (tuple[str, ...]): each registered Gymnasium id.
        pz_envs (tuple[str, ...]): each PettingZoo env class name.

    Returns:
        list[str]: one message for each failure.
    """
    by_stem = {Path(path).stem: text for path, text in pages.items()}
    errors: list[str] = []
    cards = CARD_RE.findall(catalogue)
    for label, stem, options in cards:
        text = by_stem.get(stem)
        if text is None:
            errors.append(f"card {label}: no page environments/{stem}.md")
            continue
        footer = UNVERIFIED_FOOTER in options
        if footer and not has_mark(text):
            errors.append(
                f"card {label}: the footer Unverified, but the page has no mark"
            )
        if has_mark(text) and not footer:
            errors.append(
                f"card {label}: the page has the mark, but the card has no footer Unverified"
            )
    labels = {label for label, _, _ in cards}
    for name in (*gym_ids, *pz_envs):
        if name not in labels:
            errors.append(f"{name}: no card in docs_source/environments.md")
    return errors


def count_errors(texts: dict[str, str], counts: Counts) -> list[str]:
    """Checks each count of environments that a page states in its prose.

    In a sentence with the word "unverified", ``N Gymnasium environments and
    M PettingZoo environments`` are the unverified counts; in another sentence
    they are the counts of all environments.

    Args:
        texts (dict[str, str]): the content of each page, by its path.
        counts (Counts): the counts of the code.

    Returns:
        list[str]: one message for each wrong count.
    """
    unverified = counts.gym_unverified + counts.pz_unverified
    errors: list[str] = []
    for page, text in sorted(texts.items()):
        for sentence in re.split(r"(?<=\.)\s+", text):
            expected = (
                (counts.gym_unverified, counts.pz_unverified)
                if "unverified" in sentence
                else (counts.gym, counts.pz)
            )
            for match in PAIR_RE.finditer(sentence):
                found = (int(match[1]), int(match[2]))
                if found != expected:
                    errors.append(
                        f"{page}: '{match[0]}', the code has {expected[0]} and "
                        f"{expected[1]}"
                    )
            for match in UNVERIFIED_TOTAL_RE.finditer(sentence):
                if int(match[1]) != unverified:
                    errors.append(f"{page}: '{match[0]}', the code has {unverified}")
    return errors


def docs_pages() -> dict[str, str]:
    """Reads each markdown page of ``docs_source``, by its path from the root.

    Returns:
        dict[str, str]: the content of each page.
    """
    return {
        str(path.relative_to(ROOT)): path.read_text(encoding="utf-8")
        for path in sorted(DOCS.rglob("*.md"))
        if "build" not in path.relative_to(DOCS).parts
    }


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
    gym_unverified = registered(GYM_INIT, GYM_NAME)
    pz_unverified = registered(PZ_INIT, PZ_NAME)
    ids = gym_unverified + pz_unverified
    gym_ids = registered_gym_ids()
    pz_envs = exported_envs()
    counts = Counts(len(gym_ids), len(pz_envs), len(gym_unverified), len(pz_unverified))
    pages = environment_pages()
    errors = check(ids, pages)
    errors += card_errors(
        CATALOGUE.read_text(encoding="utf-8"), pages, gym_ids, pz_envs
    )
    errors += count_errors(docs_pages(), counts)
    for error in errors:
        print(f"error: {error}")
    print(
        f"{counts.gym} Gymnasium and {counts.pz} PettingZoo environments, "
        f"{len(ids)} unverified, {len(pages)} environment pages: {len(errors)} errors."
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
