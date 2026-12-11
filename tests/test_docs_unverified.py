"""Tests for the unverified-environment check, `tools/docs_unverified_check.py`.

Covers:
    1. The repository passes the check: each listed environment has its page.
    2. The script reads the same tuples that PyFlyt exports.
    3. A listed id without a page fails; a page that names it and carries the
       directive directly below its title passes (Gymnasium and PettingZoo).
    4. A directive away from the title, a stale directive and a duplicate id fail;
       the id in backticks on another marked page does not count.
    5. The page template carries the directive directly below its title.
    6. The counts of the code equal the registry; a wrong count in the prose
       fails; a card footer that disagrees with its page fails.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "docs_unverified_check.py"
TEMPLATE = REPO / "docs_source" / "environments" / "_template.md"
FAKE_GYM = "PyFlyt/Fake-Task-v0"
FAKE_PZ = "ma_fake_task_v0"
MARK = "```{pyflyt-unverified}\n```\n"


def _check() -> ModuleType:
    """Loads the check script as a module.

    Returns:
        ModuleType: the loaded `docs_unverified_check` module.
    """
    spec = importlib.util.spec_from_file_location("docs_unverified_check", SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _page(title: str, body: str = "", marked: bool = True) -> str:
    """Builds the text of an environment page.

    Args:
        title (str): the title, without `# `.
        body (str): the text after the mark.
        marked (bool): whether the mark is directly below the title.

    Returns:
        str: the page.
    """
    mark = MARK if marked else ""
    return f"# {title}\n\n{mark}\nOne sentence.\n\n{body}"


def test_repository_passes() -> None:
    """Each listed environment of the repository has a marked page."""
    module = _check()
    assert module.main() == 0


def test_reads_the_exported_tuples() -> None:
    """The AST read of the two tuples equals the imported values."""
    from PyFlyt.gymnasium_envs import UNVERIFIED_ENV_IDS
    from PyFlyt.pettingzoo_envs import UNVERIFIED_ENVS

    module = _check()
    assert module.registered(module.GYM_INIT, module.GYM_NAME) == UNVERIFIED_ENV_IDS
    assert module.registered(module.PZ_INIT, module.PZ_NAME) == UNVERIFIED_ENVS


def test_listed_id_without_page_fails() -> None:
    """A fake id with no page gives one error that names the id."""
    module = _check()
    errors = module.check((FAKE_GYM,), {"a.md": _page("PyFlyt/Other-v0", marked=False)})
    assert len(errors) == 1
    assert FAKE_GYM in errors[0]


def test_listed_id_with_unmarked_page_fails() -> None:
    """A page that names the id but has no mark does not count."""
    module = _check()
    errors = module.check((FAKE_GYM,), {"a.md": _page(FAKE_GYM, marked=False)})
    assert len(errors) == 1
    assert FAKE_GYM in errors[0]


@pytest.mark.parametrize(
    ("env_id", "page"),
    [
        (FAKE_GYM, _page(FAKE_GYM)),
        (FAKE_PZ, _page("MAFakeTaskEnv", body=f"| PettingZoo name | `{FAKE_PZ}` |\n")),
    ],
    ids=["gymnasium-title", "pettingzoo-inline-code"],
)
def test_listed_id_with_marked_page_passes(env_id: str, page: str) -> None:
    """A marked page that names the id by its title or as inline code passes.

    Args:
        env_id (str): the fake id.
        page (str): the page text.
    """
    module = _check()
    assert module.check((env_id,), {"a.md": page}) == []


def test_mark_away_from_title_fails() -> None:
    """A mark after the first block below the title fails."""
    module = _check()
    page = f"# {FAKE_GYM}\n\nOne sentence.\n\n{MARK}"
    errors = module.check((FAKE_GYM,), {"a.md": page})
    assert any("directly below the title" in e for e in errors)
    assert any(e.startswith(FAKE_GYM) for e in errors)


def test_stale_mark_fails() -> None:
    """A marked page that names no listed id fails."""
    module = _check()
    errors = module.check((), {"a.md": _page(FAKE_GYM)})
    assert len(errors) == 1
    assert "names no id" in errors[0]


def test_duplicate_id_fails() -> None:
    """An id listed two times fails, even with its page."""
    module = _check()
    errors = module.check((FAKE_GYM, FAKE_GYM), {"a.md": _page(FAKE_GYM)})
    assert errors == [f"{FAKE_GYM}: listed more than one time"]


def test_template_is_marked_and_not_a_page() -> None:
    """The template has the mark below its title and is not read as a page."""
    module = _check()
    assert module.has_mark(TEMPLATE.read_text(encoding="utf-8"))
    assert not any(name.endswith("_template.md") for name in module.environment_pages())


def test_id_on_another_page_does_not_count() -> None:
    """A marked page that only mentions the id in backticks is not its page."""
    module = _check()
    page = _page("MAOtherEnv", body=f"See also `{FAKE_PZ}`.\n")
    errors = module.check((FAKE_PZ,), {"a.md": page})
    assert any(e.startswith(FAKE_PZ) for e in errors), errors


def test_code_counts_match_the_registry() -> None:
    """The AST read of the ids and the env classes equals the live registry."""
    import gymnasium
    import pettingzoo

    import PyFlyt.pettingzoo_envs as pz

    importlib.import_module("PyFlyt.gymnasium_envs")  # registers the ids
    module = _check()
    registry = {i for i in gymnasium.registry if i.startswith("PyFlyt/")}
    assert set(module.registered_gym_ids()) == registry
    classes = {
        name
        for name in pz.__all__
        if isinstance(getattr(pz, name), type)
        and issubclass(getattr(pz, name), pettingzoo.ParallelEnv)
    }
    assert set(module.exported_envs()) == classes


@pytest.mark.parametrize(
    ("text", "wrong"),
    [
        ("PyFlyt supplies 3 Gymnasium environments and 2 PettingZoo environments.", False),
        ("PyFlyt supplies 4 Gymnasium environments and 2 PettingZoo environments.", True),
        ("2 of them are unverified environments: 1 Gymnasium environments and 1 PettingZoo environments.", False),
        ("3 of them are unverified environments: 1 Gymnasium environments and 1 PettingZoo environments.", True),
        ("The unverified ones are 2 Gymnasium environments and 1 PettingZoo environments.", True),
    ],
    ids=["total", "wrong-total", "unverified", "wrong-unverified-total", "wrong-split"],
)  # fmt: skip
def test_counts_in_prose(text: str, wrong: bool) -> None:
    """A count of environments in the prose must equal the count of the code.

    Args:
        text (str): the prose.
        wrong (bool): whether the prose has a wrong count.
    """
    module = _check()
    counts = module.Counts(gym=3, pz=2, gym_unverified=1, pz_unverified=1)
    errors = module.count_errors({"a.md": text}, counts)
    assert bool(errors) == wrong, errors


def test_card_footer_agrees_with_page() -> None:
    """A card footer must agree with the mark of its page; each env has a card."""
    module = _check()
    pages = {
        "environments/a.md": _page(FAKE_GYM),
        "environments/b.md": _page("PyFlyt/Other-v0", marked=False),
    }
    card = ":::{{grid-item-card}} [{0}](environments/{1})\n:class-card: c\n{2}\nText.\n:::\n"
    good = card.format(FAKE_GYM, "a", ":footer: Unverified\n") + card.format(
        "PyFlyt/Other-v0", "b", ""
    )
    ids = (FAKE_GYM, "PyFlyt/Other-v0")
    assert module.card_errors(good, pages, ids, ()) == []
    bad = card.format(FAKE_GYM, "a", "") + card.format(
        "PyFlyt/Other-v0", "b", ":footer: Unverified\n"
    )
    errors = module.card_errors(bad, pages, (*ids, "PyFlyt/Missing-v0"), ())
    assert len(errors) == 3, errors
