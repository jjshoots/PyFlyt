"""Tests for the table structure check, `tools/docs_structure_check.py`.

Covers:
    1. A field table under a section heading that names its class passes; a
       page section whose heading is the class name also passes.
    2. A field table with no heading, under the heading of another class, or
       with a table or a heading between it and its heading fails.
    3. A field table in an autodoc entry passes when the signature names its
       class, and fails when it names another class.
    4. On a swept page, a table with nothing before it, two tables back to
       back, and a heading with nothing under it fail; on another page only
       the field table rule applies.
    5. The command line fails on a directory with no page and on a page with
       an error, and passes on a clean page.
    6. An environment page with its sections in the order of `ENV_SECTIONS`
       passes; a page with an unknown section, a missing section or another
       order fails.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "docs_structure_check.py"
# the site path of a page in a swept folder, and of a page outside them
SWEPT = "reference/page.html"
NOT_SWEPT = "page.html"


def _check() -> ModuleType:
    """Loads the check script as a module.

    Returns:
        ModuleType: the loaded `docs_structure_check` module.
    """
    spec = importlib.util.spec_from_file_location("docs_structure_check", SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table(name: str = "WindConfig") -> str:
    """The HTML of a field table, in its wrappers, as the directive writes it.

    Args:
        name (str): the class that the table describes.

    Returns:
        str: the HTML.
    """
    return (
        '<div class="pyflyt-table-wrap docutils container">'
        '<div class="pst-scrollable-table-container">'
        f'<table class="pyflyt-table pyflyt-config-table pyflyt-config-{name} table">'
        "<tr><td>speed</td></tr></table></div></div>"
    )


def _section(heading: str, body: str, classes: str = "pyflyt-config-section") -> str:
    """The HTML of a section.

    Args:
        heading (str): the text of the h3 heading.
        body (str): the HTML under the heading.
        classes (str): the classes of the section.

    Returns:
        str: the HTML.
    """
    return (
        f'<section class="{classes}" id="x"><h3><code>{heading}</code>'
        f'<a class="headerlink" href="#x">#</a></h3>{body}</section>'
    )


def _page(body: str) -> str:
    """The HTML of a page with one article.

    Args:
        body (str): the HTML of the article.

    Returns:
        str: the page.
    """
    return (
        '<html><body><article class="bd-article"><section><h1>Page</h1>'
        f"<p>Intro.</p>{body}</section></article></body></html>"
    )


def _autodoc(name: str, table_name: str = "") -> str:
    """The HTML of an autodoc entry of a class with a field table.

    Args:
        name (str): the class name in the signature.
        table_name (str): the class of the table, `name` if empty.

    Returns:
        str: the HTML.
    """
    return (
        '<dl class="py class"><dt class="sig sig-object py">'
        f'<span class="sig-name descname"><span class="pre">{name}</span></span></dt>'
        f"<dd><p>Bases: X</p><p>Summary.</p>{_table(table_name or name)}</dd></dl>"
    )


@pytest.mark.parametrize(
    "body",
    [
        _section("WindConfig", f"<p>A wind.</p><p>Variant: wind</p>{_table()}"),
        _section("WindConfig", f"<p>Page text.</p>{_table()}", classes=""),
        _autodoc("WindConfig"),
    ],
    ids=["directive-section", "page-section", "autodoc"],
)
def test_field_table_with_heading_passes(body: str) -> None:
    """A field table under a heading that names its class passes.

    Args:
        body (str): the HTML of the article.
    """
    assert _check().check_page(_page(body), SWEPT) == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (f"<p>Text.</p>{_table()}", "is 'Page', not the class name"),
        (_section("GustConfig", f"<p>A gust.</p>{_table()}"), "not the class name"),
        (
            _section("WindConfig", f"<p>A.</p>{_table('Other')}<p>B.</p>{_table()}"),
            "between the heading and the table",
        ),
        (_autodoc("GustConfig", "WindConfig"), "autodoc entry"),
    ],
    ids=["no-heading", "other-class", "table-between", "autodoc-other-class"],
)
def test_field_table_without_its_heading_fails(body: str, message: str) -> None:
    """A field table without a heading that names its class fails.

    Args:
        body (str): the HTML of the article.
        message (str): a part of the expected error.
    """
    errors = _check().check_page(_page(body), NOT_SWEPT)
    assert any("WindConfig" in e and message in e for e in errors), errors


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            '<section><h2>Spaces</h2><table class="table"><tr><td>a</td></tr>'
            "</table></section>",
            None,
        ),
        (
            '<section><h2>Spaces</h2><p>Caption.</p><table class="table"><tr>'
            '<td>a</td></tr></table><table class="table"><tr><td>b</td></tr>'
            "</table></section>",
            "directly after another table",
        ),
        (
            '<section><h2>Spaces</h2><div class="pst-scrollable-table-container">'
            '<table class="table"><tr><td>a</td></tr></table></div></section>',
            None,
        ),
        (
            "<section><h2>Config</h2><section><h3>Other</h3><p>Text.</p>"
            "</section></section>",
            "heading 'Config': nothing under it",
        ),
        ("<section><h2>Empty</h2></section>", "heading 'Empty': nothing under it"),
    ],
    ids=["first-in-section", "back-to-back", "wrapped", "heading-then-heading", "end"],
)
def test_swept_page_rules(body: str, message: None | str) -> None:
    """The table and heading rules of a page in `reference/` or `environments/`.

    Args:
        body (str): the HTML of the article.
        message (None | str): a part of the expected error, `None` if it passes.
    """
    module = _check()
    errors = module.check_page(_page(body), SWEPT)
    if message is None:
        assert errors == []
    else:
        assert any(message in e for e in errors), errors
        assert module.check_page(_page(body), NOT_SWEPT) == []


def test_table_with_nothing_before_it_fails() -> None:
    """A table that is the first thing of an article fails on a swept page."""
    page = (
        '<html><body><article class="bd-article"><table class="table"><tr>'
        "<td>a</td></tr></table></article></body></html>"
    )
    errors = _check().check_page(page, SWEPT)
    assert any("nothing before it" in e for e in errors), errors


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The exit code is 1 with no page or with an error, and 0 on a clean site.

    Args:
        tmp_path (Path): a temporary directory.
        capsys (pytest.CaptureFixture[str]): the captured output.
    """
    module = _check()
    assert module.main([str(tmp_path)]) == 1

    (tmp_path / "reference").mkdir()
    page = tmp_path / "reference" / "wind.html"
    page.write_text(_page(_section("WindConfig", f"<p>A wind.</p>{_table()}")))
    assert module.main([str(tmp_path)]) == 0
    assert "0 errors" in capsys.readouterr().out

    page.write_text(_page(f"<p>Text.</p>{_table()}"))
    assert module.main([str(tmp_path)]) == 1
    assert "reference/wind.html: WindConfig" in capsys.readouterr().out


def _env_page(titles: list[str]) -> str:
    """The HTML of an environment page with one h2 section for each title.

    Args:
        titles (list[str]): the section titles, in page order.

    Returns:
        str: the page.
    """
    return _page(
        "".join(f"<section><h2>{t}</h2><p>Text.</p></section>" for t in titles)
    )


@pytest.mark.parametrize(
    ("titles", "message"),
    [
        (["Quick start", "Observation space", "Action space", "Reward",
          "Termination and truncation", "Info keys", "Config"], None),
        (["Quick start", "Observation space", "Action space", "Reward",
          "Termination and truncation", "Info keys", "Config", "Notes",
          "Verification"], None),
        (["Quick start", "Config", "Observation space", "Action space", "Reward",
          "Termination and truncation", "Info keys"], "in the order"),
        (["Quick start", "Observation space", "Action space", "Reward", "Wind",
          "Termination and truncation", "Info keys", "Config"], "'Wind' is not"),
        (["Quick start", "Observation space", "Action space", "Reward",
          "Info keys", "Config"], "no section 'Termination and truncation'"),
    ],
    ids=["required", "all", "config-first", "unknown", "missing"],
)  # fmt: skip
def test_environment_section_order(titles: list[str], message: None | str) -> None:
    """The sections of an environment page follow `ENV_SECTIONS`.

    Args:
        titles (list[str]): the section titles of the page.
        message (None | str): a part of the expected error, `None` if it passes.
    """
    module = _check()
    errors = module.check_page(_env_page(titles), "environments/task.html")
    if message is None:
        assert errors == []
    else:
        assert any(message in e for e in errors), errors
        assert module.check_page(_env_page(titles), SWEPT) == []
