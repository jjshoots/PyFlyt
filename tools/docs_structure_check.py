"""Checks that each table of the built docs says what it describes.

The check reads the built HTML pages and fails when:

- a field table (the output of the ``pyflyt-config`` directive) has no heading
  that names its class directly above it. The heading is the title of the
  section that the directive makes, or, on an API reference page, the
  signature line of the autodoc entry of the class. Between the heading and
  the table there is no other heading and no other table. A page section
  whose heading already is the class name (``## `AviaryConfig```) also counts;
- a table has nothing before it in its section: no heading, no caption and
  no text;
- two tables follow each other with nothing between them;
- a heading has nothing under it: the next heading, or the end of the page,
  follows it directly;
- an environment page has a section that is not in ``ENV_SECTIONS``, lacks
  a required one, or has its sections in another order.

The first rule applies to each page. The table and heading rules apply to the
pages in ``reference/`` and ``environments/``, the pages that the generators
fill with tables. The section rule applies to the pages in ``environments/``.
A field table carries the class ``pyflyt-config-<ClassName>``, so the check
knows which class it describes.

The script uses only the standard library.

Usage::

    python3 tools/docs_structure_check.py BUILD_DIR
"""

from __future__ import annotations

import argparse
import sys
from html.parser import HTMLParser
from pathlib import Path

SWEPT_DIRS = ("reference", "environments")
ENV_DIR = "environments"
# the sections of an environment page, in this order; each page has the
# required ones, and the others only if it needs them
ENV_SECTIONS = (
    "Quick start",
    "Observation space",
    "Action space",
    "Reward",
    "Termination and truncation",
    "Info keys",
    "Config",
    "Notes",
    "Verification",
)
OPTIONAL_ENV_SECTIONS = {"Notes", "Verification"}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
VOID = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "source", "track", "wbr",
}  # fmt: skip
CONFIG_PREFIX = "pyflyt-config-"
CONFIG_TABLE = "pyflyt-config-table"


class Element:
    """One element of a parsed page.

    Attributes:
        tag (str): the tag name.
        attrs (dict[str, str]): the attributes.
        parent (None | Element): the parent element.
        children (list[Element | str]): the child elements and text.
    """

    def __init__(
        self, tag: str, attrs: dict[str, str], parent: None | Element = None
    ) -> None:
        """Makes an element with no children.

        Args:
            tag (str): the tag name.
            attrs (dict[str, str]): the attributes.
            parent (None | Element): the parent element.
        """
        self.tag = tag
        self.attrs = attrs
        self.parent = parent
        self.children: list[Element | str] = []

    @property
    def classes(self) -> list[str]:
        """The classes of the element."""
        return self.attrs.get("class", "").split()

    def text(self) -> str:
        """The text of the element and its descendants, spaces collapsed."""
        parts: list[str] = []
        for child in self.children:
            parts.append(child if isinstance(child, str) else child.text())
        return " ".join("".join(parts).split())

    def elements(self) -> list[Element]:
        """The child elements, without the text."""
        return [child for child in self.children if isinstance(child, Element)]

    def iter(self) -> list[Element]:
        """The element and each descendant element, in document order."""
        out = [self]
        for child in self.elements():
            out += child.iter()
        return out


class TreeBuilder(HTMLParser):
    """Builds a tree of `Element` from HTML."""

    def __init__(self) -> None:
        """Starts with an empty root."""
        super().__init__(convert_charrefs=True)
        self.root = Element("root", {})
        self.current = self.root

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Opens an element."""
        element = Element(tag, {k: v or "" for k, v in attrs}, self.current)
        self.current.children.append(element)
        if tag not in VOID:
            self.current = element

    def handle_endtag(self, tag: str) -> None:
        """Closes the nearest open element with this tag."""
        node: None | Element = self.current
        while node is not None and node.tag != tag:
            node = node.parent
        if node is not None and node.parent is not None:
            self.current = node.parent

    def handle_data(self, data: str) -> None:
        """Adds text."""
        self.current.children.append(data)


def parse(text: str) -> Element:
    """Parses one page and returns its article, or the whole page."""
    builder = TreeBuilder()
    builder.feed(text)
    for element in builder.root.iter():
        if element.tag == "article" and "bd-article" in element.classes:
            return element
    return builder.root


def heading_text(element: Element) -> str:
    """The text of a heading or a signature, without the ``#`` link."""
    return element.text().removesuffix("#").strip()


def block_of(table: Element) -> Element:
    """The outermost wrapper of a table that holds nothing else."""
    block = table
    while block.parent is not None and len(block.parent.elements()) == 1:
        if block.parent.tag in {"section", "dd", "article", "root"}:
            break
        block = block.parent
    return block


def has_text(element: Element) -> bool:
    """Whether a sibling has content that a reader sees."""
    return element.tag not in {"span", "a"} or bool(element.text())


def siblings_before(block: Element) -> list[Element]:
    """The visible sibling elements before a block, nearest first."""
    if block.parent is None:
        return []
    elements = [e for e in block.parent.elements() if has_text(e)]
    return list(reversed(elements[: elements.index(block)]))


def is_table_block(element: Element) -> bool:
    """Whether an element is a table or a wrapper of one table."""
    return element.tag == "table" or (
        element.tag == "div"
        and any(e.tag == "table" for e in element.iter())
        and not any(e.tag in HEADINGS | {"p"} for e in element.iter())
    )


def config_name(table: Element) -> None | str:
    """The class that a field table describes, from its CSS class."""
    for name in table.classes:
        if name.startswith(CONFIG_PREFIX) and name != CONFIG_TABLE:
            return name.removeprefix(CONFIG_PREFIX)
    return None


def check_field_table(table: Element) -> None | str:
    """The error of a field table without a heading that names its class."""
    name = config_name(table)
    if name is None:
        return "a field table that names no class"
    node = table.parent
    while node is not None:
        if node.tag == "section":
            heading = next((e for e in node.elements() if e.tag in HEADINGS), None)
            text = heading_text(heading) if heading is not None else ""
            if text != name:
                return f"{name}: the heading above the table is '{text}', not the class name"
            return between_heading_and_table(node, heading, table, name)
        if node.tag == "dl" and "py" in node.classes:
            dt = next((e for e in node.elements() if e.tag == "dt"), None)
            names = [
                e.text() for e in (dt.iter() if dt else []) if "sig-name" in e.classes
            ]
            if name not in names:
                return f"{name}: the autodoc entry above the table is {names}"
            dd = next(e for e in node.elements() if e.tag == "dd")
            return between_heading_and_table(dd, None, table, name)
        node = node.parent
    return f"{name}: a field table with no heading that names its class"


def between_heading_and_table(
    container: Element, heading: None | Element, table: Element, name: str
) -> None | str:
    """The error if a heading or a table is between a heading and its table."""
    started = heading is None
    block = block_of(table)
    for element in container.elements():
        if element is heading:
            started = True
            continue
        if element is block or table in element.iter():
            return None
        if started and (element.tag in HEADINGS or is_table_block(element)):
            return f"{name}: a heading or a table is between the heading and the table"
    return f"{name}: the table is not under its heading"


def check_tables(article: Element) -> list[str]:
    """The errors of tables without a label, and of tables back to back."""
    errors: list[str] = []
    for table in article.iter():
        if table.tag != "table" or "indextable" in table.classes:
            continue
        block = block_of(table)
        before = siblings_before(block)
        label = " ".join(table.text().split()[:4])
        if not before:
            errors.append(f"table '{label}': nothing before it in its section")
        elif is_table_block(before[0]):
            errors.append(f"table '{label}': directly after another table")
    return errors


def check_headings(article: Element) -> list[str]:
    """The errors of headings with nothing under them."""
    errors: list[str] = []
    for element in article.iter():
        if element.tag not in HEADINGS or element.parent is None:
            continue
        siblings = [e for e in element.parent.elements() if has_text(e)]
        after = siblings[siblings.index(element) + 1 :]
        # the first thing under a heading is content, not the next heading
        if not after or after[0].tag == "section":
            errors.append(f"heading '{heading_text(element)}': nothing under it")
    return errors


def check_sections(article: Element) -> list[str]:
    """The errors of the sections of an environment page against ``ENV_SECTIONS``."""
    titles = [
        heading_text(element) for element in article.iter() if element.tag == "h2"
    ]
    errors = [
        f"section '{title}' is not a section of an environment page"
        for title in titles
        if title not in ENV_SECTIONS
    ]
    errors += [
        f"no section '{title}'"
        for title in ENV_SECTIONS
        if title not in OPTIONAL_ENV_SECTIONS and title not in titles
    ]
    known = [title for title in titles if title in ENV_SECTIONS]
    if known != sorted(known, key=ENV_SECTIONS.index):
        errors.append(
            f"the sections are in the order {known}; write them in the order "
            f"{[title for title in ENV_SECTIONS if title in known]}"
        )
    return errors


def check_page(text: str, relative: str) -> list[str]:
    """The errors of one page.

    Args:
        text (str): the HTML of the page.
        relative (str): the path of the page in the site, which selects the
            rules: each page, ``SWEPT_DIRS``, ``ENV_DIR``.
    """
    article = parse(text)
    errors: list[str] = []
    for table in article.iter():
        if table.tag == "table" and CONFIG_TABLE in table.classes:
            error = check_field_table(table)
            if error is not None:
                errors.append(error)
    folder = relative.split("/")[0] if "/" in relative else ""
    if folder in SWEPT_DIRS:
        errors += check_tables(article) + check_headings(article)
    if folder == ENV_DIR:
        errors += check_sections(article)
    return errors


def main(argv: None | list[str] = None) -> int:
    """Checks each page of a built site and prints the errors."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("site", type=Path, help="the built HTML directory")
    args = parser.parse_args(argv)
    pages = sorted(
        path
        for path in args.site.rglob("*.html")
        if not any(p.startswith("_") for p in path.relative_to(args.site).parts)
    )
    if not pages:
        print(f"no HTML pages in {args.site}")
        return 1
    failures = 0
    tables = 0
    for path in pages:
        relative = path.relative_to(args.site).as_posix()
        text = path.read_text(encoding="utf-8")
        tables += text.count(CONFIG_TABLE)
        for error in check_page(text, relative):
            print(f"{relative}: {error}")
            failures += 1
    print(f"{len(pages)} pages, {tables} field tables, {failures} errors")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
