"""Checks the prose of the documentation against ``docs_source/STYLE.md``.

The documentation is written in Simplified Technical English (ASD-STE100 style).
This script enforces the parts of the style that a program can decide:

- sentence length: 20 words for an instruction, 25 words for a description;
- the controlled vocabulary: the unapproved words in the tables of
  ``STYLE.md`` (the tables are parsed, they are the single source);
- contractions.

It warns, without failing, on a likely passive voice. Code blocks, inline code,
link targets, directive option lines and the bodies of non-prose directives
are not prose and are skipped. The text of an ``:alt:`` or ``:img-alt:`` option
is prose: a screen reader reads it. An inline code span counts as one word.

Usage::

    python tools/docs_style_check.py            # docs_source, readme.md, MIGRATION.md
    python tools/docs_style_check.py FILE ...   # only these files
    python tools/docs_style_check.py --quiet    # no passive-voice warnings

The script uses only the standard library.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs_source"
STYLE = DOCS / "STYLE.md"

PROCEDURAL_LIMIT = 20
DESCRIPTIVE_LIMIT = 25

# files that are not checked: the style guide itself quotes unapproved words
SKIPPED_FILES = {"STYLE.md"}

# directives whose body is not prose
NON_PROSE_DIRECTIVES = {
    "toctree",
    "eval-rst",
    "raw",
    "code",
    "code-block",
    "literalinclude",
    "include",
    "math",
    "figure",
    "image",
    "pyflyt-config",
    "pyflyt-space",
    "pyflyt-info",
    "pyflyt-flight-modes",
    "pyflyt-glossary",
}
# directive options whose text a reader sees: an image description
PROSE_OPTIONS = ("alt", "img-alt")

# a sentence that starts with one of these words is an instruction
IMPERATIVE_STARTS = {
    "add", "build", "call", "change", "check", "choose", "close", "copy", "create",
    "define", "delete", "derive", "do", "download", "examine", "give", "import",
    "install", "instantiate", "keep", "leave", "load", "make", "move", "open",
    "pass", "put", "read", "register", "remove", "replace", "reset", "run", "save",
    "see", "select", "set", "start", "step", "stop", "subclass", "use", "wrap",
    "write",
}  # fmt: skip

CONTRACTION_RE = re.compile(
    r"\b\w+n't\b|\b\w+'(?:re|ll|ve|d)\b|\b(?:it|that|there|here|what|let)'s\b",
    re.IGNORECASE,
)
PASSIVE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been)\s+(?:not\s+|then\s+|also\s+|always\s+|never\s+)?"
    r"(\w+ed|built|done|given|held|kept|made|read|run|sent|set|shown|taken|written)\b",
    re.IGNORECASE,
)
# adjectives that end in -ed and are not a passive voice
NOT_PASSIVE = {
    "required", "allowed", "seeded", "fixed", "based", "needed", "frozen",
    "installed", "armed", "disarmed", "bounded", "unseeded", "limited",
    "related", "nested", "closed", "supposed", "typed", "shared", "unverified",
    "red", "speed",
    "need", "feed", "indeed", "embed", "exceed", "proceed", "succeed",
}  # fmt: skip


@dataclass
class Vocabulary:
    """The controlled vocabulary of ``STYLE.md``.

    Attributes:
        approved (list[str]): the approved terms, longest first.
        unapproved (list[tuple[re.Pattern[str], str, str]]): for each
            unapproved word: its pattern, the word, and the approved term.
    """

    approved: list[str] = field(default_factory=list)
    unapproved: list[tuple[re.Pattern[str], str, str]] = field(default_factory=list)


def style_table(style_path: Path, header: str) -> list[list[str]]:
    """Reads the rows of each table of the style guide whose header starts so.

    This is the one reader of the tables of ``STYLE.md``: the style check
    reads the vocabulary from it, and the glossary directive of the docs
    build (``docs_source/_ext/pyflyt_docs.py``) reads the meanings.

    Args:
        style_path (Path): the path of ``STYLE.md``.
        header (str): the start of the header line, for example
            ``"| Approved term"``.

    Returns:
        list[list[str]]: the cells of each body row, stripped.
    """
    rows: list[list[str]] = []
    in_table = False
    for line in style_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(header):
            in_table = True
            continue
        if not line.startswith("|"):
            in_table = False
            continue
        if not in_table:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] and not set(cells[0]) <= set("-: "):
            rows.append(cells)
    return rows


def load_vocabulary(style_path: Path) -> Vocabulary:
    """Parses each vocabulary table of the style guide.

    A vocabulary table is a markdown table whose first header starts with
    ``Approved``. Column 1 is the approved term and the last column is a
    comma-separated list of unapproved words. A word in double quotes matches
    exactly as written. Other words match in any case, with a plural ``s``.

    Args:
        style_path (Path): the path of ``STYLE.md``.

    Returns:
        Vocabulary: the approved terms and the patterns of the unapproved words.
    """
    vocabulary = Vocabulary()
    for cells in style_table(style_path, "| Approved"):
        term = cells[0].strip("`")
        vocabulary.approved.append(term)
        for word in cells[-1].split(","):
            word = word.strip()
            if not word or word == "-":
                continue
            if word.startswith('"') and word.endswith('"'):
                pattern = re.compile(rf"(?<![\w-]){re.escape(word[1:-1])}(?![\w-])")
                word = word[1:-1]
            else:
                pattern = re.compile(
                    rf"(?<![\w-]){re.escape(word)}(?:e?s)?(?![\w-])", re.IGNORECASE
                )
            vocabulary.unapproved.append((pattern, word, term))
    vocabulary.approved.sort(key=len, reverse=True)
    return vocabulary


@dataclass
class Block:
    """One piece of prose with the line it starts on.

    Attributes:
        line (int): the 1-based line number of the first line.
        text (str): the prose, with markup still in place.
        step (bool): whether the prose is an item of a numbered list.
        heading (bool): whether the prose is a heading.
    """

    line: int
    text: str
    step: bool = False
    heading: bool = False


# the one word that replaces an inline code span, a URL or a dotted path
CODE = "XCODEX"

FENCE_RE = re.compile(r"^\s*(`{3,}|:{3,})\s*(\{[\w-]+\}|[\w-]+)?")


def prose_blocks(text: str) -> list[Block]:
    """Splits a MyST markdown file into its blocks of prose.

    Args:
        text (str): the content of the file.

    Returns:
        list[Block]: paragraphs, list items, table cells and headings.
    """
    blocks: list[Block] = []
    paragraph: list[str] = []
    start = 0
    step = False
    # the stack of open fences: (marker, whether the body is prose)
    fences: list[tuple[str, bool]] = []
    in_front_matter = False
    in_html = False

    def flush() -> None:
        nonlocal paragraph, step
        if paragraph:
            blocks.append(Block(start, " ".join(paragraph), step=step))
        paragraph = []
        step = False

    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        if number == 1 and line == "---":
            in_front_matter = True
            continue
        if in_front_matter:
            in_front_matter = line != "---"
            continue
        fence = FENCE_RE.match(line)
        if fence:
            flush()
            marker, name = fence.group(1), fence.group(2)
            if fences and line.strip() == fences[-1][0]:
                fences.pop()
            elif fences and not fences[-1][1]:
                pass  # a fence line inside a code block is code
            elif name is None and fences and marker[0] == fences[-1][0][0]:
                pass
            else:
                is_directive = bool(name and name.startswith("{"))
                directive = name.strip("{}") if is_directive and name else ""
                is_prose = is_directive and directive not in NON_PROSE_DIRECTIVES
                if marker[0] == ":" and not is_directive:
                    is_prose = True
                fences.append((marker, is_prose))
            continue
        if fences and not fences[-1][1]:
            continue
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        # directive option lines, html, comments, link definitions; the text of
        # an image description option is prose
        option = re.match(r"^:([\w-]+):\s*(.*)$", stripped)
        if option and option.group(1) in PROSE_OPTIONS and option.group(2):
            flush()
            blocks.append(Block(number, option.group(2)))
            continue
        if option or stripped.startswith(("<!--", "%")):
            flush()
            continue
        if stripped.startswith("<") and not stripped.startswith("<http"):
            in_html = not re.search(r"</\w+>\s*$|/>\s*$", stripped)
            flush()
            continue
        if in_html:
            in_html = not re.search(r"</\w+>\s*$|/>\s*$", stripped)
            continue
        if stripped.startswith("#"):
            flush()
            blocks.append(Block(number, stripped.lstrip("# "), heading=True))
            continue
        if stripped.startswith("|"):
            flush()
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            for cell in cells:
                if cell and not set(cell) <= set("-: "):
                    blocks.append(Block(number, cell))
            continue
        item = re.match(r"^(\d+[.)]|[-*+])\s+(.*)$", stripped)
        if item:
            flush()
            start = number
            step = item.group(1)[0].isdigit()
            paragraph = [item.group(2)]
            continue
        if stripped.startswith(">"):
            stripped = stripped.lstrip("> ")
        if not paragraph:
            start = number
        paragraph.append(stripped)
    flush()
    return blocks


def plain(text: str) -> str:
    """Removes the markup of a block and masks each inline code span.

    Args:
        text (str): prose with markdown markup.

    Returns:
        str: the prose; each code span is the one word ``XCODEX``.
    """
    text = re.sub(r"\{[\w:-]+\}`[^`]*`", CODE, text)  # roles
    text = re.sub(r"``[^`]+``|`[^`]+`", CODE, text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links
    text = re.sub(r"<https?://[^>]+>|https?://\S+", CODE, text)
    # a dotted path such as PyFlyt.base.config is an identifier
    text = re.sub(r"\b\w{2,}(?:\.\w{2,})+\b", CODE, text)
    text = re.sub(r"<[^>]+>", " ", text)  # inline html
    text = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", text)  # emphasis
    return text


def sentences(text: str) -> list[str]:
    """Splits prose into sentences.

    Args:
        text (str): prose without markup.

    Returns:
        list[str]: the sentences.
    """
    parts = re.split(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z(\[\"'])", text)
    return [part.strip() for part in parts if part.strip()]


def count_words(sentence: str) -> int:
    """Counts the words of a sentence.

    Args:
        sentence (str): one sentence without markup.

    Returns:
        int: the number of words. A code span, a number or a path is one word.
    """
    return len(re.findall(r"[A-Za-z0-9][\w./'-]*", sentence))


def is_instruction(sentence: str, step: bool) -> bool:
    """Decides whether a sentence is an instruction.

    Args:
        sentence (str): one sentence without markup.
        step (bool): whether the sentence is in a numbered list.

    Returns:
        bool: ``True`` for a step or for a sentence in the imperative.
    """
    words = re.findall(r"[A-Za-z']+", sentence)
    if not words:
        return False
    first = words[0].lower()
    if first in ("if", "when", "then", "before", "after") and "," in sentence:
        after = re.findall(r"[A-Za-z']+", sentence.split(",", 1)[1])
        first = after[0].lower() if after else first
    return step or first in IMPERATIVE_STARTS


@dataclass
class Report:
    """The result of the check.

    Attributes:
        errors (list[str]): the failures.
        warnings (list[str]): the passive-voice warnings.
        sentences (int): how many sentences were checked.
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sentences: int = 0


def vocabulary_errors(sentence: str, vocabulary: Vocabulary) -> list[str]:
    """Finds the unapproved words and the contractions of a sentence.

    Args:
        sentence (str): one sentence without markup.
        vocabulary (Vocabulary): the controlled vocabulary.

    Returns:
        list[str]: one message for each finding.
    """
    # mask the approved terms, then find the unapproved words
    masked = sentence
    for term in vocabulary.approved:
        masked = re.sub(
            rf"(?<![\w-]){re.escape(term)}(?:e?s)?(?![\w-])", "TERM", masked
        )
    errors = [
        f'unapproved word "{word}", write "{term}"'
        for pattern, word, term in vocabulary.unapproved
        # a phrase can contain an approved term, so search the original
        if pattern.search(sentence if " " in word else masked)
    ]
    errors += [
        f'contraction "{match.group(0)}"' for match in CONTRACTION_RE.finditer(sentence)
    ]
    return errors


def length_error(sentence: str, step: bool) -> None | str:
    """Checks the length of a sentence against its limit.

    Args:
        sentence (str): one sentence without markup.
        step (bool): whether the sentence is in a numbered list.

    Returns:
        None | str: the message if the sentence is too long, else ``None``.
    """
    words = count_words(sentence)
    instruction = is_instruction(sentence, step)
    limit = PROCEDURAL_LIMIT if instruction else DESCRIPTIVE_LIMIT
    if words <= limit:
        return None
    kind = "an instruction" if instruction else "a description"
    return f"{words} words, the limit for {kind} is {limit}"


def check_file(path: Path, vocabulary: Vocabulary, report: Report) -> None:
    """Checks one file and adds what it finds to the report.

    Args:
        path (Path): the markdown file.
        vocabulary (Vocabulary): the controlled vocabulary.
        report (Report): the report to add to.
    """
    try:
        name = str(path.relative_to(ROOT))
    except ValueError:
        name = str(path)
    for block in prose_blocks(path.read_text(encoding="utf-8")):
        where = f"{name}:{block.line}"
        for sentence in sentences(plain(block.text)):
            errors = vocabulary_errors(sentence, vocabulary)
            if not block.heading:
                report.sentences += 1
                errors.append(length_error(sentence, block.step) or "")
                report.warnings += [
                    f'{where}: possible passive voice "{match.group(0)}": {sentence}'
                    for match in PASSIVE_RE.finditer(sentence)
                    if match.group(1).lower() not in NOT_PASSIVE
                ]
            report.errors += [
                f"{where}: {error}: {sentence}" for error in errors if error
            ]


def docs_markdown_files() -> list[Path]:
    """Lists each markdown file of the documentation.

    This is the one list of the docs checks: the style check and the snippet
    runner (``tools/docs_run_snippets.py``) take it and drop the files that
    they skip.

    Returns:
        list[Path]: each markdown file of ``docs_source`` (not its build
            directory), then ``readme.md`` and ``MIGRATION.md``, which the docs
            include.
    """
    files = sorted(
        path
        for path in DOCS.rglob("*.md")
        if "build" not in path.relative_to(DOCS).parts
    )
    return [*files, ROOT / "readme.md", ROOT / "MIGRATION.md"]


def default_files() -> list[Path]:
    """Lists the files that the check covers by default.

    Returns:
        list[Path]: each markdown file of the documentation, without
            ``STYLE.md``, which quotes the unapproved words.
    """
    return [path for path in docs_markdown_files() if path.name not in SKIPPED_FILES]


def main() -> int:
    """Runs the check.

    Returns:
        int: 0 if no file has a failure, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path, help="files to check")
    parser.add_argument("--quiet", action="store_true", help="hide the warnings")
    args = parser.parse_args()

    vocabulary = load_vocabulary(STYLE)
    report = Report()
    files = [path.resolve() for path in args.files] or default_files()
    for path in files:
        check_file(path, vocabulary, report)

    if not args.quiet:
        for warning in report.warnings:
            print(f"warning: {warning}")
    for error in report.errors:
        print(f"error: {error}")
    print(
        f"{len(files)} files, {report.sentences} sentences checked, "
        f"{len(vocabulary.approved)} approved terms, "
        f"{len(vocabulary.unapproved)} unapproved words: "
        f"{len(report.errors)} errors, {len(report.warnings)} warnings."
    )
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
