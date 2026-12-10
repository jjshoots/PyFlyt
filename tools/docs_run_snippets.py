"""Runs each Python snippet of the documentation, headless.

The script extracts each ```` ```python ```` block from ``docs_source/**/*.md``,
``readme.md`` and ``MIGRATION.md``. The snippets of one file run in order as
one script, in one subprocess, so a snippet can use the names of the snippets
above it.

A snippet opts out with a comment that gives the reason::

    # doc: no-run: PyFlyt 1.0 API, shown for comparison

A snippet that opens the PyBullet window (``render=True`` or
``render_mode="human"``) fails the check before anything runs.

Usage::

    python tools/docs_run_snippets.py            # all files
    python tools/docs_run_snippets.py FILE ...   # only these files
    python tools/docs_run_snippets.py --list     # count the snippets, run nothing

The script uses only the standard library. Run it in the project environment
(``uv run python tools/docs_run_snippets.py``) so that ``PyFlyt`` imports.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs_source"

OPT_OUT_RE = re.compile(r"^\s*# doc: no-run\b[:\s]*(.*)$", re.MULTILINE)
WINDOW_RE = re.compile(r"render\s*=\s*True|render_mode\s*=\s*[\"']human[\"']")
FUTURE_RE = re.compile(r"^from __future__ import .*$", re.MULTILINE)
TIMEOUT_SECONDS = 900


@dataclass
class Snippet:
    """One Python code block.

    Attributes:
        line (int): the 1-based line of the first line of code.
        code (str): the code.
        reason (None | str): the reason of the opt-out, or ``None`` if the
            snippet runs.
    """

    line: int
    code: str
    reason: None | str = None


@dataclass
class Page:
    """The snippets of one file.

    Attributes:
        path (Path): the markdown file.
        snippets (list[Snippet]): its Python code blocks, in order.
        error (None | str): why the page failed, or ``None``.
    """

    path: Path
    snippets: list[Snippet] = field(default_factory=list)
    error: None | str = None

    @property
    def name(self) -> str:
        """The path of the file relative to the repository root.

        Returns:
            str: the relative path, or the full path for an outside file.
        """
        try:
            return str(self.path.relative_to(ROOT))
        except ValueError:
            return str(self.path)

    @property
    def runnable(self) -> list[Snippet]:
        """The snippets that did not opt out.

        Returns:
            list[Snippet]: the snippets to run.
        """
        return [snippet for snippet in self.snippets if snippet.reason is None]


def extract(path: Path) -> Page:
    """Extracts the Python code blocks of a markdown file.

    Args:
        path (Path): the markdown file.

    Returns:
        Page: the snippets of the file.
    """
    page = Page(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        opening = re.match(r"^(\s*)(`{3,})\s*(python|py)\s*$", lines[index])
        if not opening:
            index += 1
            continue
        indent, fence = len(opening.group(1)), opening.group(2)
        start = index + 1
        index = start
        while index < len(lines) and lines[index].strip() != fence:
            index += 1
        code = "\n".join(line[indent:] for line in lines[start:index])
        opt_out = OPT_OUT_RE.search(code)
        if opt_out and not opt_out.group(1).strip():
            page.error = f"line {start + 1}: `# doc: no-run` needs a reason"
        reason = opt_out.group(1).strip() if opt_out else None
        page.snippets.append(Snippet(start + 1, code, reason))
        index += 1
    return page


def script_of(page: Page) -> str:
    """Joins the runnable snippets of a page into one script.

    Args:
        page (Page): the page.

    Returns:
        str: the script. ``from __future__`` imports move to the top, and a
            comment marks the source line of each snippet.
    """
    futures: list[str] = []
    parts: list[str] = []
    for snippet in page.runnable:
        futures += FUTURE_RE.findall(snippet.code)
        code = FUTURE_RE.sub("", snippet.code)
        parts.append(f"# --- {page.name}:{snippet.line}\n{code}\n")
    return "\n".join([*dict.fromkeys(futures), "", *parts])


def run(page: Page) -> Page:
    """Runs the snippets of one page in a subprocess.

    Args:
        page (Page): the page.

    Returns:
        Page: the same page, with ``error`` set if it failed.
    """
    if page.error or not page.runnable:
        return page
    for snippet in page.runnable:
        if WINDOW_RE.search(snippet.code):
            page.error = (
                f"line {snippet.line}: the snippet opens the PyBullet window; "
                f"make it headless or add `# doc: no-run: <reason>`"
            )
            return page
    with tempfile.TemporaryDirectory(prefix="pyflyt_snippets_") as directory:
        script = Path(directory) / "snippets.py"
        script.write_text(script_of(page), encoding="utf-8")
        environment = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="default")
        try:
            result = subprocess.run(
                [sys.executable, str(script)],
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            page.error = f"no result after {TIMEOUT_SECONDS} s"
            return page
    if result.returncode != 0:
        page.error = (result.stderr or result.stdout).strip()[-3000:]
    return page


def default_files() -> list[Path]:
    """Lists the files that the runner covers by default.

    Returns:
        list[Path]: each markdown file of ``docs_source``, then ``readme.md``
            and ``MIGRATION.md``.
    """
    files = sorted(
        path
        for path in DOCS.rglob("*.md")
        if "build" not in path.relative_to(DOCS).parts
        # a page template, such as environments/_template.md, has placeholders
        and not path.name.startswith("_")
    )
    return [*files, ROOT / "readme.md", ROOT / "MIGRATION.md"]


def main() -> int:
    """Runs the snippets and prints a summary.

    Returns:
        int: 0 if each page passed, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path, help="files to run")
    parser.add_argument("--list", action="store_true", help="count only")
    parser.add_argument(
        "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="workers"
    )
    args = parser.parse_args()

    files = [path.resolve() for path in args.files] or default_files()
    pages = [extract(path) for path in files]
    pages = [page for page in pages if page.snippets]

    if not args.list:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pages = list(pool.map(run, pages))

    total = sum(len(page.snippets) for page in pages)
    runnable = sum(len(page.runnable) for page in pages)
    for page in pages:
        skipped = len(page.snippets) - len(page.runnable)
        status = "FAIL" if page.error else ("list" if args.list else "ok")
        note = f", {skipped} opted out" if skipped else ""
        print(f"{status:4} {page.name}: {len(page.runnable)} run{note}")
        for snippet in page.snippets:
            if snippet.reason is not None:
                print(f"       no-run at line {snippet.line}: {snippet.reason}")
        if page.error:
            print("       " + page.error.replace("\n", "\n       "))
    failed = [page for page in pages if page.error]
    print(
        f"{total} snippets in {len(pages)} files: {runnable} run, "
        f"{total - runnable} opted out, {len(failed)} files failed."
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
