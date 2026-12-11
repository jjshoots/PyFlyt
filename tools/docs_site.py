"""Assembles the versioned documentation site that GitHub Pages serves.

The site is the ``gh-pages`` branch. GitHub Pages serves it under
``/PyFlyt/``. Its layout:

- ``index.html``: a redirect to ``stable/``.
- ``stable/``: the documentation of the newest release that is not a
  pre-release.
- ``<version>/``: one frozen folder for each release, for example ``2.0.0a1/``.
- ``dev/``: the documentation of the tip of the development branch.
- ``switcher.json``: the entries of the version switcher of the theme.
- ``.nojekyll``: tells GitHub Pages to serve the folders that start with ``_``.
- ``legacy_redirects.json`` and one redirect stub for each of its paths: the
  1.0 site was once served at the site root, so each of its old page paths
  sends the browser to the same page wherever the 1.0 site lives now.

``publish`` copies one built HTML directory into its folder and then writes
``switcher.json``, ``index.html`` and ``.nojekyll`` again. It replaces only the
folder of the version it publishes, and ``stable/`` for a newer final release.
Before it replaces ``stable/``, it keeps the old stable documentation in the
folder of its version, if that folder does not exist. It never deletes a
version folder.

The version of ``stable/`` is the ``version`` of the preferred entry of
``switcher.json``. The other entries come from the folders of the site.
The 1.0 site is placed once with ``--stable-only --legacy-label 0.x``: the
label replaces its version in the switcher, and the script records each of
its HTML paths in ``legacy_redirects.json``. Each publish writes the stubs
again. They point at ``stable/`` while the 1.0 site is stable, and at its
archived folder after a newer release replaces ``stable/``. A stub never
replaces a real file, and no stub goes into a version folder.

Versions are ordered by PEP 440 (``packaging.version``). The script does not
use the network.

Usage::

    # the tip of the development branch, into dev/
    python tools/docs_site.py publish --site SITE --html BUILD --version dev
    # a release, into 2.0.0a1/ (and stable/ for a final release)
    python tools/docs_site.py publish --site SITE --html BUILD --version 2.0.0a1
    # a stable site that has no folder of its own (the 1.0 site)
    python tools/docs_site.py publish --site SITE --html BUILD --version 0.30.0 \
        --stable-only --legacy-label 0.x
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import NamedTuple, TypedDict

from packaging.version import InvalidVersion, Version

# the path at which GitHub Pages serves the project site; the switcher, the
# redirect and the banner link use it so that a preview served under the same
# prefix behaves like the public site
SITE_PREFIX = "/PyFlyt/"
STABLE = "stable"
DEV = "dev"
SWITCHER = "switcher.json"
LEGACY = "legacy_redirects.json"
# the first line of each stub; a file without it is never overwritten
STUB_MARK = "<!-- pyflyt-legacy-redirect -->"
# files that a Sphinx build writes and that the site does not serve
BUILD_ONLY = (".doctrees",)

REDIRECT_HTML = """<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>PyFlyt documentation</title>
    <meta http-equiv="refresh" content="0; url=stable/">
    <link rel="canonical" href="stable/">
  </head>
  <body>
    <p>The documentation is at <a href="stable/">stable/</a>.</p>
  </body>
</html>
"""


STUB_HTML = """<!DOCTYPE html>
{mark}
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>PyFlyt documentation</title>
    <script>location.replace({target_js} + location.hash);</script>
    <meta http-equiv="refresh" content="0; url={target}">
    <link rel="canonical" href="{target}">
  </head>
  <body>
    <p>This page moved to <a href="{target}">{target}</a>.</p>
  </body>
</html>
"""


class Legacy(NamedTuple):
    """The record of the 1.0 site, from ``legacy_redirects.json``.

    Attributes:
        version (Version): the version of the 1.0 site.
        label (str): the switcher label of that version, for example ``0.x``.
        paths (tuple[str, ...]): each HTML path of the 1.0 site, relative to
            the old site root.
    """

    version: Version
    label: str
    paths: tuple[str, ...]


class SwitcherEntry(TypedDict, total=False):
    """One entry of ``switcher.json``, in the format of pydata-sphinx-theme.

    Attributes:
        name (str): the label in the switcher.
        version (str): the version that a build matches with ``version_match``.
        url (str): the site path of the folder.
        preferred (bool): marks the stable entry.
    """

    name: str
    version: str
    url: str
    preferred: bool


class Published(NamedTuple):
    """The result of one ``publish``.

    Attributes:
        folders (tuple[str, ...]): the folders that the call wrote, in order.
        entries (list[SwitcherEntry]): the new entries of ``switcher.json``.
        stubs (int): the number of legacy redirect stubs written.
    """

    folders: tuple[str, ...]
    entries: list[SwitcherEntry]
    stubs: int


def parse_release(name: str) -> Version:
    """Parses a release version and requires its canonical PEP 440 form.

    Args:
        name (str): the version, for example ``2.0.0a1``; not ``v2.0.0a1``.

    Returns:
        Version: the parsed version.

    Raises:
        ValueError: if the name is not a canonical PEP 440 version.
    """
    try:
        version = Version(name)
    except InvalidVersion as error:
        raise ValueError(f"{name!r} is not a PEP 440 version") from error
    if str(version) != name:
        raise ValueError(
            f"{name!r} is not in canonical form; use {str(version)!r} as the folder"
        )
    return version


def release_folders(site: Path) -> list[Version]:
    """Lists the release folders of a site, newest first.

    Args:
        site (Path): the root of the site.

    Returns:
        list[Version]: the version of each folder whose name is a canonical
            PEP 440 version, in descending order.
    """
    versions: list[Version] = []
    if not site.is_dir():
        return versions
    for child in site.iterdir():
        if not child.is_dir():
            continue
        try:
            versions.append(parse_release(child.name))
        except ValueError:
            continue
    return sorted(versions, reverse=True)


def stable_version(site: Path) -> None | Version:
    """Reads the version of ``stable/`` from the preferred switcher entry.

    Args:
        site (Path): the root of the site.

    Returns:
        None | Version: the stable version, or ``None`` if the site has no
            ``switcher.json`` or no preferred entry.
    """
    path = site / SWITCHER
    if not path.is_file():
        return None
    entries: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{path} does not hold a list")
    for entry in entries:
        if isinstance(entry, dict) and entry.get("preferred") is True:
            return parse_release(str(entry["version"]))
    return None


def read_legacy(site: Path) -> None | Legacy:
    """Reads ``legacy_redirects.json``.

    Args:
        site (Path): the root of the site.

    Returns:
        None | Legacy: the record, or ``None`` if the site has none.
    """
    path = site / LEGACY
    if not path.is_file():
        return None
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold an object")
    paths = data["paths"]
    if not isinstance(paths, list):
        raise ValueError(f"{path}: 'paths' is not a list")
    return Legacy(
        version=parse_release(str(data["version"])),
        label=str(data["label"]),
        paths=tuple(str(item) for item in paths),
    )


def _label(version: Version, legacy: None | Legacy) -> str:
    """Gives the switcher label of a version.

    Args:
        version (Version): the version.
        legacy (None | Legacy): the record of the 1.0 site.

    Returns:
        str: the label of the 1.0 site for its version, else the version.
    """
    if legacy is not None and version == legacy.version:
        return legacy.label
    return str(version)


def _is_version_folder(name: str) -> bool:
    """Tells if a top-level name is a version folder of the site.

    Args:
        name (str): the first part of a site path.

    Returns:
        bool: ``True`` for ``stable``, ``dev`` and each release version.
    """
    if name in (STABLE, DEV):
        return True
    try:
        parse_release(name)
    except ValueError:
        return False
    return True


def legacy_home(site: Path, legacy: Legacy, stable: None | Version) -> None | str:
    """Finds the folder that holds the 1.0 site now.

    Args:
        site (Path): the root of the site.
        legacy (Legacy): the record of the 1.0 site.
        stable (None | Version): the version of ``stable/``.

    Returns:
        None | str: the archived folder of its version if it exists, else
            ``stable`` while it is the stable version, else ``None``.
    """
    if (site / str(legacy.version)).is_dir():
        return str(legacy.version)
    if stable == legacy.version and (site / STABLE).is_dir():
        return STABLE
    return None


def write_legacy_redirects(site: Path, legacy: Legacy, home: str) -> int:
    """Writes one redirect stub at the site root for each old 1.0 page.

    A stub at ``a/b.html`` sends the browser to ``../<home>/a/b.html`` and
    keeps the ``#fragment``. The target is relative, so it works on each host.

    Args:
        site (Path): the root of the site.
        legacy (Legacy): the record of the 1.0 site.
        home (str): the folder that holds the 1.0 site now.

    Returns:
        int: the number of stubs written.
    """
    written = 0
    for rel in legacy.paths:
        parts = Path(rel).parts
        if not parts or ".." in parts or _is_version_folder(parts[0]):
            continue
        stub = site.joinpath(*parts)
        if stub.exists() and not stub.read_text(encoding="utf-8").startswith(
            f"<!DOCTYPE html>\n{STUB_MARK}"
        ):
            continue
        target = "../" * (len(parts) - 1) + f"{home}/{rel}"
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text(
            STUB_HTML.format(
                mark=STUB_MARK, target=target, target_js=json.dumps(target)
            ),
            encoding="utf-8",
        )
        written += 1
    return written


def switcher_entries(
    site: Path, stable: None | Version, legacy: None | Legacy = None
) -> list[SwitcherEntry]:
    """Builds the entries of ``switcher.json`` from the folders of a site.

    The order: the stable entry, each release folder newest first, then dev.
    A pre-release has the label ``(pre-release)``. The 1.0 site has the label
    of its record in place of its version.

    Args:
        site (Path): the root of the site.
        stable (None | Version): the version of ``stable/``.
        legacy (None | Legacy): the record of the 1.0 site.

    Returns:
        list[SwitcherEntry]: the entries.
    """
    entries: list[SwitcherEntry] = []
    if stable is not None and (site / STABLE).is_dir():
        entries.append(
            {
                "name": f"{_label(stable, legacy)} (stable)",
                "version": str(stable),
                "url": f"{SITE_PREFIX}{STABLE}/",
                "preferred": True,
            }
        )
    for version in release_folders(site):
        label = _label(version, legacy)
        if version.is_prerelease:
            label = f"{label} (pre-release)"
        entries.append(
            {"name": label, "version": str(version), "url": f"{SITE_PREFIX}{version}/"}
        )
    if (site / DEV).is_dir():
        entries.append({"name": DEV, "version": DEV, "url": f"{SITE_PREFIX}{DEV}/"})
    return entries


def _copy_build(html: Path, dest: Path) -> None:
    """Replaces a folder of the site with a built HTML directory.

    Args:
        html (Path): the built HTML directory.
        dest (Path): the folder of the site.
    """
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(html, dest, ignore=shutil.ignore_patterns(*BUILD_ONLY))


def publish(
    site: Path,
    html: Path,
    version: str,
    stable_only: bool = False,
    legacy_label: None | str = None,
) -> Published:
    """Copies one build into the site and writes the shared files again.

    Args:
        site (Path): the root of the site; it is created if it does not exist.
        html (Path): the built HTML directory.
        version (str): ``dev`` or a canonical PEP 440 version.
        stable_only (bool): copy a final release into ``stable/`` only, with
            no folder of its own.
        legacy_label (None | str): with ``stable_only``, record this build as
            the 1.0 site that was once at the site root: its switcher label and
            the HTML paths that get redirect stubs.

    Returns:
        Published: the folders written and the new switcher entries.

    Raises:
        ValueError: if the version is not valid, or if ``stable_only`` is set
            for ``dev`` or a pre-release, or for a version older than stable,
            or if ``legacy_label`` is set without ``stable_only``.
        FileNotFoundError: if ``html`` has no ``index.html``.
    """
    if not (html / "index.html").is_file():
        raise FileNotFoundError(
            f"{html} has no index.html; is it a built HTML directory?"
        )
    if legacy_label is not None and not stable_only:
        raise ValueError("legacy_label needs stable_only")
    site.mkdir(parents=True, exist_ok=True)
    stable = stable_version(site)
    folders: list[str] = []

    if version == DEV:
        if stable_only:
            raise ValueError("dev cannot be the stable documentation")
        _copy_build(html, site / DEV)
        folders.append(DEV)
    else:
        release = parse_release(version)
        if stable_only and release.is_prerelease:
            raise ValueError(
                f"{release} is a pre-release; stable must be a final release"
            )
        if stable_only and stable is not None and release < stable:
            raise ValueError(f"{release} is older than the stable version {stable}")
        if not stable_only:
            _copy_build(html, site / version)
            folders.append(version)
        if not release.is_prerelease and (stable is None or release >= stable):
            # keep the documentation that stable/ holds now in its own folder
            if stable is not None and stable != release and (site / STABLE).is_dir():
                archive = site / str(stable)
                if not archive.exists():
                    shutil.copytree(site / STABLE, archive)
                    folders.append(str(stable))
            _copy_build(html, site / STABLE)
            folders.append(STABLE)
            stable = release
        if legacy_label is not None:
            paths = sorted(p.relative_to(html).as_posix() for p in html.rglob("*.html"))
            record = {"version": str(release), "label": legacy_label, "paths": paths}
            (site / LEGACY).write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )

    (site / "index.html").write_text(REDIRECT_HTML, encoding="utf-8")
    (site / ".nojekyll").touch()
    legacy = read_legacy(site)
    stubs = 0
    if legacy is not None:
        home = legacy_home(site, legacy, stable)
        if home is not None:
            stubs = write_legacy_redirects(site, legacy, home)
    entries = switcher_entries(site, stable, legacy)
    (site / SWITCHER).write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return Published(folders=tuple(folders), entries=entries, stubs=stubs)


def main(argv: None | list[str] = None) -> int:
    """Runs the command line interface.

    Args:
        argv (None | list[str]): the arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        int: the exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pub = commands.add_parser("publish", help="copy one build into the site")
    pub.add_argument("--site", type=Path, required=True, help="the root of the site")
    pub.add_argument(
        "--html", type=Path, required=True, help="the built HTML directory"
    )
    pub.add_argument(
        "--version", required=True, help="'dev' or a PEP 440 version, no 'v'"
    )
    pub.add_argument(
        "--stable-only",
        action="store_true",
        help="copy a final release into stable/ only, with no folder of its own",
    )
    pub.add_argument(
        "--legacy-label",
        help="with --stable-only: the switcher label of the 1.0 site (e.g. 0.x); "
        "records its pages for redirect stubs at the site root",
    )
    args = parser.parse_args(argv)
    try:
        result = publish(
            args.site,
            args.html,
            args.version,
            stable_only=args.stable_only,
            legacy_label=args.legacy_label,
        )
    except (ValueError, FileNotFoundError) as error:
        print(f"docs_site: {error}", file=sys.stderr)
        return 1
    print(f"docs_site: wrote {', '.join(result.folders)}; {result.stubs} legacy stubs")
    for entry in result.entries:
        print(f"  {entry['name']:<24} {entry['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
