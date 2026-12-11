"""Tests for the versioned documentation site script, `tools/docs_site.py`.

Covers:
    1. A dev build goes to `dev/`; the shared files are written.
    2. A pre-release goes to its own folder and never to `stable/`.
    3. A final release goes to its folder and to `stable/`; the old stable
       documentation is kept in the folder of its version.
    4. An older final release does not replace `stable/`.
    5. The switcher lists stable, the releases newest first (PEP 440), then dev.
    6. A publish never deletes another version folder.
    7. Invalid versions and invalid `--stable-only` calls fail.
    8. The command line interface.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "docs_site.py"


def _script() -> ModuleType:
    """Loads the site script as a module.

    Returns:
        ModuleType: the loaded `docs_site` module.
    """
    spec = importlib.util.spec_from_file_location("docs_site", SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(root: Path, label: str) -> Path:
    """Writes a fake Sphinx build whose pages carry a label.

    Args:
        root (Path): the directory to create the build in.
        label (str): the text of the pages.

    Returns:
        Path: the build directory.
    """
    html = root / f"build_{label}"
    (html / "_static").mkdir(parents=True)
    (html / ".doctrees").mkdir()
    (html / "index.html").write_text(label)
    (html / "_static" / "page.css").write_text(label)
    (html / ".doctrees" / "env.pickle").write_text(label)
    return html


def _switcher(site: Path) -> list[dict[str, object]]:
    """Reads the switcher entries of a site.

    Args:
        site (Path): the root of the site.

    Returns:
        list[dict[str, object]]: the entries.
    """
    return json.loads((site / "switcher.json").read_text())


def test_dev(tmp_path: Path) -> None:
    """A dev build goes to `dev/`, without build-only files."""
    module = _script()
    site = tmp_path / "site"
    result = module.publish(site, _build(tmp_path, "dev"), "dev")
    assert result.folders == ("dev",)
    assert (site / "dev" / "index.html").read_text() == "dev"
    assert not (site / "dev" / ".doctrees").exists()
    assert (site / ".nojekyll").is_file()
    assert 'url=stable/"' in (site / "index.html").read_text()
    assert _switcher(site) == [{"name": "dev", "version": "dev", "url": "/PyFlyt/dev/"}]


def test_prerelease_never_stable(tmp_path: Path) -> None:
    """A pre-release gets its folder and a label; `stable/` keeps the final release."""
    module = _script()
    site = tmp_path / "site"
    module.publish(site, _build(tmp_path, "old"), "0.30.0", stable_only=True)
    result = module.publish(site, _build(tmp_path, "alpha"), "2.0.0a1")
    assert result.folders == ("2.0.0a1",)
    assert (site / "stable" / "index.html").read_text() == "old"
    assert not (site / "0.30.0").exists()
    assert _switcher(site) == [
        {
            "name": "0.30.0 (stable)",
            "version": "0.30.0",
            "url": "/PyFlyt/stable/",
            "preferred": True,
        },
        {
            "name": "2.0.0a1 (pre-release)",
            "version": "2.0.0a1",
            "url": "/PyFlyt/2.0.0a1/",
        },
    ]


def test_prerelease_without_stable(tmp_path: Path) -> None:
    """With no final release, the site has no stable entry at all."""
    module = _script()
    site = tmp_path / "site"
    module.publish(site, _build(tmp_path, "alpha"), "2.0.0a1")
    assert not (site / "stable").exists()
    assert all("preferred" not in entry for entry in _switcher(site))


def test_final_release_replaces_stable(tmp_path: Path) -> None:
    """A newer final release becomes stable; the old stable keeps a folder."""
    module = _script()
    site = tmp_path / "site"
    module.publish(site, _build(tmp_path, "old"), "0.30.0", stable_only=True)
    module.publish(site, _build(tmp_path, "alpha"), "2.0.0a1")
    module.publish(site, _build(tmp_path, "dev"), "dev")
    result = module.publish(site, _build(tmp_path, "final"), "2.0.0")
    assert result.folders == ("2.0.0", "0.30.0", "stable")
    assert (site / "stable" / "index.html").read_text() == "final"
    assert (site / "0.30.0" / "index.html").read_text() == "old"
    assert (site / "2.0.0a1" / "index.html").read_text() == "alpha"
    assert (site / "dev" / "index.html").read_text() == "dev"
    names = [entry["name"] for entry in _switcher(site)]
    assert names == [
        "2.0.0 (stable)",
        "2.0.0",
        "2.0.0a1 (pre-release)",
        "0.30.0",
        "dev",
    ]


def test_older_release_keeps_stable(tmp_path: Path) -> None:
    """A final release older than stable gets a folder and leaves `stable/`."""
    module = _script()
    site = tmp_path / "site"
    module.publish(site, _build(tmp_path, "new"), "2.0.0")
    result = module.publish(site, _build(tmp_path, "patch"), "1.9.1")
    assert result.folders == ("1.9.1",)
    assert (site / "stable" / "index.html").read_text() == "new"
    assert module.stable_version(site) == module.Version("2.0.0")


def test_pep440_order(tmp_path: Path) -> None:
    """The release folders are in PEP 440 order, not in string order."""
    module = _script()
    site = tmp_path / "site"
    for version in ("2.0.0a2", "2.0.0a10", "2.0.0rc1", "2.0.0b1", "10.0.0a1"):
        module.publish(site, _build(tmp_path, version), version)
    (site / "not-a-version").mkdir()
    versions = [str(v) for v in module.release_folders(site)]
    assert versions == ["10.0.0a1", "2.0.0rc1", "2.0.0b1", "2.0.0a10", "2.0.0a2"]


def test_republish_keeps_other_folders(tmp_path: Path) -> None:
    """A publish replaces its own folder and no other."""
    module = _script()
    site = tmp_path / "site"
    module.publish(site, _build(tmp_path, "alpha"), "2.0.0a1")
    module.publish(site, _build(tmp_path, "dev1"), "dev")
    (site / "dev" / "stale.html").write_text("stale")
    (site / "CNAME").write_text("example.org")
    module.publish(site, _build(tmp_path, "dev2"), "dev")
    assert (site / "dev" / "index.html").read_text() == "dev2"
    assert not (site / "dev" / "stale.html").exists()
    assert (site / "2.0.0a1" / "index.html").read_text() == "alpha"
    assert (site / "CNAME").read_text() == "example.org"


@pytest.mark.parametrize("version", ["v2.0.0a1", "2.0.0-alpha1", "stable", "latest"])
def test_invalid_version(tmp_path: Path, version: str) -> None:
    """A version that is not a canonical PEP 440 version fails."""
    module = _script()
    with pytest.raises(ValueError):
        module.publish(tmp_path / "site", _build(tmp_path, "x"), version)


@pytest.mark.parametrize("version", ["dev", "2.0.0a1"])
def test_stable_only_rejects(tmp_path: Path, version: str) -> None:
    """`stable_only` rejects dev and pre-releases."""
    module = _script()
    with pytest.raises(ValueError):
        module.publish(
            tmp_path / "site", _build(tmp_path, "x"), version, stable_only=True
        )


def test_stable_only_rejects_older(tmp_path: Path) -> None:
    """`stable_only` rejects a version older than stable."""
    module = _script()
    site = tmp_path / "site"
    module.publish(site, _build(tmp_path, "new"), "2.0.0")
    with pytest.raises(ValueError):
        module.publish(site, _build(tmp_path, "old"), "0.30.0", stable_only=True)


def test_missing_build(tmp_path: Path) -> None:
    """A directory without `index.html` is not a build."""
    module = _script()
    with pytest.raises(FileNotFoundError):
        module.publish(tmp_path / "site", tmp_path, "dev")


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command line publishes and reports; an error gives status 1."""
    module = _script()
    site = tmp_path / "site"
    html = str(_build(tmp_path, "dev"))
    assert (
        module.main(
            ["publish", "--site", str(site), "--html", html, "--version", "dev"]
        )
        == 0
    )
    assert "wrote dev" in capsys.readouterr().out
    assert (
        module.main(["publish", "--site", str(site), "--html", html, "--version", "v1"])
        == 1
    )
    assert "canonical" in capsys.readouterr().err


def _legacy_build(root: Path) -> Path:
    """Writes a fake 1.0 site with pages at several depths.

    Args:
        root (Path): the directory to create the build in.

    Returns:
        Path: the build directory.
    """
    html = _build(root, "legacy")
    (html / "documentation" / "core").mkdir(parents=True)
    (html / "documentation.html").write_text("doc")
    (html / "documentation" / "core" / "aviary.html").write_text("aviary")
    (html / "_static" / "logo.png").write_text("png")
    return html


def _target(stub: Path) -> str:
    """Reads the redirect target of a stub.

    Args:
        stub (Path): the stub file.

    Returns:
        str: the target of its canonical link.
    """
    text = stub.read_text()
    assert text.startswith("<!DOCTYPE html>\n<!-- pyflyt-legacy-redirect -->")
    assert "location.hash" in text
    return text.split('<link rel="canonical" href="')[1].split('"')[0]


def test_legacy_redirects(tmp_path: Path) -> None:
    """Each old 1.0 page gets a stub at the root that points into `stable/`."""
    module = _script()
    site = tmp_path / "site"
    result = module.publish(
        site, _legacy_build(tmp_path), "0.30.0", stable_only=True, legacy_label="0.x"
    )
    # index.html is the real root redirect, not a stub; assets get no stub
    assert result.stubs == 2
    record = json.loads((site / "legacy_redirects.json").read_text())
    assert record == {
        "version": "0.30.0",
        "label": "0.x",
        "paths": ["documentation.html", "documentation/core/aviary.html", "index.html"],
    }
    assert 'url=stable/"' in (site / "index.html").read_text()
    assert not (site / "_static").exists()
    for rel in ("documentation.html", "documentation/core/aviary.html"):
        target = _target(site / rel)
        assert (site / rel).parent.joinpath(target).resolve() == (
            site / "stable" / rel
        ).resolve()
        assert (site / "stable" / rel).is_file()
    assert _switcher(site)[0]["name"] == "0.x (stable)"


def test_legacy_redirects_follow_archive(tmp_path: Path) -> None:
    """After a newer final release, the stubs point at the archived 1.0 folder."""
    module = _script()
    site = tmp_path / "site"
    module.publish(
        site, _legacy_build(tmp_path), "0.30.0", stable_only=True, legacy_label="0.x"
    )
    module.publish(site, _build(tmp_path, "alpha"), "2.0.0a1")
    assert _target(site / "documentation.html") == "stable/documentation.html"
    result = module.publish(site, _build(tmp_path, "final"), "2.0.0")
    assert result.stubs == 2
    assert _target(site / "documentation.html") == "0.30.0/documentation.html"
    assert _target(site / "documentation" / "core" / "aviary.html") == (
        "../../0.30.0/documentation/core/aviary.html"
    )
    assert (site / "0.30.0" / "documentation.html").read_text() == "doc"
    names = [entry["name"] for entry in _switcher(site)]
    assert names == ["2.0.0 (stable)", "2.0.0", "2.0.0a1 (pre-release)", "0.x"]


def test_legacy_redirects_never_overwrite(tmp_path: Path) -> None:
    """A real root file and the version folders never get a stub."""
    module = _script()
    site = tmp_path / "site"
    html = _legacy_build(tmp_path)
    (html / "dev").mkdir()
    (html / "dev" / "page.html").write_text("old dev page")
    (html / "2.0.0a1.html").write_text("a page, not a folder")
    site.mkdir()
    (site / "documentation.html").write_text("a real file")
    module.publish(site, _build(tmp_path, "dev"), "dev")
    result = module.publish(site, html, "0.30.0", stable_only=True, legacy_label="0.x")
    assert (site / "documentation.html").read_text() == "a real file"
    assert (site / "dev" / "index.html").read_text() == "dev"
    assert not (site / "dev" / "page.html").exists()
    assert (site / "2.0.0a1.html").is_file()
    assert result.stubs == 2


def test_legacy_label_needs_stable_only(tmp_path: Path) -> None:
    """`legacy_label` without `stable_only` fails."""
    module = _script()
    with pytest.raises(ValueError):
        module.publish(
            tmp_path / "site", _build(tmp_path, "x"), "0.30.0", legacy_label="0.x"
        )
