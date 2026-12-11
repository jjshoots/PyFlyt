"""Configuration file for the Sphinx documentation builder."""

#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from __future__ import annotations

import os
import sys
from pathlib import Path

from packaging.version import Version
from pydantic import BaseModel
from sphinx.application import Sphinx

import PyFlyt

# the local extension with the `pyflyt-*` directives
sys.path.insert(0, str(Path(__file__).resolve().parent / "_ext"))

# -- Project information -----------------------------------------------------

project = "PyFlyt"
html_title = "PyFlyt"
copyright = "2023, Jet"
author = "Jet"
release = PyFlyt.__version__
version = release

# -- Site version ------------------------------------------------------------
# The published site has one folder for each version (`tools/docs_site.py`):
# `stable/`, one folder for each release such as `2.0.0a1/`, and `dev/`.
# PYFLYT_DOCS_VERSION names the folder that this build is for: `dev` (the
# default, also for a local build) or the PEP 440 version of a release tag
# without its `v`. The version selects the switcher entry, the canonical URLs
# and the banner: a dev build and a pre-release show a banner with a link to
# `stable/`; a final release shows none.

# the public address of the project site; jjshoots.github.io/PyFlyt/ redirects here
SITE_URL = "https://taijunjet.com/PyFlyt/"
# the site path; the switcher and the banner link use it, so that a local
# preview served under the same path works like the public site
SITE_PATH = "/PyFlyt/"

docs_version = os.environ.get("PYFLYT_DOCS_VERSION", "dev").strip() or "dev"
# until PyFlyt 2.0.0 final, `stable/` holds the PyFlyt 1.0 pages: a different
# API. The banner says so, so that a reader of 2.0 does not leave these pages.
STABLE_LINK = f'<a href="{SITE_PATH}stable/">stable pages</a>'
if Version(release) < Version("2.0.0"):
    stable_text = (
        f"The {STABLE_LINK} describe PyFlyt 1.0, which has a different API. "
        "If you use PyFlyt 2.0, stay on these pages."
    )
else:
    stable_text = f"The {STABLE_LINK} describe the newest stable release."
if docs_version == "dev":
    docs_banner = (
        "These pages describe the development version of PyFlyt "
        f"{Version(release).major}.{Version(release).minor}. {stable_text}"
    )
else:
    if str(Version(docs_version)) != docs_version:
        raise ValueError(
            f"PYFLYT_DOCS_VERSION={docs_version!r} is not a canonical PEP 440 version"
        )
    docs_banner = (
        f"These pages describe PyFlyt {docs_version}, a pre-release. {stable_text}"
        if Version(docs_version).is_prerelease
        else ""
    )

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxext.opengraph",
    "sphinx_sitemap",
    "pyflyt_docs",
]

source_suffix = [".rst", ".md"]
# readme.md, STYLE.md and the environment page template are for writers;
# _diagrams holds SVG sources that the `pyflyt-diagram` directive puts inline
exclude_patterns = [
    "readme.md",
    "STYLE.md",
    "environments/_template.md",
    "build",
    "_diagrams",
    "_ext",
]
linkcheck_ignore = []
linkcheck_timeout = 5

# `#section` links between pages, and within the included MIGRATION/CHANGELOG
myst_heading_anchors = 3
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "gymnasium": ("https://gymnasium.farama.org", None),
    "pydantic": ("https://docs.pydantic.dev/latest", None),
}
# a build without network access must not fail on the inventories
intersphinx_timeout = 10

# -- Autodoc -----------------------------------------------------------------
# The reference pages are generated from the docstrings. A config is a pydantic
# model: the `pyflyt_docs` extension replaces the `Attributes:` section of its
# docstring by a field table that it reads from the live model, and the hook
# below hides the constructor signature, which repeats every field.

autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "member-order": "bysource",
    "exclude-members": (
        "model_config,model_fields,model_computed_fields,model_post_init"
    ),
}
autodoc_typehints = "signature"
autodoc_typehints_format = "short"
python_use_unqualified_type_names = True
# one parameter per line when a signature is longer than this
maximum_signature_line_length = 72

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True

# -- Copy button -------------------------------------------------------------

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- Open Graph and sitemap --------------------------------------------------

# the canonical URL of each page is in the folder of this build
html_baseurl = f"{SITE_URL}{docs_version}/"
ogp_site_url = html_baseurl
ogp_image = "_static/img/pyflyt_cover.jpg"
ogp_enable_meta_description = True
sitemap_url_scheme = "{link}"


def _drop_model_signature(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    signature: None | str,
    return_annotation: None | str,
) -> None | tuple[str, None]:
    """Hides the constructor signature of pydantic models.

    The signature of a model is every field with its default. For an env config
    that default is a whole vehicle preset, printed in full; the field table
    already says the same in a readable form.

    Args:
        app (Sphinx): the Sphinx application.
        what (str): the kind of object being documented.
        name (str): the dotted name of the object.
        obj (object): the object itself.
        options (object): the autodoc options of the directive.
        signature (None | str): the signature autodoc found.
        return_annotation (None | str): the return annotation autodoc found.

    Returns:
        None | tuple[str, None]: an empty signature for a pydantic model,
            ``None`` to keep the signature of anything else.
    """
    if what == "class" and isinstance(obj, type) and issubclass(obj, BaseModel):
        return "", None
    return None


def _skip_parametrized_generic(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    skip: bool,
    options: object,
) -> None | bool:
    """Skips the parametrized copies of generic models.

    Pydantic stores every parametrization of a generic model, for example
    ``EnvConfig[MultirotorConfig]``, in the module of the generic itself.
    Autodoc would document each of them as one more ``EnvConfig``.

    Args:
        app (Sphinx): the Sphinx application.
        what (str): the kind of object that owns the member.
        name (str): the name of the member.
        obj (object): the member itself.
        skip (bool): whether autodoc would skip the member.
        options (object): the autodoc options of the directive.

    Returns:
        None | bool: ``True`` to skip a parametrized generic, ``None`` to
            leave the decision to autodoc.
    """
    if "[" in name:
        return True
    return None


def setup(app: Sphinx) -> None:
    """Registers the autodoc hooks of this project.

    Args:
        app (Sphinx): the Sphinx application.
    """
    app.connect("autodoc-process-signature", _drop_model_signature)
    app.connect("autodoc-skip-member", _skip_parametrized_generic)


# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = [("pyflyt.js", {"defer": "defer"})]
html_favicon = "_static/favicon.svg"
html_show_sourcelink = False
html_last_updated_fmt = None

html_context = {
    "github_user": "jjshoots",
    "github_repo": "PyFlyt",
    "github_version": "v2",
    "doc_path": "docs_source",
    "default_mode": "auto",
}

html_theme_options = {
    "logo": {
        "text": "PyFlyt",
        "image_light": "_static/logo.svg",
        "image_dark": "_static/logo.svg",
        "alt_text": "PyFlyt documentation, home",
    },
    "navbar_start": ["navbar-logo", "version-switcher"],
    # the site root holds switcher.json, written by tools/docs_site.py; the
    # build does not read it, so that it needs no network and no site
    "switcher": {
        "json_url": f"{SITE_PATH}switcher.json",
        "version_match": docs_version,
    },
    "check_switcher": False,
    "announcement": docs_banner,
    "navbar_align": "left",
    "header_links_before_dropdown": 5,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/jjshoots/PyFlyt",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/PyFlyt/",
            "icon": "fa-brands fa-python",
        },
    ],
    "use_edit_page_button": True,
    "show_prev_next": True,
    "show_toc_level": 2,
    "show_nav_level": 1,
    "navigation_depth": 3,
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
    "pygments_light_style": "tango",
    "pygments_dark_style": "github-dark",
}

# the landing page has no left sidebar: its content is the navigation; the
# top-level pages without child pages have no section navigation to show
html_sidebars = {"index": [], "migration": [], "changelog": [], "cite": []}
