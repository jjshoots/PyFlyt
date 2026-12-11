# Build the documentation

The source is MyST markdown. Sphinx and the pydata theme build it.
`STYLE.md` gives the rules for the language and the approved vocabulary. Read it before you write.

## Check a change

Run the three checks from the repository root. CI runs the same commands.

```sh
make -C docs_source check
```

The `check` target does these steps:

1. `tools/docs_style_check.py` checks the prose against `STYLE.md`.
2. `tools/docs_run_snippets.py` runs each Python snippet, headless.
3. `sphinx-build -W` builds the HTML into `docs_source/build/html`. A warning is an error.

To build only the HTML into a directory of your choice:

```sh
uv run --with-requirements docs_source/requirements.txt sphinx-build -W --keep-going -b html docs_source /tmp/pyflyt_docs
```

## What the build generates

Do not write these by hand. The local extension `_ext/pyflyt_docs.py` generates them from the live code.

| Directive | Output |
| --- | --- |
| `pyflyt-config` | The field table of a pydantic model: type, default, constraints, description |
| `pyflyt-space` | The observation space or the action space of an environment |
| `pyflyt-info` | The keys of `info` of an environment, from a real `reset` |
| `pyflyt-presets` | The table of the vehicle presets. The content of the directive gives one `NAME: description` line for each preset; the build fails if a preset has no line. |
| `pyflyt-flight-modes` | The action and the bounds of each QuadX flight mode of an environment, from its default Config. `:modes:` selects the flight modes, for example `0 -1 7`. |
| `pyflyt-glossary` | The glossary, from the vocabulary table of `STYLE.md` |
| `pyflyt-diagram` | An inline SVG from `_diagrams/`, with a caption and alt text |
| `pyflyt-clip` | A clip from `_static/clips/`, with a poster image. The build fails if the poster does not exist. |
| `pyflyt-unverified` | The mark of an unverified environment, directly below the title of its page |

The field table of an environment Config has a caption with the rates of the default Config: `agent_hz`, `control_hz` and `env_step_ratio`.
`tools/docs_unverified_check.py` checks each count of environments on a page against the code, and each Unverified card footer against its page.

## Clips

`tools/docs_render_clips.py` renders the clips and the poster images from the real presets and environments.
It needs `ffmpeg`. Run it again when a preset or an environment changes how it looks.

## Versions

The public site has one folder for each version. GitHub Pages serves the `gh-pages` branch under `/PyFlyt/`.

| Folder | Content |
| --- | --- |
| `stable/` | The newest release that is not a pre-release |
| `2.0.0a1/` | One frozen folder for each release tag |
| `dev/` | The tip of the `v2` branch |

The root `index.html` goes to `stable/`. Each old page path of the 1.0 site at the root goes to the same page of the 1.0 site in its folder. The root `switcher.json` lists the versions for the version switcher.
`tools/docs_site.py` writes these files. The CI workflow `.github/workflows/docs.yml` runs it after each push to `v2` and after each release.

The environment variable `PYFLYT_DOCS_VERSION` gives the version of a build: `dev` (the default) or the version of a release tag without the `v`.
A `dev` build and a pre-release build show a banner of one line with a link to `stable/`.

To see a local preview of the site, run `./build_docs.sh`.
The script does not change the public site.
