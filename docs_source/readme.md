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
| `pyflyt-presets` | The table of the vehicle presets |
| `pyflyt-glossary` | The glossary, from the vocabulary table of `STYLE.md` |
| `pyflyt-diagram` | An inline SVG from `_diagrams/`, with a caption and alt text |
| `pyflyt-clip` | A clip from `_static/clips/`, with a poster image |

## Clips

`tools/docs_render_clips.py` renders the clips and the poster images from the real presets and environments.
It needs `ffmpeg`. Run it again when a preset or an environment changes how it looks.

## Publish

`./build_docs.sh` builds `../docs/` again. GitHub Pages serves that directory.
Do this only for a release of the documentation, because it replaces the committed HTML.
