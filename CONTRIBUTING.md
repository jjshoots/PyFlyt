# PyFlyt Contribution Guidelines

We accept these contributions:

- Bug reports
- Pull requests for bug fixes
- Documentation improvements
- Features

We may accept these contributions as well, but the approval process may take some time as we try to keep implementations here as high quality as possible:

- New vehicles
- New environments
- New components

# Development

This section contains technical instructions and hints for contributors.

## Quick start

PyFlyt uses [uv](https://docs.astral.sh/uv/) for its environment and its dependencies.

```sh
git clone -b v2 https://github.com/jjshoots/PyFlyt && cd PyFlyt
make install    # uv sync: the package and the dev dependencies
make test-fast  # the fast, headless test tier
```

| Command | What it does | When to run it |
| --- | --- | --- |
| `make install` | `uv sync`: installs the package and the `dev` dependency group | Once, and after `pyproject.toml` or `uv.lock` changes |
| `make format` | The full pre-commit gate on all files | Before you commit |
| `make test-fast` | The fast test tier (`pytest --fast`), in parallel | After each change |
| `make test` | The full test suite, in parallel | Before you open or update a pull request |
| `make ruler` | Regenerates the agent instructions from `.ruler/` | After you edit `.ruler/` |

`make help` lists every target.
Run any other tool through uv, for example `uv run pytest tests/test_base.py`.

Python 3.10 is the minimum version. Do not use newer syntax.

### macOS

On recent macOS toolchains the `pybullet` build fails in its bundled zlib with an error about `fdopen`.
Prefix the command that builds it:

```sh
CFLAGS="-Dfdopen=fdopen" make install
```

### Linux

`pybullet` 3.2.7 has no wheel for recent Linux toolchains, so uv builds it from source.
With GCC 14 the build fails with an `incompatible-pointer-types` error.
Prefix the command that builds it:

```sh
CFLAGS="-Wno-error=incompatible-pointer-types" make install
```

## The design contract

PyFlyt 2.0 is built on one pattern: `Config -> .instantiate(ctx) -> Instance`.
Read these before you add a config, a component, a vehicle, an environment or a test:

- [`AGENTS.md`](AGENTS.md): the rules in short, the repository map and the conventions.
- [`.ruler/skills/fanout-gardener/reference/patterns.md`](.ruler/skills/fanout-gardener/reference/patterns.md): the pattern library. For each job it gives the canonical shape, the accepted variants, and the shapes that count as drift.
- [`.ruler/skills/fanout-gardener/reference/north_star.md`](.ruler/skills/fanout-gardener/reference/north_star.md): the exemplar file of each tier.

Copy the shape of the exemplar. A shape that the pattern library lists as **Open** is older code that has not been migrated: leave it, and do not add more of it.

The conventions that reviews enforce most often:

- Structured data that crosses a function boundary is a pydantic model, not a `dict`.
- Every `instantiate` and `__init__` has an explicit, typed signature. No `**kwargs` passthrough.
- No new `Any`, no `cast`, no bare `# type: ignore`.
- A construction check is a field type or a `model_validator(mode="after")`, not an `assert`.
- Field types come from `PyFlyt/base/types.py`. Annotate arrays with `FloatArray`, `IntArray` or `BoolArray`, not a bare `np.ndarray`.
- A config never holds runtime state. Runtime handles go in a context.
- Randomness comes from the one `np.random.Generator` that is passed in.
- No backwards-compatibility shim for the 1.0 API.

## Formatting, linting and types

`make format` runs [pre-commit](https://pre-commit.com/) on all files.
[`.pre-commit-config.yaml`](.pre-commit-config.yaml) is the definition of the gate, and CI runs the same hooks.

| Hook | Checks |
| --- | --- |
| ruff, ruff-format | Lint and format; the rule sets are in `pyproject.toml` |
| codespell | Spelling |
| pyright | Types, in `PyFlyt/` and `tests/`; strict in `PyFlyt/base` |
| import-linter | The layering contract of the packages, in `pyproject.toml` |
| drift ratchet | The count of banned code shapes in `PyFlyt/` may not grow |

Some hooks rewrite files. If `make format` fails after it changed files, run it again.

To run the hooks on every commit, install them once:

```sh
uv run pre-commit install
```

### Docstrings

Docstrings follow the [Google style](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html), enforced by ruff.
Every module, class and function needs one.
Write `Args:` and `Attributes:` entries as `name (type): description`.
The API reference of the documentation is generated from these docstrings, and the `Attributes:` section of a config is what documents its fields.

## Tests

The tests are in `tests/` and run in parallel with `pytest-xdist`.

- **`make test-fast`** is the inner loop. It passes `--fast`, which deselects the tests marked `slow`. It runs in seconds and touches every layer once.
- **`make test`** is the gate before a merge. It runs everything.
- `uv run pytest tests/test_<name>.py` runs one file. Add `--fast` for the fast tier or `-n auto` to run in parallel.
- Extra pytest arguments go in `PYTEST_ARGS`: `make test PYTEST_ARGS="-k waypoints"`.

Mark a new test `@pytest.mark.slow` if it takes more than about one second.
For a parametrized sweep, keep one representative parameter fast and mark the others slow (`tests/tiers.py` has a helper).
Markers are strict: register a new one in `pyproject.toml`.

### Tests are headless

No test opens a window by default.

- A test that needs the PyBullet GUI is marked `@pytest.mark.gui`. It is deselected unless you pass `--gui`.
- Without `--gui`, any attempt to connect to PyBullet in a GUI mode raises, so a test cannot open a window by accident.
- Camera and `rgb_array` tests need no display: a headless PyBullet client renders in software.
- On Linux the make targets wrap pytest in `xvfb-run` when it is installed, and CI passes `--gui` under Xvfb.
- Xvfb does not work for the PyBullet window on macOS. Do not pass `--gui` there unless you want windows to open.

In a test, do not construct anything with `render=True` or `render_mode="human"` outside a `gui`-marked test.

### Golden fixtures

`tests/golden/data/*.npz` are frozen, seeded reference trajectories.
The tests re-run the rollout functions in `tests/golden/rollouts.py` and compare the result with the fixtures.
The capture script and the tests import the same rollouts, so they cannot drift apart.

The comparison:

| Setting | Comparison |
| --- | --- |
| Default, on every platform and in CI | Floats with `rtol = atol = 1e-11` |
| `PYFLYT_GOLDEN_EXACT=1` | Floats bitwise |

Integer and bool arrays, shapes, dtypes and keys must always match exactly.
Bitwise float equality holds only on the toolchain that captured the fixtures.
Other toolchains differ by float noise: up to 9.99e-14 with GCC 14 on GitHub's `ubuntu-latest`, and up to 2.3e-13 on macOS arm64.
Use `PYFLYT_GOLDEN_EXACT=1` only on the capture machine.

The policy:

- A golden failure means that the physics output changed. Find the cause before you touch a fixture.
- Recapture only when the change in output is intended.
- Capture all fixtures on one machine.
- Never loosen the tolerance to hide a regression.
- State each recapture, its reason and the capture machine in the commit message.

To recapture (on headless Linux; elsewhere, drop `xvfb-run -a`):

```sh
xvfb-run -a uv run python tests/golden/capture_golden.py
```

The script rewrites every fixture in `MANIFEST`.
For a new rollout, add it to `MANIFEST` in `tests/golden/rollouts.py`, capture, and commit the new `.npz` together with its test.

## Agent instructions (Ruler)

The instructions for coding agents have one source: the `.ruler/` directory.

- `.ruler/AGENTS.md` is the source of `AGENTS.md`, `CLAUDE.md` and `.github/copilot-instructions.md`.
- `.ruler/skills/` is the source of the per-agent skill directories (`.claude/skills/`, `.agents/skills/`, `.cursor/skills/`, `.gemini/skills/`, `.github/skills/`).

Do not edit the generated copies: the next run overwrites them.
Edit the source, then regenerate:

```sh
make ruler
```

This runs a pinned version of [Ruler](https://github.com/intellectronica/ruler) through `npx`, so it needs Node.js.
The generated files are committed, so that contributors without Ruler still get the rules.
Commit the source and the regenerated output together.

### The pattern library and `/fanout-gardener`

In a repository where agents write much of the code, a new pattern is copied by the next agent that reads nearby code.
The `fanout-gardener` skill (`.ruler/skills/fanout-gardener/`) finds new patterns while they are still few.
It drives `make format` to green, counts every new code shape against the rest of the repository and the north-star files, has reviewers judge the rare ones against the pattern library, and reverts confirmed drift.

Run `/fanout-gardener` in an agent session after a burst of agent-written code, before you merge a branch, or as a periodic sweep.
The pattern library that it checks against is the same `patterns.md` that the design contract above points to; `/fanout-gardener --survey` refreshes it.

## Building the docs

The documentation source is in `docs_source/` (Sphinx, MyST markdown, the pydata theme).
GitHub Pages serves the built HTML from the `gh-pages` branch, one folder for each version: `stable/`, one folder for each release, and `dev/`.

The prose is written in Simplified Technical English with a controlled vocabulary.
Read [`docs_source/STYLE.md`](docs_source/STYLE.md) before you write.

To check a change, run the three gates that CI runs:

```sh
make -C docs_source check
```

1. `tools/docs_style_check.py` checks the prose against `STYLE.md`: sentence length, unapproved words, contractions.
2. `tools/docs_run_snippets.py` runs every Python snippet in `docs_source/`, `readme.md` and `MIGRATION.md`, headless. The snippets of one page run in order as one script. A snippet opts out only with a `# doc: no-run: <reason>` comment.
3. `sphinx-build -W` builds the HTML into `docs_source/build/html`, with warnings as errors.

Field tables, observation and action spaces, info keys, the presets table and the glossary are generated from the live code by `docs_source/_ext/pyflyt_docs.py`; do not write them by hand.
`tools/docs_render_clips.py` renders the clips and poster images from the real presets and envs (needs `ffmpeg`).

Nobody publishes by hand. The `deploy` job of `.github/workflows/docs.yml` builds the docs and runs `tools/docs_site.py` on the `gh-pages` branch:
a push to `v2` updates `dev/`; a published release adds the folder of its version (tag `v2.0.0a1` -> `2.0.0a1/`), and a release that is not a pre-release also replaces `stable/`.
`PYFLYT_DOCS_VERSION` gives the version of a build (`dev` by default); `dev` and pre-release builds show a banner that links to `stable/`.
`docs_source/build_docs.sh` builds a local preview of the versioned site into `docs_source/build/site/PyFlyt/`.

## Changelog

Add an entry to [`CHANGELOG.md`](CHANGELOG.md) under the unreleased version for every change that a user can notice.
If the change breaks an API, also add a row to [`MIGRATION.md`](MIGRATION.md).
