You are surveying one area of the PyFlyt repo at <repo root> to find its REPEATABLE PATTERNS. Read-only: do not edit any repo file, and do not run the tests.

Why: /fanout-gardener catches code-pattern drift (new or hacky ways of doing a job the repo already does another way) before agents copy it. It needs a catalogue of "for job X, this repo does Y" with real counts. The north-star files are described in .ruler/skills/fanout-gardener/reference/north_star.md and the current catalogue, with the rulings, is .ruler/skills/fanout-gardener/reference/patterns.md — read both first. A repo-wide fingerprint census (`measure_drift.py --census PyFlyt tests tools examples`) is at <scratchpad>/census.txt (columns: files, sites, class, fingerprint, per-area file counts).

YOUR AREA: <area>

The seven areas (one agent each):
1. base — PyFlyt/base/ + tests/test_base.py + tests/test_randomize.py (config kernel, variants, hashing, types, randomization)
2. components — PyFlyt/core/components/ + tests/test_components_*.py
3. vehicles — PyFlyt/core/vehicles/ (incl. controllers/, presets.py, camera) + tests/test_vehicles_*.py + tests/test_custom_uav_v2.py
4. sim — PyFlyt/core/simulation.py, PyFlyt/core/wind/, PyFlyt/core/utils/, PyFlyt/core/__init__.py, PyFlyt/__init__.py + tests/test_simulation.py
5. gym — PyFlyt/gymnasium_envs/ + tests/test_gymnasium_envs.py
6. pz — PyFlyt/pettingzoo_envs/ + tests/test_pettingzoo_envs.py
7. tests_tools — tests/ (incl. tests/golden/, conftest.py), tools/, examples/core/, PyFlyt/models/ (layout only)

Survey these four axes inside your area:
A. Packaging work — Config -> instantiate(ctx) -> Instance; variant families and `_registry.py`; `Any*Config` aliases; how a parent composes children (nested configs); template hooks; module-level function libraries; anything else.
B. Packaging data — pydantic BaseModel / `*Spec` / `*Config` (which field types: `PyFlyt.base.types` aliases, pydantic's own, bare builtins?), `Attributes:` docstrings, validators (`model_validator`, `model_post_init`, asserts, instantiate-time checks), context NamedTuples; versus `@dataclass` / TypedDict / `dict[str, Any]` / bare tuples / keyword arguments with mutable defaults.
C. File and package layout — base.py / `_registry.py` / one family member per file; `_x_impl.py` modules; the import layers of `pyproject.toml`; where presets live; where env bases, task envs and handlers live; `__init__` exports; naming of files, classes, methods, constants.
D. Recurring jobs — randomness and seeding, error raising and runtime checks, the PyBullet client and runtime contexts, lifecycle (reset / step / state), step results and info, observation and action spaces, rendering, asset paths, numeric kernels (`jitter`), suppressions, docstrings, and tests (layout, helpers, seeding, golden rollouts and MANIFEST, round-trip and validation tests, parametrization).

For each pattern you find:
- job: one phrase
- dominant_shape: the shape most sites use
- exemplar: the best site as path:line, and exemplar_snippet: those lines quoted
- count_dominant: a COUNT you measured (grep/rg/codegraph — never estimate)
- variants: each other shape for the same job, as {shape, count, locations (path:line list), looks_like, why}. looks_like is one of: legit-alternative (a real reason exists, say it in why) | older-style (a 1.0 port or pre-ruling shape) | workaround (goes around a rule, check, type, or boundary) | unclear
- detect_with: the exact grep or AST rule that finds the dominant shape and each variant

Also list, at the top level:
- naming_conventions: one line each, with counts and outliers
- best_exemplar_files: up to 5 {path, why}
- smells: {path_line, what} — bugs, dead code, copy-paste, and any place the code contradicts a ruling in patterns.md or a claim in north_star.md
- not_read: anything in your area you did not read, and why

Rules: only report patterns with 3+ sites, or a variant / workaround with any sites. At most 25 patterns; most important first. Skip docs/, docs_source/, __pycache__/, tests/golden/data/ and the generated skill copies. Quote, don't paraphrase. Use codegraph (codegraph_search, codegraph_callers, codegraph_files) where useful.

Write your full result as JSON to <scratchpad>/patterns/<slug>.json with keys: area, patterns[], naming_conventions[], best_exemplar_files[], smells[], not_read[]. Then reply with at most 12 lines: the 5 most important findings and the file path.
