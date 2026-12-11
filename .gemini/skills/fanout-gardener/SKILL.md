---
name: fanout-gardener
description: Stop code-pattern drift before it spreads — drive `make format` to green, then census every new shape in the target against the rest of the repo (deterministic AST fingerprints, repo and north-star counts, first-seen dates), have three lens-pure Opus reviewers (hack, structure, foreign) judge each rare or workaround pattern against the north-star files (the `randomize` kernel family, the `boosters` component, the `airship` vehicle, the QuadX waypoints gym env, the common PettingZoo base, the quadplane test file), refute every finding, auto-revert the confirmed drift, and leave promote/allow calls and new mechanical checks for the owner. Use after a burst of AI-written code, before merging a branch, or as a periodic sweep.
---

Arguments: `[diff|branch|<path>|--since <ref>] [--all] [--report-only] [--no-lint]`, or `--survey` to refresh the pattern catalogue.

# fanout-gardener

In a repo written mostly by agents, a new pattern gets copied by the next agent
that reads nearby code. The gardener's job is to find new patterns **while they
are still few**, and either remove them or make them the rule on purpose.

It has one question: **is this new and different from how the repo already does
it?** Whether the design is good, or correct, is another review's question.

## Tenets

1. **The repo decides what normal is.** "Consistent" means matching the
   north-star files (`reference/north_star.md`) and the job-by-job catalogue
   (`reference/patterns.md`), with counts. Never the reviewer's taste.
2. **Count with tools; judge with agents.** `scripts/measure_drift.py` counts
   every fingerprint across `PyFlyt/`, `tests/`, `tools/` and `examples/`, and
   in the north star. Agents quote those counts and never re-count.
3. **No canonical shape, no drift.** If the repo has no existing way to do the
   job, the new code is a new capability, not drift. Drop it.
4. **Rank by spread, not by ugliness.** Young and copied beats old and alone
   (`reference/severity.md`, Spread).
5. **Lint and drift are two jobs.** Lint: the tools decide, the gardener fixes.
   Drift: agents judge, a refuter attacks, then the gardener fixes.
6. **Suppressions are evidence.** Every new `noqa`, `type: ignore`, rule-less
   `pyright: ignore`, private reach-in, or `getattr` fallback marks a spot
   where code went around a rule.
7. **Three verdicts.** `revert` (auto-fixed), `promote` (the new way is better —
   owner decides), `allow` (a real exception — recorded in
   `reference/allowed.yaml` so it is not flagged again). A shape listed under
   **Open** in `patterns.md` is never reverted; it is reported until the owner
   rules or the migration lands. An open shape on **new lines** is still drift.
8. **Close the loop with a check.** Fixing code fixes today. A mechanical check
   stops the next agent. Every confirmed drift class ends with a proposed check.
9. **Strictness follows the tier** (`severity.md`). `PyFlyt/` and
   `examples/core/custom_uavs/`: everything. `tests/`: `patterns.md` §7.
   `tools/` and example scripts: only what spreads across files.

---

## Lifecycle

### 1. Resolve the target

Default: files changed on this branch plus the working tree, against `master`
(`--diff master` for the census). `--since <ref>` narrows to changes after a
ref. `<path>` reviews files whole. `--all` sweeps `PyFlyt/`, `tests/`, `tools/`
and `examples/` whole and needs explicit opt-in (up to 21 review agents).

Drop `docs/`, `docs_source/`, `tests/golden/data/`, `PyFlyt/models/` and the
generated skill copies (`.agents/`, `.claude/`, `.cursor/`, `.gemini/`,
`.github/skills/`). Say what was dropped.

Chunk the rest **by package**, merging small neighbours down to at most 4
groups for a diff: `PyFlyt/base`, `PyFlyt/core/components`,
`PyFlyt/core/vehicles`, `PyFlyt/core` (rest: simulation, wind, utils),
`PyFlyt/env_base`, `PyFlyt/gymnasium_envs`, `PyFlyt/pettingzoo_envs`, `tests` +
`tools` + `examples`.

### 2. Lint — `make format` to green

Skip with `--no-lint`. `make format` runs the full pre-commit gate (ruff lint
and format, codespell, pyright, import-linter, the drift ratchet). Loop at most 5 rounds: run it, hand the
remaining errors to one Opus fixer per chunk, run it again. Hard rules for the
fixer: the gate's control files are read-only (`.pre-commit-config.yaml`,
`pyproject.toml`, `Makefile`, `.github/`); no suppression comments; no
behaviour change; never recapture a golden fixture. Report
`lint: clean after N rounds` or `lint: STUCK` with the survivors.

Lint runs first so the census measures the code that will be kept.

### 3. Measure — no agents

```bash
uv run python .ruler/skills/fanout-gardener/scripts/measure_drift.py --age --diff master <files>
```

`measure_drift.py` prints:

- `SHAPE` — per file: configs, specs, instances, inline models, non-pydantic
  data classes, loose public functions, validators, presets.
- `HACK` — drift and convention fingerprints (`suppress:`, `type:`, `sig:`,
  `shape:`, `stmt:`, `call:`, `import:`, `rng:`, `env:`, `test:`, `except:` —
  each one maps to a row in `patterns.md`), always printed with `repo=` (other
  files using it), `ns=` (north-star files using it), `first=` (date it entered
  the repo), and up to five `copies:`.
- `RARE` — framework-level imports, decorators, bases and rule-scoped
  `pyright: ignore` comments that 2 or fewer other files use.
- `DUP` — a function body (3+ statements) identical to one elsewhere in the repo.
- `ALLOWED` — sites matched by `reference/allowed.yaml`.

A tool failure (`PARSE-ERROR`, a crash) is a pre-pass failure, never a finding.
Run `--self-check` after editing a check. If the census prints nothing for a
chunk, that chunk gets no reviewers.

### 4. Review — fanout

One agent per (lens × chunk that has census lines for that lens). All Opus,
`subagent_type: general-purpose`.

| lens | prompt | gets |
|---|---|---|
| hack | `reviewers/1_hack.md` | `HACK` lines for `suppress:`, `type:`, `sig:`, `stmt:`, `call:`, `except:`, `rng:`, `import:private-symbol`, `import:pydantic-constrained`, and the bypass `shape:`s (`dunder-getattr`, `hook-raises-notimplemented`, `class-dict-registry`, `hand-discriminated-union`) |
| structure | `reviewers/2_structure.md` | `SHAPE` lines + every other `shape:*` line + `env:*` + `test:*` |
| foreign | `reviewers/3_foreign.md` | `RARE` lines, `DUP` lines, + the `pyproject.toml` diff |

Give each agent its prompt file verbatim, plus `reference/north_star.md`,
`reference/patterns.md`, `reference/severity.md`, its census lines verbatim,
and its chunk. Nothing else. Check each return parses and has the schema
fields; re-run any agent that does not.

**Confirm with the user before launching more than 10 agents**; state the count.

### 5. Refute — fanout

One Opus agent per `revert` or `promote` finding, `verify/refute.md` verbatim,
plus the exact step-3 `measure_drift.py` command line that produced the
finding's census line (same flags, same `--diff` ref, same file list), verbatim.
The refuter re-runs that command, not a single-file variant: counts and line
filters depend on the flags and the target set. `allow` findings skip this step.

### 6. Tally — you, no LLM

1. Drop refuted findings. Count by lens and by reason.
2. Apply `verdict_correction` and `fix_correction`.
3. Dedupe on `(file, fingerprint)`. If two lenses report one site, keep the
   lens whose question it answers: suppressions, type erasure and reach-ins →
   hack; Config, `instantiate`, validators, composition, env and test shape →
   structure; libraries, idioms and duplicates → foreign.
4. Rank by spread, then tier, then file (`severity.md`).

### 7. Fix — auto-revert

Skip with `--report-only`. Only `revert` findings are applied.

1. Group the reverts by file so **each file has exactly one owning agent**. One
   Opus agent per group, at most 6 groups. A fixer edits only the files it
   owns. A finding whose fix needs a change in a file outside its group (a
   caller of a renamed symbol, a preset, a golden rollout) is not applied: the
   fixer marks it `needs-caller-change`, names the files, and it goes to
   **Needs you**.
2. **Snapshot first.** The working tree may hold the user's own uncommitted
   work. Copy every owned file of every group (the full set a fixer may touch)
   into `<scratchpad>/gardener_snapshot/<path>` before any fixer starts. Never
   use `git checkout` or `git stash` to undo. Fixer prompt:

   ```
   You are reverting pattern drift in the PyFlyt repo at <repo root>. You own ONLY these files:
   <files>
   Edit no other file. If a finding's fix would need a change outside these files (e.g. a
   caller of a symbol you would rename), do not apply it: report it as `needs-caller-change`
   with the files it would touch.
   Findings (verbatim JSON):
   <findings>
   North-star shapes: .ruler/skills/fanout-gardener/reference/north_star.md
   Pattern catalogue: .ruler/skills/fanout-gardener/reference/patterns.md

   Rules:
   - Apply each finding's `fix`. Copy the cited north-star shape; do not invent a new one.
   - Behaviour must not change. Same inputs, same outputs, same `model_dump()` and config
     `hash` for existing configs (do not rename, retype or re-nest config fields), same
     variant strings (do not rename a config class), same public names unless the finding
     renames them.
   - No suppression comments. Do not touch .pre-commit-config.yaml, pyproject.toml,
     Makefile, .github/, tests/golden/data/, or the generated skill copies.
   - Never recapture a golden fixture. A golden failure means the fix changed physics:
     undo it and report.
   - Verify: uv run pre-commit run --files <changed files>; uv run pytest <matching tests/ files> -q.
   Report: findings applied, findings skipped and why, `needs-caller-change` findings,
   files changed, test result.
   ```

3. Re-run `uv run pre-commit run --files <touched files>`, then `make test-fast`
   (the inner-loop gate, headless). Not `make format`: it runs pre-commit on
   `--all-files` and can rewrite the user's unrelated uncommitted files. When
   every fixer is done, run `make test` (the pre-merge gate, headless) once.
   For any fix that fails, restore its files from the snapshot and mark the
   finding `skipped: <reason>`.
4. Re-run the census on the touched files. Each reverted fingerprint should be
   gone; if it is not, mark the finding `not fixed`.

Nothing is committed. The working tree is left for the user.

### 8. Close the loop

For each confirmed drift class (all findings sharing a fingerprint):

- **Propose a check** that would have caught it at commit time, in the cheapest
  form that works: a fingerprint in `measure_drift.py`, a ruff rule in
  `pyproject.toml`, a pre-commit hook, or one line in `.ruler/AGENTS.md`.
  Write the proposal (file, rule, which fingerprint it blocks); do not add it.
  The gate's config changes only after the owner says yes.
- **`promote` findings**: state the new shape, the sites that already use it, the
  sites that would migrate, and the line the north star would gain.
- **`allow` findings**: draft the `allowed.yaml` entry. Append it after the
  owner agrees.

### 9. Report

- `lint:` result line.
- **Reverted**: per finding, `file:lines — fingerprint — claim`, the north-star
  shape it now matches, and the test result.
- **Needs you**: `promote` and `allow` findings, and `revert` findings marked
  `needs-caller-change` (with the outside files they need), each with the
  decision in one line and the gardener's recommendation; then the proposed
  checks.
- **Ledger**: findings per lens, survived vs refuted and why, skipped fixes and
  why. A lens that keeps 0 of 6 needs its prompt fixed, and that is only
  visible here.
- **Not covered**: chunks with no census lines, lenses not run, findings past
  the 10-per-lens cap, excluded paths.

## `--survey` — refresh the pattern catalogue

`patterns.md` is a snapshot. Refresh it when the census table has moved a lot,
when a new family or vehicle lands, or after the owner rules on an **Open**
item. A small refresh may be run by one agent that reads the code directly, in
place of steps 2 and 3; it says so at the top of `patterns.md`.

1. `uv run python .ruler/skills/fanout-gardener/scripts/measure_drift.py --census PyFlyt tests tools examples > <scratchpad>/census.txt`
   (with no path the census reads committed files only, and misses new files
   that are not committed yet)
2. Use the seven areas listed in `reference/survey_prompt.md` (each area takes
   its own tests).
3. One Opus agent per area, read-only, with `reference/survey_prompt.md` and its
   placeholders filled. Each writes `<scratchpad>/patterns/<slug>.json`.
4. Merge, yourself: where shapes compete, the canonical shape is the one a
   ruling in `patterns.md` names, else the one the north star uses, else the
   one with the most sites; record the loser as legit (with its reason) or
   drift. Where nothing wins, add it to **Open**. Rewrite `patterns.md`, keep
   the Rulings (only the owner changes them), re-pin `north_star.md`, and turn
   each cheap `detect_with` rule into a fingerprint in `measure_drift.py` with
   a `--self-check` snippet. Bugs go in `patterns.md`'s bug list and to the
   owner, never into a revert. State how many jobs mapped to how many rows.
5. Re-run the census on the north-star files. Every `HACK` line they print
   must be a listed blemish or established exception in `north_star.md`.

## Agent budget

| target | agents |
|---|---|
| small diff, 1 chunk | 1–3 review + refute + 1–2 fix |
| branch, 2–4 chunks | up to 12 review + refute + up to 6 fix — **confirm above 10** |
| `--all` | up to 21 review + refute + fix — **explicit opt-in** |
| `--survey` | 7 Opus, read-only |

## Known limits

- **The census matches names, not types.** A class is a config because its name
  ends in `Config` or `Spec` or it sits on `BaseModel` / `FrozenModel`; an
  instance because its `__init__` takes `config`. The structure lens reads the
  code and can catch what slips through (`patterns.md`, Census gaps).
- **`first=` is approximate.** A fingerprint that names source text
  (`import:<module>`, `deco:`, `base:`) is dated by the first commit that adds
  that text; a label fingerprint (`shape:`, `stmt:`, ...) by `git blame` of its
  earliest committed site. `new` means no site is committed yet.
- **The north star has blemishes.** Each tier in `north_star.md` lists its own;
  they are counted (`ns=`), never cited as the model. Change `north_star.md`
  and `NORTH_STAR_GLOBS` together.
- **Open items are behaviours and names, not layers.** The 2.0 migration is
  done; what `patterns.md` lists under Open waits for an owner decision, and
  each behaviour item carries a strict `xfail` test. Counts move: read them from
  `measure_drift.py --census`, not from these pages.
- **Two scripts count.** The pre-commit ratchet `precommit/check_drift.py`
  mirrors ten of the census fingerprints for `PyFlyt/` and checks, on every
  run, that it and `measure_drift.py` fire on the same snippets. Change a
  mirrored fingerprint in both files.
