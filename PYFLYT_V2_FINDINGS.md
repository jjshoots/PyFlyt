# PyFlyt 2.0 — Findings and Rulings

This file holds the measured results and the owner's rulings for the 2.0 work.
`PYFLYT_V2_PLAN.md` is the pickup document and points here. A result lives in this file
once. When a result is overturned, rewrite it in place with a dated pointer.

Machine for every number below, unless a row says otherwise: macOS arm64 (Apple M-series),
Python 3.12.11, uv 0.13.10, pybullet 3.2.7 built with `CFLAGS="-Dfdopen=fdopen"`.

## 1. Measured results

### 1.1 Test suite

| Result | Value | Date | Commit | Command |
|---|---|---|---|---|
| Full suite | 998 passed, 1 xfailed, 38 s wall (xdist) | 2026-12-10 | `ec5eef6` | `make test` |
| Full suite, with the twelve new envs | 1692 passed, 1 xfailed, 37 s wall | 2026-12-10 | commit after `8616ae0` | `make test` |
| Fast tier | 702 passed, 7.5 s wall (xdist) | 2026-12-10 | tree before `97c373c` | `make test-fast` |
| Lint gate | 16 hooks pass | 2026-12-10 | `ec5eef6` | `make format` |
| Full suite, serial, headless, before any refactor | 60.6 s; 304 passed, 87 failed, 28 deselected | 2026-12-10 | `6518f58` + headless guard | `uv run pytest -q --durations=0` |

The 87 failures in the last row were 52 GUI-guard hits (`check_env` re-made each env in
`human` mode) and 35 golden mismatches (see 1.2). Both causes are fixed.

The one remaining expected failure is
`test_mode_controller_output_cascades_into_its_base_mode` (rocket `base_mode` is checked,
then ignored). The owner left it as is on 2026-12-10.

### 1.2 Golden fixtures across platforms

- Fixtures in `tests/golden/data/*.npz` were captured on Linux x86-64.
- On macOS arm64, 35 of the golden tests differ from the fixtures. Max abs diff
  2.3e-13 (`comp_lifting_surfaces`); most are near 1e-15. Measured 2026-12-10 at
  `6518f58`. Reproduce: `PYFLYT_GOLDEN_EXACT=1 make test-fast` (35 fail).
- On the GitHub `ubuntu-latest` runner (Linux x86-64, pybullet 3.2.7 compiled from source
  by GCC 14), 31 golden tests differ from the fixtures. Max abs diff 9.99e-14, smallest
  1.1e-16. Measured 2026-12-10 at `8616ae0`, CI run 48581348944 (fast tier). This was the
  first time the golden tests ran on CI.
- Conclusion: the fixtures match bitwise only on the toolchain that captured them. The
  earlier policy "bitwise on Linux x86-64, CI enforces it" (2026-12-10 morning) is
  superseded.
- Policy now in `tests/golden/__init__.py`: `rtol = atol = 1e-11` on every platform;
  `PYFLYT_GOLDEN_EXACT=1` forces bitwise (on macOS: 35 fail, 3 pass). No fixture was
  recaptured. Architect's choice, 2026-12-10; the owner can overrule it.

### 1.3 Type checking

- Before this work, the pyright pre-commit hook ran outside the project environment with
  `reportMissingImports = "none"`. It resolved no dependencies and reported 0 errors.
- Run inside the environment (`uv run pyright`, 1.1.403, basic mode) at `6518f58`: 52
  errors, all real, all fixed.
- Now: `standard` for the project, `strict` for `PyFlyt/base`. `PyFlyt/core` at strict
  gives 85 errors (39 UnknownMemberType, 30 UnknownArgumentType, 9 UnknownVariableType,
  3 ConstantRedefinition, 3 MissingTypeStubs, 1 UnnecessaryIsInstance), caused by numpy
  2.4 stubs under `pythonVersion = 3.10`. Left at `standard`.

### 1.4 Drift census in `PyFlyt/`

Command: `uv run python .ruler/skills/fanout-gardener/scripts/measure_drift.py --census PyFlyt`

| Fingerprint | First census (15:57, mid-migration) | After migration |
|---|---|---|
| `type:dict-str-any` (sites) | 48 | 0 |
| `sig:mutable-default` (sites) | 32 | 0 |
| `env:info-key-write` (sites) | 38 | 0 |
| `type:any-annotation` (sites) | 35 | 3 files (config.py, randomize.py, simulation.py) |
| `type:bare-ndarray` (sites) | 30 (before the PettingZoo step) | 0 |

The ratchet baselines are in `precommit/drift_allowlist.json`; `make drift` prints the
live counts.

### 1.5 Behaviour equivalence of the env refactor

- Gymnasium layer: 73 configurations × 2 seeds × 150 steps, all 8 env ids, max abs diff
  0.0 against the pre-refactor code, apart from the listed deliberate deviations.
- PettingZoo layer: 34 configurations × 2 seeds; 1,833 hover records and 7,554 dogfight
  records match the old logic with the listed deviations applied (max abs diff 0.0).
- Independent review (2026-12-10): rollouts from the tree were bit-identical to
  `6518f58` on macOS.
- **Not reproducible from the repo:** the baseline scripts lived in the session
  scratchpad and are gone. The deviations are recorded in `CHANGELOG.md`.

### 1.6 Simulation speed

Measured 2026-12-10 on the working tree just before `97c373c`.
Command: `uv run python tools/benchmark.py --steps 1000 --repeats 5`
(add `--json PATH` to save, `--compare PATH` to compare, `--profile` to profile a row).

| Row | Steps/s | × realtime |
|---|---|---|
| aviary/quadx x1 | 11,537 | 96.1 |
| aviary/quadx x16 | 792 | 6.6 |
| vehicle/multirotor (quadx_cf2x) | 11,361 | 94.7 |
| vehicle/quadplane | 7,882 | 65.7 |
| vehicle/airship | 11,828 | 98.6 |
| vehicle/fixedwing | 11,586 | 96.5 |
| vehicle/rocket | 7,390 | 61.6 |
| gym/QuadX-Hover | 2,149 | 53.7 |
| pz/MAQuadX-Hover | 756 | 18.9 |

Profiler observations (one row each, not a study): cost is linear in the vehicle count
(16 quadrotors are 14.6× slower than 1) because the per-vehicle update is Python; an env
reset reloads the URDF (about 6 ms, about 25 % of the Gymnasium row under random
actions); one agent step is 6 to 8 Python physics iterations.

### 1.7 Documentation

- Style check: 58 files, 3,204 sentences, 0 errors (2026-12-10).
  Command: `uv run python tools/docs_style_check.py`.
- Snippets: 150 blocks, 139 run, 0 failed, 11 opted out (1.0 code in the migration
  guide). Command: `uv run python tools/docs_run_snippets.py`.
- Sphinx: builds with `-W`. Command in section 3 of the plan's reproduction map.
- Overflow: 58 pages × 2 widths, 0 offending views. The check runs in an open browser
  tab; see `tools/docs_overflow_check.py`.
- Old site assets: three GIFs of 36 to 55 MB; the new clips are 43 to 361 KB each.

### 1.8 The twelve unverified environments

Built 2026-12-10 in `8616ae0` (plus drift fixes in the next commit). Suite after the
build: `make test` 1692 passed, 1 xfailed; `make test-fast` 1381 passed in 8.5 s; `make
format` 16 hooks pass; Sphinx `-W` build succeeds; `tools/docs_unverified_check.py`: 12
unverified environments, 0 errors.

"Scripted" is a hand-written controller, run by the env's builder on the final env with
the default config. It is not a trained policy; no environment has one. Each env's own
test file re-runs a small sample of these (`tests/test_<key>.py`).

| Environment | Scripted result | Baseline |
|---|---|---|
| `PyFlyt/Quadplane-Transition-v0` | full mission 2/10; wing-borne 10/10; both waypoints 6/10 | untuned controller |
| `PyFlyt/Multirotor-Waypoints-v0` | 27/30 (6 seeds x 5 frames) | random: 0 waypoints, 20/20 fail |
| `PyFlyt/Airship-Station-Keeping-v0` | 10/10 full length, 48-58 s of 60 on station | zero and random actions fail 10/10 |
| `PyFlyt/Rocket-Landing-Wind-v0` | 0/10 in the default wind (7-46 m off the pad); 10/10 in still air | no scripted solution exists |
| `PyFlyt/Multirotor-Rotor-Fault-v0` | 20/20 survive with the fault flags | fault-blind 0/20; stock controller 0/20 |
| `PyFlyt/Fixedwing-Thermal-Soaring-v0` | naive circle 7/100; +76 m in 120 s over a known thermal | straight glide 0/100 |
| `PyFlyt/QuadX-Platform-Landing-v0` | 100/100 | random 0/100 |
| `PyFlyt/QuadX-Obstacle-Avoidance-v0` | 100/100 (reads pillar positions, not the depth image) | no avoidance 49/100 |
| `ma_quadx_formation_v0` | 5/5, slot error <= 0.03 m | random return -132 to -141 |
| `ma_quadx_slung_load_v0` | 100/100 | random 1/100 |
| `ma_quadx_pursuit_evasion_v0` | hovering evader caught 20/20; circling evader vs 2 pursuers: caught 5, escapes 8, failure 7 | - |
| `ma_relay_scout_v0` | 18/20 complete, 0 failures | random scores 0 targets |

Drift review (`/fanout-gardener`, 6 Opus reviewers, 4 refuters, base `ec5eef6`): 14
findings, 1 refuted, 13 survived (6 revert, 7 promote). Five reverts applied (rotor-fault
helper in `motors.py`; preset order in `presets.py`; platform handler built once;
relay-scout auxiliary size derived; formation contact latch). One revert not applied (the
waypoint `compute_state` duplicate: its fix edits the exemplar). The seven promotes are in
`PYFLYT_V2_PLAN.md`, Open decisions. Lens ledger: hack 0 findings; foreign 1 (survived);
structure 13 (12 survived).

Bug found by the review and fixed: `ma_quadx_formation_v0` read contacts once per agent
step, so a contact in an earlier control step was missed (probe: an injected contact gave
`collision False`, reward -0.004). Regression test:
`test_contact_in_an_early_control_step_is_a_failure`.

Bug fixed during integration: fixed-wing flight mode -1 had the wrong action width.

Follow-up on 2026-12-11 (owner: fix the three "Your call" items). `make test` 1714
passed, 1 xfailed; `make format` 16 hooks pass.

- **Truncation.** Measured with `max_duration_seconds=0.2` (`max_steps` 8), zero actions:
  `QuadXHoverEnv` and `MAQuadXHoverEnv` truncated on step 10 before and on step 8 after.
  Cause: `step_count > max_steps` was checked against the previous step's count. Test:
  `test_episode_truncates_on_the_max_steps_th_step` (16 Gymnasium and 6 PettingZoo envs).
  Env ids were not bumped (ruling 7). The golden fixtures replay the core simulator and do
  not use the step limit.
- **Config split (PettingZoo).** Of 22 env configs: 17 identical in fields, hash and
  JSON; pursuit-evasion lost `start_pos` / `start_orn`; relay-scout, MA hover, formation
  and slung-load keep fields and hash but their JSON key order changed. Seeded rollouts
  bit-identical before and after for QuadX waypoints, multirotor waypoints,
  pursuit-evasion and relay-scout.
- **Vehicle pool (R19, owner ruling 2026-12-11).** `BaseEnvConfig.vehicle_pool` replaces
  `drone_config` and `randomizer` (and `frames` on the multirotor waypoints config): a
  non-empty sequence of vehicle configs and/or `Randomizer`s; one entry per episode, no
  generator draw for a one-entry pool. It closes Open 11 and the last R18 site (commit
  `479ac6c`). Equivalence, measured before and after: 144 cases over all 22 registered
  envs (default config and a randomizer variant; multirotor waypoints with each frame
  forced and with drawn frames; 3 seeds x 100 steps; obs, reward, flags, info compared
  bitwise): 0 differ. Script:
  `/private/tmp/claude-501/s/325235656535/scratchpad/pool/equiv.py` (scratchpad; gone at
  reboot). Every env config hash changed (field rename). Suite after: `make test` 1780
  passed, 1 xfailed; `make test-fast` 1453 passed in 10.5 s.

### 1.9 CI on GitHub

| Push | Commit | Result |
|---|---|---|
| 1 | `ec5eef6` | all 4 workflows failed at the pybullet 3.2.7 source build (GCC 14, `incompatible-pointer-types`) |
| 2 | `8616ae0` | build-publish pass; docs pass; lint fail (2 ruff errors in new test files that were untracked when the local gate ran); tests fail (31 golden mismatches, 1.2; 1349 passed) |
| 3 | `d608dc6` | lint, docs, build-publish and the fast tier pass; the full suite fails on Python 3.11-3.13 with 2 of 1737 tests (`test_check_env` in two new files asked for the render-mode check on an env with no spec; only under `--gui`) |
| 4 | `a6b6208` | lint, docs, build-publish, fast tier and the full suite on Python 3.10, 3.11, 3.12, 3.13 pass (run 48586242232, twice) |
| 5 | `abceb77` | every job passes, macOS included: lint, docs, build-publish, fast tier, full suite on Linux Python 3.10-3.13 and on macOS arm64 Python 3.12 (run 48617236233, 2026-12-11) |

macOS: on push 4 and one re-run GitHub assigned no macOS arm64 runner (capacity), so the
job was cancelled before any step. On push 5 it ran and passed; that is the first macOS
CI result. `continue-on-error` was then removed from the macOS job.

### 1.10 Alpha release 2.0.0a1

- Released 2026-12-11 from `97e40d3` (every CI job green, macOS included): GitHub
  pre-release `v2.0.0a1` (not "latest"), which ran `build-publish` (run 48688578539) and
  uploaded `pyflyt-2.0.0a1-py3-none-any.whl` and `pyflyt-2.0.0a1.tar.gz` to PyPI
  (https://pypi.org/project/PyFlyt/2.0.0a1/; `pypi.org/pypi/PyFlyt/2.0.0a1/json` returns
  200).
- Stable users: in a clean environment `uv pip install --dry-run pyflyt` resolves to
  0.29.0 (measured after the upload).
- The release build installed the same wheel in a clean environment on the CI runner and
  imported it (the `build-wheels` job).
- **Not verified: installing the alpha from PyPI on the owner's machine.** For at least
  20 minutes after the upload, the PyPI simple index as seen from this machine did not
  list 2.0.0a1 reliably (the JSON index never; the HTML index once, then not), so uv
  reported "no version of pyflyt==2.0.0a1". Cause not determined: either PyPI index
  caching, or Aikido Device Protection on this machine hiding a very new version
  (`aikidoctl events` and `aikidoctl request` showed nothing). Check later:
  `uv pip install --dry-run --no-deps "pyflyt==2.0.0a1"` in a clean environment, or from
  a machine without the device protection.
- Unrelated, seen on the way: GitHub lists a release `0.30.0` (2026-12-10) as latest, but
  PyPI's newest stable version is 0.29.0.

### 1.11 Versioned documentation site

- Built 2026-12-11. Branch `gh-pages` (first commit `43f0085`, 780 files, 51 MB) holds:
  `stable/` (the 1.0 site, copied from `master:docs/`; four absolute links rewritten to
  relative), `2.0.0a1/`, `dev/`, a root redirect to `stable/`, `switcher.json`, and 32
  redirect stubs at the old 1.0 page paths (`legacy_redirects.json`).
- Checked on localhost under the `/PyFlyt/` prefix: the root, the three version folders,
  `switcher.json`, every switcher URL and three old deep links return 200.
- CI (`docs.yml`, deploy job): a push to `v2` publishes `dev/`; a published release
  publishes `<version>/`; only a final release replaces `stable/` (the old stable site is
  kept in its own folder). Tool: `tools/docs_site.py`; tests: `tests/test_docs_site.py`.
- `docs/` (built 1.0 HTML) is removed from `v2`. `master` is unchanged.
- **Not live.** GitHub Pages still serves `master:/docs`. The owner switches the Pages
  source to the `gh-pages` branch (root) in the repository settings. The deploy job has
  not run on GitHub before this push.

### 1.12 Drift rulings R20-R22 (2026-12-11)

- R20 (isolation), R21 (pure config hooks), R22 (default shapes) applied in the commit
  before the `2.0.0a2` version bump. Equivalence, 3 seeds x 100 steps for every registered
  env, before and after: only obstacle avoidance differs (its goal draw moved; scripted
  oracle 5 of 5 before and after). Every default config hash is unchanged; the registered
  rocket-wind config has the hash of the deleted class's default. Suite: `make test` 1818
  passed, 1 xfailed; `make test-fast` 1474 passed in 13.3 s.
- Guards: `tests/test_env_isolation.py` (flags both old sites when run against the
  previous commit); `test_config_hooks_write_no_task_state` for 16 Gymnasium and 6
  PettingZoo envs.
- Known limits found on the way, fixed 2026-12-11 in the commit after `ce071e0`:
  `gymnasium.make(id, config=None)` on `PyFlyt/Rocket-Landing-Wind-v0` replaced the
  registered wind config with the still-air default (fixed 2026-12-11 in the commit after
  `ce071e0`: an entry point builds the id's default when `config` is `None`); a config that
  holds a parametrized `Randomizer[...]` could not be pickled with plain `pickle`, and
  `spec.to_json()` failed for that id (fixed 2026-12-11 in the commit after `ce071e0`:
  `FrozenModel.__reduce__`, and the registration holds no config).

### 1.13 Alpha release 2.0.0a2 and the docs deploy

- Released 2026-12-11 from `806b0af` (every CI job green, macOS included): GitHub
  pre-release `v2.0.0a2`; `build-publish` run 48713713270 uploaded to PyPI
  (`pypi.org/pypi/PyFlyt/2.0.0a2/json` returns 200); `docs` run 48713713215 published the
  docs folder.
- Docs deploy, first real pushes: `gh-pages` gained `bc77fe3` "publish dev from 806b0af"
  (push trigger) and `80a23ec` "publish 2.0.0a2 from 806b0af" (release trigger).
- Live site after the owner switched the Pages source to `gh-pages`: `/PyFlyt/`,
  `stable/`, `2.0.0a1/`, `2.0.0a2/`, `dev/` return 200; the root redirects to `stable/`;
  old 1.0 links forward; the switcher lists `0.x (stable)`, `2.0.0a2`, `2.0.0a1`, `dev`.
  Checked by HTTP status and markup, not by eye.
- Still not verified: installing an alpha from PyPI on the owner's machine (1.10).

### 1.14 Alpha release 2.0.0a3

- Released 2026-12-11 from `c623e81` (every CI job green, macOS included): GitHub
  pre-release `v2.0.0a3`; the `build-publish` release run succeeded and
  `pypi.org/pypi/PyFlyt/2.0.0a3/json` returns 200.
- Content (commit `49ce4a6`): every config pickles (sweep: 47 configs x protocols 2-5,
  same value, hash and concrete classes; tampered payloads raise; a spawn
  `AsyncVectorEnv` runs); a variant id takes `config=None` as its own default;
  `spec.to_json()` works for every id. Seeded rollouts of all 22 envs bit-identical; 56
  default hashes unchanged. `make test` 1901 passed, 1 xfailed.
- Docs folder `2.0.0a3/`: the release-triggered deploy was still running when this was
  written. Check: `curl -s -o /dev/null -w "%{http_code}\n"
  https://taijunjet.com/PyFlyt/2.0.0a3/`.
- The device-protection symptom of 1.10 still held about three hours after `2.0.0a1`:
  uv on the owner's machine listed nothing newer than 0.29.0.

## 2. Hypotheses

| Hypothesis | Verdict | Evidence |
|---|---|---|
| The test suite is slow on this machine | REFUTED | 60.6 s serial once headless. The delay was pybullet GUI windows. |
| The golden failure on macOS is a regression | REFUTED | Float noise, max 2.3e-13 (1.2). |
| The refactor changed simulation behaviour | REFUTED for macOS | 1.5. On Linux CI the fixtures differ by at most 9.99e-14 (1.2), which is toolchain noise of the same size as macOS, not a logic change. Not proved bitwise on the capture machine. |
| `PyFlyt/core` can be pyright-strict cheaply | REFUTED | 85 errors; about 11 ignores plus about 45 rewrites (1.3). |
| CI workflows work on GitHub | CONFIRMED | First run failed at the pybullet build; fixed in `0c7d3e3`. Green on every job, macOS included, from `abceb77` on (1.9). |
| The fixtures are bitwise on any Linux x86-64 | REFUTED | 31 tests differ on the CI runner (1.2). |

## 3. Owner rulings (2026-12-10)

Each ruling closes a question. Do not raise it again without new evidence.

1. **Roles.** The main session plans and orchestrates. Subagents implement.
2. **Subagent models.** Opus or Sonnet by complexity. Fable only for extremely complex
   work. Always set the model explicitly.
3. **Tests run headless.** No pybullet GUI window opens in a test run. `--gui` is the
   opt-in. Linux uses Xvfb through the make targets.
4. **A fast test tier exists behind a flag** (`--fast`, `make test-fast`).
5. **Design rulings R1 to R17** in
   `.ruler/skills/fanout-gardener/reference/patterns.md` are confirmed.
6. **Behaviour bugs.** Eleven of twelve confirmed env bugs are fixed. The rocket
   `base_mode` issue is left as is.
7. **Env versions were bumped once** for those fixes (every Gymnasium id by one;
   PettingZoo envs are `ma_quadx_hover_v3` and `ma_fixedwing_team_dogfight_v3`). They are
   unreleased, so later fixes do not bump them again.
8. **Action bounds are finite.** Positions use `flight_dome_size`; velocities use
   `max_setpoint_velocity`.
9. **A failure ends the step at exactly the failure penalty**, one rule for every env.
10. **Docs use ASD-STE100** with a controlled vocabulary. "episode" is the term for an
    environment run. Animations are a nice-to-have.
11. **Commit only on request. Do not push without a request.**
12. **New environments (next phase).** Build all twelve proposed envs, one agent each:
    architect first, then implement, then run `/fanout-gardener`. They ship as
    **unverified** envs (no trained policy confirms the task), and each has a docs page
    that carries an "unverified" tag.

Rulings the main session made that the owner has **not** confirmed are in the plan under
"Open decisions".
13. **`v2` is pushed** (2026-12-10, owner request). A later push still needs a request.
14. **The two reward changes are accepted**: ball-in-cup self-collision −500 to −100; a
    rocket crash from no penalty to −100. They follow from ruling 9.
15. **`CameraConfig.resolution` stays (height, width)** (owner delegated the choice to the
    architect, 2026-12-10). Reason: it is the shape of the image array that the camera
    returns, and a flip would change rendering for every user with no gain.
16. **Standing permission to commit and push on `v2`** (owner, 2026-12-10: "free reign to
    commit and push as you see fit"). It does not cover force-pushes, `master`, releases
    or repository settings (architect's reading).
17. **R18: an env config does not inherit a field it forbids** (owner, 2026-12-11).
    Applied to the PettingZoo configs; one Gymnasium site remains and needs a ruling.
18. **Truncation is fixed now, with no env version bump** (owner, 2026-12-11).
19. **R19: the env config root has one vehicle slot, `vehicle_pool`** (owner, 2026-12-11:
    "Put vehicle pool slot on root config"). Architect's choices within it: no coercion of
    a bare config; QuadX Gymnasium envs pad over a mixed pool, other families and
    PettingZoo require equal sizes; `frame_index` stays a waypoint-only info key; no
    aliases.
20. **Publish 2.0 as an alpha** (owner, 2026-12-11): version `2.0.0a1`, a GitHub
    pre-release from `v2`, which uploads to PyPI; stable users stay on 0.29.0. Do it once
    the vehicle pool has landed and nothing is in flight.
21. **Versioned docs on `gh-pages`** (owner, 2026-12-11): one folder per release, `dev/`
    for `v2`, the 1.0 site stays `stable/` until 2.0.0 final, alpha docs carry a
    pre-release banner. The owner switches the Pages source himself.
22. **R20, R21, R22** (owner, 2026-12-11): environments are isolated from other
    environments; config hooks write no task state; one shape for non-trivial defaults.
    "Record this design": they are in `patterns.md`.
23. **Cut `2.0.0a2` once those fixes are done** (owner, 2026-12-11).
24. **Fix the two known limits of `2.0.0a2`, then cut a release** (owner, 2026-12-11):
    `config=None` on a variant id, and pickling a config that holds a `Randomizer`.
    Released as `2.0.0a3`. Measured: pickle sweep over 47 configs x protocols 2-5; seeded
    rollouts of all 22 envs bit-identical; 56 default hashes unchanged; `make test` 1901
    passed, 1 xfailed.
25. **Cold-reader review of the released alpha** (owner, 2026-12-11): run
    `/jet-skills:fanout-minimal-context-review` over the repo; reviewers get a scratch
    directory outside the repository and use the package; no GUI. Report-only.

## 1.15 Alpha 2.0.0a4 and the reviews before it (2026-12-11)

`2.0.0a4` was cut at the owner's request after these changes since `2.0.0a3` (commits `fe1ae0f` to the release commit on `v2`):

- **Package names (owner ruling):** `PyFlyt.gym_envs` -> `PyFlyt.gymnasium_envs`, `PyFlyt.pz_envs` -> `PyFlyt.pettingzoo_envs`, shared parts in the new `PyFlyt.env_base`; the two env packages are independent siblings. Measured: 26 default config hashes, 31 variant strings and 24 presets equal before and after (`848bc46`).
- **Hover-thrust feedforward (owner ruling, golden recapture approved):** QuadX-Hover in mode 7 at z = 1, lowest z 0.884 -> 0.9996 (CF2X) and 0.818 -> 0.9987 (HEX_X); every fixture recaptured on one machine (macOS arm64), 15 changed by design (`72a46ed`).
- **Three rounds of cold-reader review** (5 fresh readers each; rounds 1 and 2 on fetched text, round 3 on rendered screenshots) and one **design review of the docs surface** (12 reviewers, 5 refuters; of 18 serious findings refuted, 12 survived). Every say-back matched the intended takeaway in all three rounds. The tally with every finding and verdict was in the session scratchpad (volatile); the fixes are commits `fe1ae0f`, `0fc0a6b`, `15532fa`, `005035c`, `6e26813`.
- **Docs render check:** `tools/docs_overflow_check.py` in a browser, 72 pages at 390 px and 1440 px: 0 findings at `6e26813`. The check is not run in CI.
- **Owner ruling, repeated:** the wording "unverified environment / no trained policy" is not to be changed and no evidence is to be added for the other environments. Cold readers flagged the missing evidence in all three rounds.
- **Not done:** README poster images are from the controller before the feedforward; the published `2.0.0a1` to `2.0.0a3` docs folders keep their old banner.
