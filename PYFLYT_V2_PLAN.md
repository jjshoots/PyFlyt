# PyFlyt 2.0 — Migration Plan & Status (Living Document)

> **Status: ACTIVE.** This is the durable source of truth for the 2.0 migration. Keep it
> current: check off items, log decisions in [§9](#9-decision-log), revise scope in
> [§8](#8-scope-cut-order) rather than silently dropping things.
>
> Started 2026-07-19 · Status sections last rewritten **2026-12-10** against the working
> tree.
>
> **Venue: owner decision pending.** The original target was ICRA 2027, whose deadline
> (2026-09-15) has passed. This repository holds no record of a submission. The fallbacks
> recorded when the plan was started were RA-L (rolling) and IROS 2027 (~March). See
> [§7](#7-timeline) and the open decisions in [§9](#9-decision-log).

---

## 0. Current state — resume here

**Why this work exists.** PyFlyt 2.0 turns a UAV experiment into one serializable,
hashable config tree: vehicles, components, controllers, wind, randomization and
environments are all typed, frozen pydantic configs that build their runtime objects with
`instantiate`. The work decides whether that design can carry the whole library (it now
does) and whether it makes new vehicles and tasks cheap to add (the next phase tests
this with twelve new environments). Success is a released 2.0 with green gates on Linux
and macOS, a published 2.0 docs site, and new envs that are built from config with no
new core machinery beyond one small primitive each. Failure is a new env that needs to
break the pattern library to exist.

**Status, 2026-12-10 (evening).** Phase: migration complete; the twelve new environments
(owner ruling 12) are built, integrated, reviewed for drift and pushed. All twelve are
marked unverified.
- Done: `v2` is pushed and level with `origin/v2`. Commits after `origin/v2@6518f58`:
  `97c373c` (2.0 migration), `ec5eef6` (finite QuadX bounds, failure rule), `0c7d3e3`
  (CI: pybullet build flag), `8616ae0` (twelve envs and shared primitives), then the
  drift-review fixes and the golden-comparison change (see `git log`).
- Gates on the last commit, run locally: `make format` 16 hooks pass; `make test` 1780
  passed, 1 xfailed; `make test-fast` 1453 passed in 10.5 s.
- Released: alphas `2.0.0a1` (`97e40d3`) and `2.0.0a2` (`806b0af`) on PyPI and as GitHub
  pre-releases (findings 1.10, 1.13). To cut the next alpha: bump `version` in
  `pyproject.toml`, run `uv lock`, add a line to the `CHANGELOG.md` intro, push, wait for
  green CI, then `gh release create v2.0.0aN --target <sha> --prerelease --latest=false
  --notes-file <notes>`. The release uploads to PyPI and publishes the docs folder. Never
  publish a plain `2.0.0` by accident: it moves every user and replaces `stable/`.
- In flight: nothing. The briefs, rulings and integration notes that drove the build are
  in `/private/tmp/claude-501/s/325235656535/scratchpad/` (`briefs/`, `integration/`,
  `gardener/`); a reboot deletes them and nothing in the repo depends on them.
- CI at `abceb77`: every job passes, macOS included (findings 1.9).
- Immediate next action: the owner rules on the drift findings that remain (Open
  decisions below). No code waits on anything else.

### Reproduction map

All commands run from the repository root. None of them costs money. None is
destructive unless marked.

| Action | Command | Cost / notes |
|---|---|---|
| Build the environment | `CFLAGS="-Dfdopen=fdopen" uv sync` | About 3 min the first time on macOS (pybullet compiles; the flag is required on this SDK). Plain `uv sync` on Linux. Safe to repeat. |
| Lint, format, type-check, layering, drift | `make format` | About 30 s. **Rewrites files** (ruff-format); safe, review with `git diff`. |
| Inner-loop tests | `make test-fast` | About 8 s. Headless. |
| Full tests | `make test` | About 40 s. Headless. Add `PYTEST_ARGS=--gui` only on a machine with a display or Xvfb. |
| Bitwise goldens off Linux | `PYFLYT_GOLDEN_EXACT=1 make test-fast` | 35 failures are expected on macOS (float noise). |
| Recapture goldens | `uv run python tests/golden/capture_golden.py` | **Destructive: overwrites `tests/golden/data/*.npz`.** Run only on Linux x86-64 and only for an intended physics change. Recovery: `git checkout tests/golden/data`. |
| Regenerate agent files | `make ruler` | Needs node (npx). Rewrites `AGENTS.md`, `CLAUDE.md`, `.agents/`, `.claude/skills/`, `.cursor/`, `.gemini/`, `.github/copilot-instructions.md`, `.github/skills/` from `.ruler/`. Edit only `.ruler/`. |
| Drift census | `uv run python .ruler/skills/fanout-gardener/scripts/measure_drift.py --census PyFlyt` | Seconds. Read-only. |
| Speed benchmark | `uv run python tools/benchmark.py --steps 1000 --repeats 5` | About 1 min. Read-only. |
| Docs build (scratch output) | `cd docs_source && uv run --with-requirements requirements.txt sphinx-build -b html -W --keep-going . /tmp/pyflyt_docs` | About 1 min. Instantiates envs headless. |
| Docs checks | `uv run python tools/docs_style_check.py` ; `uv run python tools/docs_run_snippets.py` | Seconds; about 1 min. |
| Re-render docs clips | `uv run python tools/docs_render_clips.py --help` | Minutes. Overwrites `docs_source/_static/clips/` and `readme_assets/posters/`; regenerable. |
| Preview the versioned site | `docs_source/build_docs.sh` | About 1 min. Writes `docs_source/build/site/PyFlyt/` only (ignored). Publishing is the `deploy` job of `docs.yml`, never by hand. |
| Regenerate the JSON example | `uv run python tools/generate_example_experiment.py` | Needed when a preset or config field changes; `tests/test_config_driven.py` fails until it is rerun. |

Paths safe to change freely: anything under the session scratchpad; `build/`,
`.venv/`, `PyFlyt.egg-info/` (ignored, regenerable).

### What rots while unattended

- **Session scratchpad** (gone at reboot): the env baseline scripts, review probes and
  screenshots lived there. Nothing in the repo depends on them.
- **Branch drift.** `master` has commits that `v2` does not (24 at the start of this
  session). Symptom: conflicts at the release merge. Check:
  `git rev-list --left-right --count master...v2`.
- **Upstream drift.** `uv.lock` pins the tested set; Dependabot is configured but has
  never run. numpy stub changes can move pyright results.
- **macOS SDK.** A new SDK can break or fix the pybullet build flag above.

### Resume checklist

1. Read this section, then `PYFLYT_V2_FINDINGS.md` section 3 (owner rulings), then
   `.ruler/skills/fanout-gardener/reference/patterns.md` (the design contract and its
   Open list) and `AGENTS.md`.
2. `git status -sb` — expect `## v2...origin/v2` and a clean tree.
3. `make test-fast` — expect about 1380 passed in under 15 s and no window on screen. If
   the environment is missing, build it first (reproduction map, row 1).
4. `make format` — expect every hook to pass and no file to change.
5. Go to the immediate next action in the status line above.

### Forward plan

The twelve-environment protocol is complete (superseded 2026-12-10 by the results in
`PYFLYT_V2_FINDINGS.md` section 1.8). What a next session can do, in order of value:

1. Take the owner's rulings on the Open decisions below; apply each as a pattern-library
   row (`.ruler/skills/fanout-gardener/reference/patterns.md`, then `make ruler`) and a
   code change where the ruling asks for one.
2. Train a policy on each unverified environment. An environment leaves
   `UNVERIFIED_ENV_IDS` / `UNVERIFIED_ENVS` (and its page drops `pyflyt-unverified`) when
   a trained policy solves it. Start with the ones a scripted controller already solves
   (findings 1.8); `Rocket-Landing-Wind-v0` has no scripted solution and is the most
   likely to need a task change.
3. Docs publish themselves: the `deploy` job of `docs.yml` adds `<version>/` for each release and replaces `stable/` for a final release (2026-12-11).

Model rule for every agent: Opus by default, Sonnet for mechanical work, Fable only for
extremely complex work; always set the model explicitly. `pre-commit run --all-files`
(`make format`) checks tracked files only: `git add -N` new files before the gate.

### Open decisions — waiting on the owner

Drift review, findings that still need a ruling (each is in the code now):

1. *Resolved 2026-12-11 (owner: "Put vehicle pool slot on root config"; ruling R19).*
   The root env config has one vehicle slot, `vehicle_pool`, in place of `drone_config`
   and `randomizer`. `MultirotorWaypointsEnvConfig` uses it (its `frames` is gone), which
   settles the last R18 site and Open 11 of `patterns.md`.
2. *Settled 2026-12-11 (owner: "Environments should be isolated from other environments"; ruling R20).*
   `RocketLandingWindEnvConfig` / `RocketLandingWindEnv` are deleted; the id registers
   `RocketLandingEnv` with a default config. `QuadXWaypointsTaskEnv` moved to
   `quadx_waypoints_base_env.py`; `tests/test_env_isolation.py` guards it.
   Was: **A task config on a task config** (`RocketLandingWindEnvConfig`). Undrift: delete the
   subclass and register the id with a `RocketLandingEnvConfig` that sets the wind
   default; no registration passes a config today, so that is a small new registration
   shape. Recommendation: do it, or accept defaults-only variants as a stated exception.
3. *Settled 2026-12-11 (ruling R21).* The rotor-fault schedule and the obstacle goal
   moved to `reset_task`; the audit also moved the dogfight start velocity into
   `configure_drone`. Was: **Hooks that also write task state** (`sample_drone_config` / `scene_obstacles` set
   `fault_onsets` and the goal; `info.frame_index` moved to `reset_task` with R19). Undrift: move the writes to
   `reset_task`; the obstacle-avoidance goal draw then changes seeded episodes.
   Recommendation: do it.
4. *Settled 2026-12-11 (ruling R22).* `MORPHOLOGY_FRAMES` is a preset; other
   non-trivial defaults are private `_default_<field>()` builders. Hashes unchanged.
   Was: **Three ways to declare an env-config `Randomizer` default.** Undrift: move the
   vehicle pool (`MORPHOLOGY_FRAMES`) to `presets.py`; a private builder for the other
   two; hashes stay the same. Recommendation: do it.
5. *Settled 2026-12-11: rows 4.7 and 1.7 of `patterns.md`.* Was: **`ObstacleSpec` on `AviaryConfig.obstacles`** and **`UnitInterval` in
   `base/types.py`**: not drift; the pattern library needs a row each (4.7, 1.7).

Settled on 2026-12-11 (owner: "the three Your-call items"): the PettingZoo config split
(`MAQuadXFleetEnvConfig`), the waypoint-task base (`QuadXWaypointsTaskEnv`), and the
truncation step (an episode now truncates on exactly the `max_steps`-th step).

Other:

- **Golden comparison.** The architect changed it to `rtol=atol=1e-11` on every platform
  (findings 1.2). Alternative: recapture the fixtures on the CI runner and keep bitwise
  there. Recommendation: keep the tolerance.
- **Rename `PyFlyt/gym_envs`** to match Gymnasium. It is a user-visible import path.
  Recommendation: leave it.
- **Trusted publishing on PyPI** needs owner-side settings. Steps: add a PyPI trusted
  publisher for this repository and `build-publish.yml`; set `id-token: write` on the
  publish job; drop the `password` input; delete the `PYPI_API_TOKEN` secret. Until
  then the token publish stays as it was.
- **Docs deploy from CI.** Settled 2026-12-11: the `gh-pages` branch with one folder
  for each version (`stable/` = newest final release, today the 1.0 site; `<version>/`
  for each release tag; `dev/` = tip of `v2`), a version switcher and a pre-release /
  dev banner. `docs.yml` job `deploy` runs `tools/docs_site.py` on push to `v2` and on
  `release: published`. `docs/` is removed from `v2`. Owner step: push the `gh-pages`
  branch, then switch the Pages source to it.

### Deliberately skipped

- **`PyFlyt/core` at pyright strict.** Not done: 85 errors from numpy stub gaps. The
  consequence is a limitation; core stays at `standard`.
- **Trusted publishing and docs deploy.** Not done: they change things outside the
  repository. The consequence is the two open decisions above.
- **Two cold-reader findings on the docs**: inherited config fields repeat on env pages,
  and the install line is git-only until 2.0 is on PyPI. Follow-up at release.
- **Linux verification.** Done by CI since 2026-12-11 (findings 1.9): the full suite
  passes on Linux for Python 3.10-3.13 and on macOS arm64.

---

## 1. Thesis

PyFlyt 2.0 makes **a UAV experiment a single serializable, hashable config tree**:

```
EnvConfig → AviaryConfig → [DroneConfig, ...] → [component Specs/Configs, controller, mixer, camera]
```

A vehicle is *data*, not code. A hexacopter is a `MultirotorConfig` with six `RotorSpec`s;
a tiltrotor is rotors + gimbals + lifting surfaces in one config. From that follows:

- **Declarative vehicle description → simulator + RL environment, for free.**
- **Domain randomization complete by construction** — configs are the *only* input to
  vehicle construction, so sampling over config fields randomizes everything downstream.
- **Exact reproducibility** — `config.hash` (stable SHA-256 over sorted `model_dump()`)
  identifies an experiment.

No competing simulator (gym-pybullet-drones, Aerial Gym, OmniDrones, RotorPy) has this as
its core abstraction; it amplifies PyFlyt's existing differentiator (heterogeneous vehicles
in one physics world). Breaking changes from 1.0 are **explicitly acceptable**; no compat
shim.

## 2. Architecture map (as built)

Real modules and the key public names, as of the 2026-12-10 working tree. The design
contract that new code is checked against is the pattern library,
`.ruler/skills/fanout-gardener/reference/patterns.md`, with the exemplar files in
`north_star.md` beside it; `AGENTS.md` has the rules in short.

| Layer | Location | Key names |
| --- | --- | --- |
| **Config kernel** | `PyFlyt/base/` | `config.py`: `FrozenModel` (frozen, `extra="forbid"`, `.hash`, `.replace()`), `ClassConfig` (`.instantiate()`, `resolve()`, dispatching `__new__`, `__variant_family__` / `__registry_module__` / `__variant_abstract__`), `ClassInstance`. `auto_variant.py`: `AnyVariant`, `register_auto_variant`, `derive_variant`, `resolve_variant_class`, `ConfigRegistrationError`. `hashing.py`: `hash_basemodel`. `types.py`: `Strict*`, `Positive*` / `NonNegative*`, `Vec2/3/4`, `NonNegativeVec3`, `UnitVec3` (self-normalizing), and the array aliases `FloatArray` / `IntArray` / `BoolArray` / `VectorLike` |
| **Domain randomization** | `PyFlyt/base/randomize.py` | `Randomizer[T]` (dotted-path rules with `*` and integer segments → a sampled, validated config), distribution family `DistributionConfig` → `UniformConfig` / `NormalConfig` / `ScaledConfig` / `ShiftedConfig` / `ChoiceConfig` |
| **Components** (physics elements) | `PyFlyt/core/components/` | `base.py`: `SimulationHandle` (the typed PyBullet subset components act through), `DroneContext`, `ComponentConfig` / `ComponentInstance`. Per module a **Spec**, a plural **Config** and a vectorized **Instance**: `RotorSpec` / `RotorsConfig` / `Motors` (+ opt-in fidelity: `ground_effect`, `rotor_drag_coef`, `battery: BatterySpec`; all default-off), `LiftingSurfaceSpec` / `LiftingSurfacesConfig` / `LiftingSurfaces`, `BoringBodySpec` / `BoringBodiesConfig` / `BoringBodies`, `BoosterSpec` / `BoostersConfig` / `Boosters`, `GimbalSpec` / `GimbalsConfig` / `Gimbals` (a *modulator*), `BuoyancySpec` / `BuoyancyConfig` / `Buoyancy` |
| **Vehicles** | `PyFlyt/core/vehicles/` | `base.py`: `DroneConfig` / `DroneInstance`, `AviaryContext`. `multirotor.py`: `MultirotorConfig` / `Multirotor`, mixer family `MixerConfig` → `SignMixerConfig` / `GeometryMixerConfig` (per-column normalization, mixes about the whole-body CoM). `fixedwing.py`, `rocket.py`, `quadplane.py` (lift rotors + cruise pusher + wing), `airship.py` (buoyant envelope + drag + gimballed thrusters). `camera.py`: `CameraConfig` / `Camera` |
| **Controllers** | `PyFlyt/core/vehicles/controllers/` | `base.py`: `FlightControllerConfig` / `FlightController` (a vehicle's built-in modes) and `ModeControllerConfig` / `ModeController` (a custom mode on top of a built-in one; listed in `DroneConfig.mode_controllers`). `pid.py`: `PIDConfig` / `PID` (jitted kernel in `_pid_impl.py`). `quadx_cascade.py`: `QuadXCascadeConfig` / `QuadXCascade` (modes 0..7 as data; reused by every multirotor frame and the quadplane hover) |
| **Presets** | `PyFlyt/core/vehicles/presets.py` | A builder function and a constant per preset: `QUADX_CF2X`, `FIXEDWING_DEFAULT`, `ACROWING`, `ROCKET_DEFAULT` (1.0 bit-for-bit); `HEX_X` / `OCT_X` / `COAX_X8` / `Y6` geometry-mixed frames; `QUADPLANE_DEFAULT`; `AIRSHIP_DEFAULT`. Frame and airship URDFs are generated by `tools/generate_multirotor_frames.py` and `tools/generate_airship.py` |
| **Simulation** | `PyFlyt/core/simulation.py` | `AviaryConfig` (root of the tree: `drones`, `physics_hz`, `world_scale`, `render`, `wind`), `Aviary` (**owns** `.client`; satisfies `SimulationHandle`; forwards nothing else) |
| **Wind** | `PyFlyt/core/wind/` | `base.py`: `WindFieldConfig` / `WindField` (variant family), `WindFunction`, `WindFieldClass`. `models.py`: `ConstantWindConfig`, `PowerLawWindConfig`, `GustWindConfig` |
| **Env kernel** | `PyFlyt/gym_envs/` | `env_config.py`: `BaseEnvConfig` → `EnvConfig` (single vehicle). `env_payloads.py`: `EnvInfo`, `AircraftEnvInfo`, `ResetOptions`, `parse_reset_options`. `base_env.py`: `PyFlytBaseEnv` (owns `reset` / `step`; hooks). Imported by both env layers |
| **Gym envs** | `PyFlyt/gym_envs/` | Family bases `QuadXBaseEnv` / `FixedwingBaseEnv` / `RocketBaseEnv` with `QuadXEnvConfig` / `FixedwingEnvConfig` / `RocketEnvConfig`; 8 task envs, each with its own `<Env>Config` and `instantiate(render_mode)`; `WaypointHandlerConfig` / `WaypointHandler`; `FlattenWaypointEnv` |
| **PettingZoo envs** | `PyFlyt/pz_envs/` | `ma_base_env.py`: `MAEnvConfig`, `MAPyFlytBaseEnv`. `MAQuadXHoverEnv` and `MAFixedwingDogfightEnv` with their configs; per-agent domain randomization |
| **Tooling** | repo root | `Makefile` (`install`, `format`, `test-fast`, `test`, `ruler`), `.pre-commit-config.yaml` (ruff, codespell, pyright, import-linter, drift ratchet in `precommit/`), `.ruler/` (source of `AGENTS.md` / `CLAUDE.md` and of the `fanout-gardener` skill), `tests/conftest.py` (`--fast`, `--gui`) |
| **Docs** | `docs_source/`, repo root | Sphinx source for 2.0 (getting started, concepts, how-to, environments, reference); `MIGRATION.md`, `CHANGELOG.md`, `CONTRIBUTING.md`. The built HTML is on the `gh-pages` branch (versioned folders, `tools/docs_site.py`), not on `v2` |

**Each configurable thing is a Config/Instance pair.** A config is a frozen pydantic model
(serializable, hashable, the *only* construction input); its `.instantiate(ctx)` returns
the live instance. Polymorphic families auto-register subclasses under a `variant` string
derived from the class name (`MultirotorConfig` → `"multirotor"`); `AnyVariant` fields
resolve `{"variant": ...}` dicts to the right subclass on load. Config fields hold plain
Python (`tuple[float, ...]`); the single `np.array` boxing happens once inside each
instance's `__init__`. Construction invariants are `model_validator(mode="after")`, not
scattered `assert`s.

The real end-to-end API (every line of this block is run by the docs snippets):

```python
import numpy as np

from PyFlyt.base import Randomizer, ScaledConfig
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X, ROCKET_DEFAULT
from PyFlyt.gym_envs import QuadXHoverEnvConfig

# heterogeneous fleet, one hashable config tree
config = AviaryConfig(drones=[
    QUADX_CF2X,
    FIXEDWING_DEFAULT.with_pose(start_pos=(15.0, 0.0, 5.0)),
    ROCKET_DEFAULT.with_pose(start_pos=(-15.0, 0.0, 1.0)),
])
aviary = config.instantiate()      # -> Aviary; config.hash identifies the experiment
aviary.set_mode([7, 0, 0])
aviary.step()
aviary.disconnect()

# domain randomization is sampling the config
randomizer = Randomizer(
    base=QUADX_CF2X,
    rules={"rotors.rotors.*.max_rpm": ScaledConfig(low=0.9, high=1.1)},
)
sampled = randomizer.sample(np.random.default_rng(0))   # a fresh MultirotorConfig

# an env is built from one config; it samples a new vehicle on every reset
env = QuadXHoverEnvConfig(vehicle_pool=(randomizer,)).instantiate()
env.reset(seed=0)
env.close()
```

## 3. Part A — Packaging & tooling (uv) — DONE

- [x] `uv.lock` committed; dev deps in PEP-735 `[dependency-groups]`; `uv sync` / `uv run pytest`.
- [x] `requires-python = ">=3.10"`; CI matrix on uv via `astral-sh/setup-uv`.
- [x] Dropped the `numpy < 2.0.0` pin (locked numpy 2.2.6 on Python 3.10, 2.4.6 on newer versions).
- [x] pybullet numpy-support build handled by `[tool.uv.extra-build-dependencies] pybullet
      = ["numpy"]`. Verified `pybullet.isNumpyEnabled() == 1`. On macOS the pybullet build
      needs `CFLAGS="-Dfdopen=fdopen"`.
- [x] **ruff** replaces black/isort/flake8/pyupgrade/pydocstyle (google-convention docs);
      kept pyright + codespell. Version → `2.0.0.dev0`.
- [x] `pydantic >= 2.10, < 3` is a **core** dependency (locked 2.13.4); `pyyaml` dropped.
- [x] `Makefile` gates: `make install / format / test-fast / test / ruler`.
- [x] Agent instructions generated from `.ruler/` (`make ruler`); the pattern library and
      the `fanout-gardener` skill.
- [x] `py.typed` shipped; import-layer contract and drift ratchet in pre-commit.

## 4. Part B — The config-instance architecture — DONE

Ported from the eluve-py2 pattern (`../eluve-py2/libs/base/{config,auto_variant,hashing}.py`
are the reference implementations) with **three improvements over the original**:
`__variant_family__ = True` hoists the per-domain registry/variant/dispatch boilerplate
into `ClassConfig`; a polymorphic `resolve()` classmethod for root-level deserialization;
the `UnitVec3` self-normalizing field type (replacing 1.0's scattered warn-and-normalize).

**Two deliberate deviations from eluve-py2:** (1) `instantiate()` takes a runtime context
(`DroneContext` / `AviaryContext`) carrying handles that must never live in a config
(bullet client, uav_id, `np_random`) — they'd break serialization/hashing. (2) Configs hold
plain Python; instances hold numpy.

### What 2.0 killed from 1.0

`MIGRATION.md` is the full, user-facing mapping. In short:

| 1.0 | 2.0 |
| --- | --- |
| Per-vehicle ad-hoc YAML schemas | Vehicles are Python configs built in `presets.py`; JSON via `model_dump_json()` / `Config.resolve(...)` |
| Folder-name == URDF == YAML == `drone_model` | Explicit `urdf_path` field (URDF stays; geometry/inertia belong there) |
| `drone_type_mappings` string dict | `__init_subclass__` auto-registration; custom UAV = `MyDroneConfig` + `MyDrone`, zero central edits |
| Sign conventions / motor maps baked into `QuadX` Python | `RotorSpec` list + a mixer; `GeometryMixer` derives allocation from URDF geometry |
| `assert`/`warnings.warn`/`ValueError` across ~7 files | `model_validator`s on configs (e.g. mixer rank check; orthogonality now *raises*) |
| `Aviary(BulletClient)` inheritance leaking pybullet's API | `Aviary` **owns** `.client` and forwards nothing |
| `drone_options` dicts mutated by envs | Env configs hold a `vehicle_pool` of vehicle configs and `Randomizer`s |
| `register_controller` / `ControlClass` | `ModeControllerConfig` in `DroneConfig.mode_controllers` |
| Flat env keyword arguments, free-form `info` dicts | One typed config per env; typed info models |

### Build checklist (all done)

- [x] Kernel `PyFlyt/base/` (`config`, `auto_variant`, `hashing`, `types`).
- [x] Components as Spec/Config/Instance triples — each **numerically exact** vs 1.0
      over 50–60 seeded steps. `Gimbals` is a *modulator* (produces rotations consumed by
      other components).
- [x] `DroneConfig`/`DroneInstance`: base owns URDF loading, state estimation, component
      bookkeeping, mode-controller dispatch, camera capture. Spawn pose on the config
      (full-experiment hashing).
- [x] Generic `Multirotor` (replaces `QuadX`; `QUADX_CF2X` preset) — **bit-exact** vs 1.0
      across all 9 flight modes. `QuadXCascadeConfig` carries the cascade as data.
      *Deliberate deviation:* z-loop PIDs reset on mode change (1.0's stale z-integrator
      across `set_mode` was a latent bug, not preserved).
- [x] `Fixedwing` (+ `ACROWING` preset) and `Rocket` — bit-exact vs 1.0. Fixedwing
      `starting_velocity` and rocket `starting_fuel_ratio` are config fields.
- [x] `AviaryConfig`/composed `Aviary` (`core/simulation.py`) — bit-exact vs 1.0 including
      a heterogeneous fleet + polymorphic JSON round-trip of the whole tree.
- [x] `Randomizer` + distribution family — DR proven complete-by-construction (a sampled
      config's live drone carries the sampled physics); unmatched rule paths raise at
      construction.
- [x] Custom-UAV example (`examples/core/custom_uavs/rocket_brick_v2.py`) — a new
      vehicle needs zero central registration; bit-exact vs the 1.0 brick.
- [x] Frozen, strict configs (`FrozenModel`) with `replace()`.
- [x] Env layer on the pattern: `EnvConfig` hierarchy, `instantiate(render_mode)`, typed
      info and reset options, `PyFlytBaseEnv` / `MAPyFlytBaseEnv`.
- [x] Mode controllers as a config family; `PIDConfig`.

## 5. Testing & the golden fixtures

- Run `make test-fast` in the inner loop and `make test` before a merge; `make format` is
  the lint, type and layering gate.
- As of 2026-12-10: **20 test files** (`tests/test_*.py`), **33 golden
  fixtures** (`tests/golden/data/*.npz`), `make test` **859 passed, 1 xfailed** on macOS arm64.
- **Two tiers.** `--fast` deselects tests marked `slow`. Both tiers run in parallel
  (`pytest-xdist`).
- **Headless by default.** Tests marked `gui` run only with `--gui`; without it, a GUI
  connection to PyBullet raises. CI runs the full suite under Xvfb with `--gui`.
- **Golden fixtures** (`tests/golden/`): frozen, seeded reference trajectories captured
  from the (proven) 2.0 stack. `rollouts.py` is the single source of truth for every
  canonical rollout — both `capture_golden.py` and the tests import the same helpers.
  Comparison is bitwise on Linux x86_64 (the capture platform, and CI) and
  `rtol = atol = 1e-9` elsewhere; `PYFLYT_GOLDEN_EXACT=1` forces bitwise anywhere.
  Recapture only on Linux x86_64 and only for an intended change:
  `xvfb-run -a uv run python tests/golden/capture_golden.py`.
- The 2.0==1.0 proof itself lives in git history (the equivalence tests as originally
  committed), not in the live suite.

## 6. Part C — the remaining work (paper novelty)

Ordered by impact ÷ effort.

### 6.1 Tier 1 — falls out of the redesign — DONE

- [x] **Multirotor variant presets** (`00dc707`). `HEX_X`, `OCT_X`, `COAX_X8`, `Y6`, each a
      `MultirotorConfig` with a `GeometryMixerConfig`, flying on the unmodified cf2x
      cascade gains. A flat 3-rotor tricopter is *rejected at instantiation* (rank < 4).
- [x] **Quadplane VTOL** (`52c38f1`). `QuadplaneConfig`/`Quadplane` + `QUADPLANE_DEFAULT`.
      Hover modes 0..7; mode -1 raw `[lift×4, cruise×1, surfaces×5]` for transition and
      cruise (`examples/core/11_vtol_transition.py`).
- [x] **Opt-in fidelity components** (`2c8b051`). Ground effect (Cheeseman–Bennett), rotor
      drag (Faessler linear), battery voltage sag; all off by default.
- [x] **The deferred 1.0 noise bug** (`b3197d9`). Motor and booster throttle noise is now
      zero-mean and per element.

### 6.2 Tier 2 — one new physics primitive each

- [x] **Airship/blimp** (`a93a7f5`). `Buoyancy` component, `AirshipConfig`/`Airship`,
      `AIRSHIP_DEFAULT`, URDF from `tools/generate_airship.py`; modes -1 and 0
      (`examples/core/12_airship.py`).
- [ ] **Rotor-failure quadcopter.** Not started: no code in the tree.
      **Design: owner decision pending.** Earlier versions of this plan recorded two
      different designs and never chose between them:
      1. *Static, through domain randomization*: a `Randomizer` rule over the `RotorSpec`
         fields of one rotor (for example `"rotors.rotors.0.thrust_coef"`). This works
         today with no new code; the handicap is fixed for a whole episode.
      2. *Runtime fault injection driven by config*: a fault schedule as data, so that a
         rotor fails in mid-flight. This needs a new config and a hook in `Motors` or
         `Multirotor`.
- [ ] **Glider/soaring** via the wind-field API. Not started. The wind family now has
      built-in models (constant, power-law shear, gust) but no thermal model, and there is
      no glider vehicle or preset. *First scope-cut candidate — see [§8](#8-scope-cut-order).*

Out of scope for 2.0: helicopters (cyclic/collective flapping is its own project),
underwater, flapping wing.

### 6.3 Environments & experiments

- [ ] **Task generalisation across morphologies.** Partly in place: every env config has a
      `vehicle_pool` field typed to its vehicle family (vehicles and `Randomizer`s), and the
      QuadX envs accept any multirotor that takes a 4-value command. Not done: the hover
      and waypoint tasks are still one env class per vehicle family, and no env flies the
      quadplane or the airship.
- [ ] New tasks: VTOL transition; tasks for the Tier-2 vehicles. Not started.
- [ ] **Benchmark and baselines**: one benchmark suite, N morphologies, shared tasks + DR,
      PPO/SAC baselines. Not started: the repository holds no training code, no baseline
      results and no benchmark definition. (`tools/benchmark.py` measures simulation
      speed; it is not this benchmark.)
- [ ] Stretch: a morphology-conditioned policy trained across sampled vehicles (the config
      *is* the morphology encoding). Not started.
- [ ] **Physics validation** of the Tier-1 fidelity models and the new vehicles against
      their published models or data. Not started: the tests check the implemented
      formulas and regressions, not agreement with external data.

### 6.4 Cleanup

- [x] **Docs** (`docs_source/`) rewritten for the 2.0 API: getting started, concepts,
      how-to guides, one page per environment, autodoc reference. Every snippet is run
      headless. `MIGRATION.md`, `CHANGELOG.md`, `readme.md` and `CONTRIBUTING.md` are
      updated with it.
- [x] **Published docs** (2026-12-11). Versioned folders on `gh-pages`: `stable/` (the
      1.0 site until 2.0.0 final), `2.0.0a1/`, `dev/`; CI deploys them. Open on the
      owner side: push `gh-pages`, then switch the Pages source to it.
- [x] **Commit the working tree**: `97c373c` and `ec5eef6` (2026-12-10).
- [ ] **Release.** Merge `v2` into `master` and tag `2.0.0` (decision D3). Date: owner
      decision pending.

## 7. Timeline

The original schedule ran eight and a half weeks from 2026-07-19 to the ICRA 2027
deadline of 2026-09-15. It is kept here as a record.

| Weeks | Dates | Planned work | Actual |
| --- | --- | --- | --- |
| 1 | Jul 19–26 | Part A + kernel | Done far ahead: Parts A+B, all vehicles, composed Aviary, all envs, DR, custom UAV, and the 1.0 retirement landed by ~Jul 28 |
| 2–3 | Jul 26–Aug 9 | Componentize; port vehicles; kill YAML | Done |
| 3–4 | Aug 2–16 | Tier-1 physics; VTOL; Tier-2 | Tier 1 and the airship done by Aug 16; rotor failure and glider not started |
| 4–5 | Aug 9–23 | Env rework, DR, tasks; docs | Env rework, DR and docs done (in the 2026-12-10 working tree); new tasks not started |
| 5–7 | Aug 16–Sep 6 | Baseline training + benchmarks | Not started |
| 7–8.5 | Aug 30–Sep 15 | Paper writing, figures, ablations | Not started; no paper material is in this repository |

The structural migration was fast; the work that did not happen is the experimental half
(tasks, baselines, validation). The 2026-09-15 deadline passed with that half open.

**New schedule: owner decision pending.** It depends on the venue
([§9](#9-decision-log)). The risk named in the original plan still holds: the long pole
is baseline training (GPU-hours), not architecture.

## 8. Scope-cut order

If the schedule slips, cut in this order — **never** the config architecture (it is the
thesis):

1. Morphology-conditioned policy (stretch experiment)
2. Glider/soaring (third Tier-2 vehicle)
3. Airship or rotor-failure quadx (down to one Tier-2 vehicle)
4. Reduce baseline algorithm count (keep one of PPO/SAC everywhere)
5. Slip venue: RA-L / IROS 2027

Status on 2026-12-10: the airship is built, so cut 3 can now only remove the rotor-failure
quadcopter. Cut 5 has happened in effect, since the ICRA deadline passed; which venue
replaces it is an open decision.

## 9. Decision log

### Open

- **Venue and deadline.** ICRA 2027 (2026-09-15) has passed. Recorded fallbacks: RA-L
  (rolling), IROS 2027 (~March). *Owner decision pending.*
- **Rotor-failure design.** Static randomization over `RotorSpec`, or runtime fault
  injection from a config-described schedule ([§6.2](#62-tier-2--one-new-physics-primitive-each)).
  On 2026-12-10 the owner ruled that the rotor-failure environment is built
  ([§0](#0-current-state--resume-here), forward plan, env 5). The main session
  recommends runtime injection; the architect step of that env proposes the design, and
  the owner has not confirmed the choice. *Owner confirmation pending.*
- **Glider in or out.** Superseded 2026-12-10: the owner ruled that the thermal-soaring
  glider environment is built ([§0](#0-current-state--resume-here), forward plan, env 6;
  ruling 12 in `PYFLYT_V2_FINDINGS.md`).
- **Scope of the benchmark**: which morphologies, which tasks, which baselines
  ([§6.3](#63-environments--experiments)). *Owner decision pending.*
- **2.0 release date** and the rebuild of the published docs. *Owner decision pending.*

### Resolved

- **2026-12-11 — R19: one vehicle slot on the env config root** (Jet: "Put vehicle pool
  slot on root config"). `vehicle_pool` replaces `drone_config` and `randomizer`; seeded
  rollouts of every registered env are bit-identical before and after.
- **2026-07-19 — Paper target: ICRA 2027** (deadline 2026-09-15). (Jet) — the deadline has
  passed; see Open.
- **2026-07-19 — uv for install & deps.** (Jet)
- **2026-07-19 — Pydantic is a core dependency**; config pattern follows eluve-py2's
  `ClassConfig`/`ClassInstance`/auto-variant design with the two deviations in §4. (Jet)
- **2026-07-19 — Breaking changes**: 2.0 breaks 1.0 freely; no compat shims. (Jet)
- **2026-07-19 — D1 — Tier-2 vehicles: all three** (airship, rotor-failure quadx, glider);
  glider is the designated first cut in §8. (Jet)
- **2026-07-19 — D2 — PettingZoo envs: migrate both.** (Jet) — done.
- **2026-07-19 — D3 — Repo strategy: long-lived `v2` branch**; master stays 1.0 until the
  2.0 release, then merge and tag `2.0.0`. (Jet)
- **2026-07-25 — Retire the 1.0 stack before Part C** (rather than after), while it was
  freshly proven-equivalent; equivalence coverage preserved via golden fixtures. (Jet)
- **2026-07-28 — Tri-frame is a Y6** (coaxial), not a flat 3-rotor: a flat tricopter is
  provably uncontrollable (3 rotors can't span 4 command axes) — shipped as a negative test
  (`tri_flat` URDF) rather than a preset. (Claude, chief-architect call)
- **2026-08-13 — VTOL is a non-tilting quadplane**, not a tiltrotor: reuses the existing
  URDF, no new gimbal-fed-rotor plumbing. Tiltrotor (`Gimbals` → `Motors.physics_update(
  rotation=…)`, already supported) is a clean future add. (Claude, chief-architect call)
- **2026-08-16 — `Motors` gimballed-thrust path was dead code, fixed while building the
  airship.** `Motors.physics_update(rotation=…)` resolved the vectored thrust axis with a
  batched matmul *inside* the numba-jitted kernel, which numba can't compile — but no
  vehicle had ever passed a rotation to `Motors`. Fix: resolve the axis in numpy before
  the jitted call (as `Boosters` already did); byte-identical for the no-rotation path.
- **`GeometryMixer` fixed twice, both surfaced by *flying* it for the first time**:
  (1) global max-abs normalization crushed the collective column ~40× → now **per-column**
  normalization; (2) allocation was about the URDF root → now about the **whole-body
  CoM**. Both are byte-identical for symmetric multirotors (cf2x, frames). Lesson: a
  component with no closed-loop flight test can harbour silent correctness bugs; each new
  vehicle is the first real test of the machinery it exercises.
- **Architect's rulings R1–R14 on code shape** are recorded in the pattern library
  (`.ruler/skills/fanout-gardener/reference/patterns.md`), not here: frozen strict
  configs, one-line `instantiate`, presets as builders, typed env configs and info
  models, no `Any` / `**kwargs` / `dict[str, Any]` payloads. That file is the contract;
  its **Open** list names the shapes still to migrate.

### Working practices (learned this migration)

- Design the durable architecture in-context; delegate mechanical porting/testing/deletion
  to subagents against tight specs, verifying output before committing.
- Concurrent **file-mutating** subagents must be isolated — disjoint file sets still collide
  at the git layer (one agent's `git stash` captured another's WIP). Use worktree isolation
  or forbid git state-changing ops in their prompts.
- Every port was gated on **bit-exact equivalence vs the live 1.0 oracle** before that
  oracle was deleted. That discipline is why the retirement was safe.
- A new pattern is copied by the next agent that reads nearby code. Count new code shapes
  against the pattern library while they are still few (`/fanout-gardener`).
- Documentation snippets are run, not written from memory: the 2.0 docs rewrite found
  stale examples in docstrings that no test executed.
