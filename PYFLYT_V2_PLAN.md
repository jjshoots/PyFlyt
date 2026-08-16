# PyFlyt 2.0 — Migration Plan & Status (Living Document)

> **Status: ACTIVE.** This is the durable source of truth for the 2.0 migration. Keep it
> current: check off items, log decisions in [§9](#9-decision-log), revise scope in
> [§8](#8-scope-cut-order) rather than silently dropping things.
>
> Started 2026-07-19 · Target **ICRA 2027, deadline 2026-09-15 (AoE)** · Conference
> 2027-05-24→28 · Fallbacks: RA-L (rolling), IROS 2027 (~March).

---

## 0. Current state — resume here

- **Branch:** `v2`, ~32 commits ahead of `master` (`git rev-list --count master..v2` is
  authoritative). `master` stays 1.0/releasable until the 2.0 release. Version `2.0.0.dev0`.
- **What works today:** the **entire codebase is a single config-driven 2.0 stack.** The
  1.0 stack is fully deleted. Kernel → components → vehicles → composed `Aviary` → all 8
  gym + 2 PettingZoo envs → domain randomization → custom-UAV path → all 10 examples.
- **Tests:** **419 passing**, pyright **0 errors / 0 warnings**, ruff clean.
  `uv sync && uv run pytest tests` (headless CI form:
  `xvfb-run -a uv run pytest tests`). Numerical regression is anchored by **golden
  fixtures** in `tests/golden/` (see [§5](#5-testing--the-golden-fixtures)).
- **Every layer was verified bit-exact against 1.0 before 1.0 was deleted** (that proof
  lives in git history; golden fixtures now guard against drift).
- **Immediate next work:** Part C **Tier 1 complete**; **Tier 2 in progress** — the
  **airship** landed (new `Buoyancy` component; `AIRSHIP_DEFAULT`). Next Tier-2 items:
  **rotor-failure quad** (design call: *runtime* fault injection driven by config, not
  static DR — a fault schedule as data, the strongest thesis demo) and **glider** (needs a
  built-in thermal wind-field model; first scope-cut). Then the experiments/benchmark. See
  [§6](#6-part-c--the-remaining-work-paper-novelty). One cleanup item outstanding: the Sphinx
  docs still describe the 1.0 API ([§6.4](#64-cleanup)).

---

## 1. Thesis

PyFlyt 2.0 makes **a UAV experiment a single serializable, hashable config tree**:

```
AviaryConfig → [DroneConfig, ...] → [component Specs/Configs, controller, mixer, camera]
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

Real modules and the key public names, so this doc doubles as a wayfinding reference.

| Layer | Location | Key names |
| --- | --- | --- |
| **Config kernel** | `PyFlyt/base/` | `ClassConfig` (`.instantiate()`, `.hash`, `resolve()`, dispatching `__new__`), `ClassInstance`, `AnyVariant`, `register_auto_variant`/`derive_variant`, `hash_basemodel`; types `Vec2/3/4`, `UnitVec3` (self-normalizing), strict/positive aliases |
| **Domain randomization** | `PyFlyt/base/randomize.py` | `Randomizer[T]` (dotted-path `*`-wildcard rules → sampled config), distribution family `DistributionConfig` → `UniformConfig`/`NormalConfig`/`ScaledConfig`/`ShiftedConfig`/`ChoiceConfig` |
| **Components** (physics elements) | `PyFlyt/core/components/` | `DroneContext`, `ComponentConfig`/`ComponentInstance`; per-item **Spec** + plural **Config** + vectorized **Instance**: `RotorSpec`/`RotorsConfig`/`Motors` (+ opt-in fidelity: `ground_effect`/`rotor_drag_coef`/`battery` on `RotorsConfig`, `radius` on `RotorSpec`, `BatterySpec`; all default-off), `LiftingSurfaceSpec`/…/`LiftingSurfaces`, `BoringBodySpec`/…/`BoringBodies`, `BoosterSpec`/…/`Boosters`, `GimbalSpec`/…/`Gimbals` (a *modulator*), `BuoyancySpec`/`BuoyancyConfig`/`Buoyancy` (constant world-vertical lift `rho*V*g`) |
| **Vehicles** | `PyFlyt/core/vehicles/` | `DroneConfig`/`DroneInstance` + `AviaryContext` (`base.py`); `MultirotorConfig`/`Multirotor` + mixer family `MixerConfig`→`SignMixerConfig`/`GeometryMixerConfig` (`multirotor.py`; geometry mixer normalizes per command-axis column and mixes about the **whole-body CoM**); `FixedwingConfig`/`Fixedwing`; `RocketConfig`/`Rocket`; `QuadplaneConfig`/`Quadplane` VTOL (`quadplane.py`: lift rotors + cruise pusher + wing); `AirshipConfig`/`Airship` (`airship.py`: buoyant envelope + fore/aft drag + gimballed thrusters); `CameraConfig` (+ `Camera` impl in `_camera_impl.py`) |
| **Controllers** | `PyFlyt/core/vehicles/controllers/` | `FlightControllerConfig`/`FlightController`, `ControlClass` (custom-controller ABC), `PIDGains`/`PID` (jitclass in `_pid_impl.py`), `QuadXCascadeConfig`/`QuadXCascade` (the 1.0 mode −1..7 cascade as data; geometry-agnostic — reused by every multirotor frame and the quadplane hover) |
| **Presets** | `PyFlyt/core/vehicles/presets.py` | `QUADX_CF2X`, `FIXEDWING_DEFAULT`, `ACROWING`, `ROCKET_DEFAULT` (1.0 bit-for-bit); `HEX_X`/`OCT_X`/`COAX_X8`/`Y6` geometry-mixed frames; `QUADPLANE_DEFAULT` VTOL; `AIRSHIP_DEFAULT` blimp. Frame/airship URDFs generated by `tools/generate_multirotor_frames.py` and `tools/generate_airship.py` (geometry-as-code) |
| **Simulation** | `PyFlyt/core/simulation.py` | `AviaryConfig` (top of the tree), `Aviary` (**owns** `.client`, delegates raw pybullet via `__getattr__`) |
| **Wind** | `PyFlyt/core/wind/` | `WindFieldConfig`/`WindField` (variant family) + `WindFieldClass` (custom-model ABC) |
| **Gym envs** | `PyFlyt/gym_envs/` | 8 envs; bases take `drone_config` + optional `Randomizer` |
| **PettingZoo envs** | `PyFlyt/pz_envs/` | `MAQuadXHoverEnv`, `MAFixedwingDogfightEnv`; fleet construction, per-agent DR |

**Each configurable thing is a Config/Instance pair.** A `Config` is a pydantic model
(serializable, hashable, the *only* construction input); its `.instantiate(ctx)` returns
the live `Instance`. Polymorphic families auto-register subclasses under a `variant` string
derived from the class name (`MultirotorConfig` → `"multirotor"`); `AnyVariant` fields
resolve `{"variant": ...}` dicts to the right subclass on load. Config fields hold plain
Python (`tuple[float,...]`); the single `np.array` boxing happens once inside each
`Instance.__init__`. Construction invariants are `model_validator(mode="after")` (can't be
stripped by `-O`), not scattered `assert`s.

The real end-to-end API:

```python
from PyFlyt.core.simulation import AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X, FIXEDWING_DEFAULT, ROCKET_DEFAULT
from PyFlyt.base import Randomizer, ScaledConfig

# heterogeneous fleet, one hashable config tree
cfg = AviaryConfig(drones=[
    QUADX_CF2X,
    FIXEDWING_DEFAULT.with_pose(start_pos=(15, 0, 5)),
    ROCKET_DEFAULT.with_pose(start_pos=(-15, 0, 1)),
])
env = cfg.instantiate()            # -> Aviary; env.hash identifies the experiment
env.set_mode([7, 0, 0]); env.step()

# domain randomization is just sampling the config
rand = Randomizer(base=QUADX_CF2X,
                  rules={"rotors.*.max_rpm": ScaledConfig(low=0.9, high=1.1)})
sampled = rand.sample(np_random)   # a fresh MultirotorConfig; DR reaches the live physics
```

## 3. Part A — Packaging & tooling (uv) — DONE

- [x] `uv.lock` committed; dev deps in PEP-735 `[dependency-groups]`; `uv sync` / `uv run pytest`.
- [x] `requires-python = ">=3.10"`; CI matrix 3.10–3.13 via `astral-sh/setup-uv`.
- [x] Dropped the `numpy < 2.0.0` pin (locked numpy 2.4.6).
- [x] pybullet numpy-support build handled by `[tool.uv.extra-build-dependencies] pybullet
      = ["numpy"]` (experimental in uv 0.8.x — revisit if the API changes). Verified
      `pybullet.isNumpyEnabled() == 1`. Readme's "install numpy+wheel first" hack removed.
- [x] **ruff** replaces black/isort/flake8/pyupgrade/pydocstyle (google-convention docs);
      kept pyright + codespell. Version → `2.0.0.dev0`.
- [x] CI (`linux-test.yml`, `build-publish.yml`, `pre-commit.yml`) on uv; trigger on `v2`.
- [x] `pydantic >= 2.10, < 3` is a **core** dependency (locked 2.13.4).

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

| 1.0 | 2.0 |
| --- | --- |
| Per-vehicle ad-hoc YAML schemas | Vehicles are Python config constants (`QUADX_CF2X`, …); YAML/JSON optional via `Config.resolve(...)` — one generic loader |
| Folder-name == URDF == YAML == `drone_model` | Explicit `urdf_path` field (URDF stays; geometry/inertia belong there) |
| `drone_type_mappings` string dict | `__init_subclass__` auto-registration; custom UAV = `MyDroneConfig` + `MyDrone`, zero central edits |
| Sign conventions / motor maps baked into `QuadX` Python | `RotorSpec` list + a mixer; `GeometryMixer` derives allocation from URDF geometry |
| `assert`/`warnings.warn`/`ValueError` across ~7 files | `model_validator`s on configs (e.g. mixer rank check; orthogonality now *raises*) |
| `Aviary(BulletClient)` inheritance leaking pybullet's API | `Aviary` **owns** `.client` |
| `drone_options` dicts mutated by envs | Env configs nest `AviaryConfig` nest `AnyDroneConfig` |

### Build checklist (all done)

- [x] Kernel `PyFlyt/base/` (`config`, `auto_variant`, `hashing`, `types`) — 27 tests.
- [x] All 5 components as Spec/Config/Instance triples — each **numerically exact** vs 1.0
      over 50–60 seeded steps. `Gimbals` is a *modulator* (produces rotations consumed by
      other components; its `physics_update` raises with a pointer to `compute_rotation`).
- [x] `DroneConfig`/`DroneInstance`: base owns URDF loading, state estimation, component
      bookkeeping, custom-controller dispatch, camera capture (all 1.0 copy-paste). Spawn
      pose on the config (full-experiment hashing).
- [x] Generic `Multirotor` (replaces `QuadX`; `QUADX_CF2X` preset) — **bit-exact** vs 1.0
      across all 9 flight modes, 120-step trajectories, noise active, mid-flight waypoint
      changes. `QuadXCascadeConfig` carries the cascade as data. `GeometryMixer`
      sign-matches the hand-written `motor_map` and rank-rejects uncontrollable layouts.
      *Deliberate deviation:* z-loop PIDs reset on mode change (1.0's stale z-integrator
      across `set_mode` was a latent bug, not preserved).
- [x] `Fixedwing` (+ free `ACROWING` preset) and `Rocket` — bit-exact vs 1.0 (fixedwing
      modes −1/0 + setpoint change; rocket ignition/reignition, throttle sweeps, both
      gimbal axes). Fixedwing `starting_velocity` and rocket `starting_fuel_ratio` are
      config fields.
- [x] `AviaryConfig`/composed `Aviary` (`core/simulation.py`) — bit-exact vs 1.0 including
      a heterogeneous fleet + polymorphic JSON round-trip of the whole tree.
- [x] `Randomizer` + distribution family — DR proven complete-by-construction (a sampled
      config's live drone carries the sampled physics); unmatched rule paths raise at
      construction. 32 tests.
- [x] Custom-UAV example (`examples/core/custom_uavs/rocket_brick_v2.py`) — proves a new
      vehicle needs zero central registration; bit-exact vs the 1.0 brick.

## 5. Testing & the golden fixtures

- 11 test files (`tests/test_*.py`) + `tests/golden/`.
- **Golden fixtures** (`tests/golden/`): the equivalence-vs-1.0 tests were re-anchored on
  frozen reference trajectories captured from the (proven) 2.0 stack. `rollouts.py` is the
  single source of truth for every canonical seeded rollout — **both** `capture_golden.py`
  and the tests import the same helpers, so they can't drift. 22 `.npz` fixtures in
  `tests/golden/data/`, byte-deterministic. To regenerate:
  `xvfb-run -a uv run python tests/golden/capture_golden.py`.
- The 2.0==1.0 proof itself lives in git history (the equivalence tests as originally
  committed), not in the live suite.

## 6. Part C — the remaining work (paper novelty)

This is what's left, and it's the actual ICRA contribution. Ordered by impact ÷ effort.
The config architecture makes most of Tier 1 "just data."

### 6.1 Tier 1 — falls out of the redesign

- [x] **Multirotor variant presets** — DONE (`00dc707`). `HEX_X`, `OCT_X`, `COAX_X8`, `Y6`
      in `presets.py`, each a `MultirotorConfig` with a `GeometryMixerConfig` (allocation
      derived from URDF geometry, not hand-written). URDFs are emitted by
      `tools/generate_multirotor_frames.py` (geometry-as-code source of truth). All four fly
      on the *unmodified* cf2x cascade gains. Flying them for the first time exposed and
      fixed a real `GeometryMixer` bug: a single global max-abs normalization crushed the
      collective-thrust column ~40× (every geometry-mixed multirotor sank, cf2x included);
      now each command-axis column is normalized independently, and a geometry-mixed cf2x
      lands identically to the hand-tuned sign-mixed cf2x. Headline test: a flat 3-rotor
      tricopter is *rejected at instantiation* (rank < 4) from config geometry alone.
      +21 tests, 377 passing.
- [x] **Quadplane VTOL** — DONE (`52c38f1`). `QuadplaneConfig`/`Quadplane` +
      `QUADPLANE_DEFAULT` on the bundled quadplane URDF: the honest hybrid composing 4 lift
      rotors (hover via the multirotor cascade + geometry mixer) + 1 cruise pusher + a fixed
      wing, one config. Hover modes 0..7; mode -1 raw `[lift×4, cruise×1, surfaces×5]` for
      transition/cruise (left to the RL benchmark). Hovers stably and transitions to ~16 m/s
      wing-borne flight (`examples/core/11_vtol_transition.py`). Building it exposed and fixed
      a real `GeometryMixer` bug: it mixed about the URDF root, not the whole-body CoM, so a
      mass-offset vehicle read pure collective as roll/pitch and fought itself. Now mixes
      about the CoM — symmetric multirotors (cf2x, the frames) have CoM==root and are
      byte-identical. (Chose the non-tilting quadplane over a tiltrotor: it reuses the
      existing URDF and needs no new gimbal-fed-rotor plumbing; a tiltrotor via `Gimbals`
      feeding `Motors.physics_update(rotation=…)` remains a clean future addition.)
- [x] **Opt-in fidelity components** — DONE (`2c8b051`). Three opt-in rotor effects, all
      off by default (existing fixtures byte-identical), each a citable model: ground effect
      (Cheeseman–Bennett), rotor drag (Faessler linear), battery voltage sag. Implemented as
      fields on `RotorsConfig` applied in `Motors.physics_update` and threaded through
      `MultirotorConfig` so a preset enables them by config alone. +18 tests.
- [x] **Fix the deferred 1.0 noise bug** — DONE (`b3197d9`). `np_random.normal(*x.shape)`
      passed the element count as the *mean* (a single biased scalar draw), not per-element
      zero-mean noise; fixed both sites (`components/motors.py`, `components/boosters.py`) to
      `normal(size=x.shape)`. Audited the whole tree — those were the only two buggy sites
      (`base/randomize.py` already used `normal(mean, std)` correctly). Recaptured the 16
      affected fixtures (every preset with active noise: quadx/fixedwing `noise_ratio=0.02`,
      rocket/rocket_brick `0.01`). 356 passed.

### 6.2 Tier 2 — one new physics primitive each (all three in scope, per D1)

- [x] **Airship/blimp** — DONE. `Buoyancy` component (the one new primitive: a
      constant world-vertical lift `rho*V*g` applied at the envelope, well above the
      CoM, so the craft is passively pendulum-stable) + reused `BoringBodies` drag +
      `Motors` vectored by `Gimbals`. `AirshipConfig`/`Airship` (`vehicles/airship.py`),
      `AIRSHIP_DEFAULT` preset, URDF from `tools/generate_airship.py`. Near-neutral
      buoyancy; modes -1 (raw) and 0 (`[forward, yaw, climb]`): common thrust cruises
      (~6 m/s), differential thrust banks into a coordinated turn, tilting the thrusters
      vectors thrust up to climb (`examples/core/12_airship.py`). +23 tests, 2 golden
      fixtures. Two design refinements surfaced by flying it: thrusters at the CoM height
      (no thrust-pitch coupling) and drag split fore/aft (a single central drag body sits
      on the rotation axis and can't damp yaw/pitch — the long body must). Building it
      also exposed a real `Motors` bug (see decision log: the gimballed-motor path never
      ran under numba).
- [ ] **Rotor-failure quadcopter**: fault injection via DR over `RotorSpec`; best demo of
      the thesis.
- [ ] **Glider/soaring** via the wind-field API (thermals) — exercises `WindFieldConfig`
      (the family is built; no built-in models yet). *First scope-cut candidate — see §8.*

Out of scope for 2.0: helicopters (cyclic/collective flapping is its own project),
underwater, flapping wing.

### 6.3 Environments & experiments

- [ ] Generalize hover/waypoint task definitions across morphologies (env already takes any
      4-actuator `MultirotorConfig`; DR hook already wired).
- [ ] New tasks: VTOL transition; tasks for the Tier-2 vehicles.
- [ ] **Flagship experiment**: one benchmark suite, N morphologies, shared tasks + DR,
      PPO/SAC baselines. **Start baseline training early — GPU-hours are the schedule
      risk.**
- [ ] Stretch: a morphology-conditioned policy trained across sampled vehicles (the config
      *is* the morphology encoding).
- [ ] Fidelity validation of the Tier-1 physics against their published models.

### 6.4 Cleanup

- [ ] **Docs** (`docs_source/`) still describe the 1.0 API/classes — the last 1.0-era
      artifact in the repo. Regenerate (manual Sphinx build per the repo workflow). Not a
      blocker for the above.

## 7. Timeline (weeks from 2026-07-19)

| Weeks | Dates | Planned work | Actual |
| --- | --- | --- | --- |
| 1 | Jul 19–26 | Part A + kernel | **Done far ahead** — Parts A+B, all vehicles, composed Aviary, all envs, DR, custom UAV, AND the full 1.0 retirement all landed by ~Jul 28 |
| 2–3 | Jul 26–Aug 9 | Componentize; port vehicles; kill YAML | ↑ done |
| 3–4 | Aug 2–16 | Tier-1 physics; VTOL; Tier-2 | **← current focus (Part C, §6)** |
| 4–5 | Aug 9–23 | Env rework, DR, tasks; docs | env rework done; tasks/docs remain |
| 5–7 | Aug 16–Sep 6 | Baseline training + benchmarks | not started — the real long pole |
| 7–8.5 | Aug 30–Sep 15 | Paper writing, figures, ablations | — |

The structural migration compressed ~4 planned weeks into ~9 days. The schedule risk is now
entirely in **experiments** (GPU-hours), not architecture. Buffer exists; spend it on
training, not more refactoring.

## 8. Scope-cut order

If the schedule slips, cut in this order — **never** the config architecture (it is the
thesis):

1. Morphology-conditioned policy (stretch experiment)
2. Glider/soaring (third Tier-2 vehicle)
3. Airship or rotor-failure quadx (down to one Tier-2 vehicle)
4. Reduce baseline algorithm count (keep one of PPO/SAC everywhere)
5. Slip venue: RA-L / IROS 2027

## 9. Decision log

### Open

*(none)*

### Resolved

- **2026-07-19 — Paper target: ICRA 2027** (deadline 2026-09-15). (Jet)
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
  batched `(n,3,3)@(n,3,1)` matmul *inside* the numba-jitted kernel, which numba can't
  compile — but no vehicle had ever passed a rotation to `Motors` (the rocket vectors its
  *boosters*, not motors), so it never ran. The airship is the first gimballed-motor
  vehicle. Fix: resolve the axis in numpy before the jitted call (exactly how `Boosters`
  already did it); byte-identical for the no-rotation path, so all 31 existing golden
  fixtures are unchanged. Same lesson as the mixer, now a pattern: **a code path with no
  closed-loop flight test can harbour silent bugs — each new vehicle is the first real
  test of the machinery it exercises.**
- **`GeometryMixer` fixed twice, both surfaced by *flying* it for the first time** (it had
  only ever been rank/sign-tested): (1) global max-abs normalization crushed the collective
  column ~40× → now **per-column** normalization; (2) allocation was about the URDF root →
  now about the **whole-body CoM**. Both are byte-identical for symmetric multirotors
  (cf2x, frames). Lesson: a component with no closed-loop flight test can harbour silent
  correctness bugs; the frame/VTOL work doubled as the mixer's first real flight test.

### Working practices (learned this migration)

- Design the durable architecture in-context; delegate mechanical porting/testing/deletion
  to Opus subagents against tight specs, verifying output before committing.
- Concurrent **file-mutating** subagents must be isolated — disjoint file sets still collide
  at the git layer (one agent's `git stash` captured another's WIP). Use worktree isolation
  or forbid git state-changing ops in their prompts.
- Every port was gated on **bit-exact equivalence vs the live 1.0 oracle** before that
  oracle was deleted. That discipline is why the retirement was safe.
