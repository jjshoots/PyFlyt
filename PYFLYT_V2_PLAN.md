# PyFlyt 2.0 — Migration Plan (Living Document)

> **Status: ACTIVE** — this is the working plan for the 2.0 migration. Update it as work
> lands: check off items, log decisions in [§8](#8-decision-log), and revise scope in
> [§7](#7-scope-cut-order) rather than silently dropping things.
>
> Started: 2026-07-19 · Target: **ICRA 2027 paper deadline, 2026-09-15 (AoE)** ·
> Conference: 2027-05-24 → 2027-05-28 · Fallbacks: RA-L (rolling), IROS 2027 (~March).

---

## 1. Thesis

PyFlyt 2.0 makes **a UAV experiment a single serializable, hashable config tree**:

```
EnvConfig → AviaryConfig → [DroneConfig, ...] → [RotorConfig, LiftingSurfaceConfig, ...]
```

A vehicle is *data*, not code. A hexacopter is a `MultirotorConfig` with six `RotorConfig`s;
a tiltrotor is rotors + gimbals + lifting surfaces in one config. From that follows:

- **Declarative vehicle description → simulator + RL environment, for free.**
- **Domain randomization complete by construction** — configs are the *only* input to
  vehicle construction, so sampling over config fields randomizes everything.
- **Exact reproducibility** — `config.hash` (stable SHA-256 over sorted `model_dump()`)
  identifies an experiment.

This is the paper's claim. No competing simulator (gym-pybullet-drones, Aerial Gym,
OmniDrones, RotorPy) has this as its core abstraction; it amplifies PyFlyt's existing
differentiator (heterogeneous vehicles in one physics world).

Breaking changes from 1.0 are **explicitly acceptable**. There is no compatibility shim.

## 2. Part A — Packaging & tooling (uv)

Everything declarative, nothing by convention or readme-instruction.

- [x] `uv.lock` committed; dev deps moved to PEP-735 `[dependency-groups]`; workflow is
      `uv sync` / `uv run pytest`.
- [x] `requires-python = ">=3.10"`; CI matrix 3.10–3.13 via `astral-sh/setup-uv`.
- [x] Drop the `numpy < 2.0.0` pin — locked to numpy 2.4.6; local test suite green.
- [x] pybullet build wrinkle: no manylinux wheels; its sdist build detects numpy at build
      time, and uv's build isolation would hide numpy → silent loss of the fast numpy
      camera path. Solved with `[tool.uv.extra-build-dependencies] pybullet = ["numpy"]`
      (cleaner than disabling isolation, but **experimental in uv 0.8.x** — revisit if uv
      changes the API). Verified locally: `pybullet.isNumpyEnabled() == 1`. Readme's
      "install numpy and wheel first" hack replaced with uv instructions.
- [x] Replace black/isort/flake8/pyupgrade/pydocstyle with **ruff** (lint + format,
      google-convention pydocstyle). Kept pyright and codespell. Whole repo reformatted;
      version bumped to `2.0.0.dev0`.
- [x] CI: `linux-test.yml` uses uv end-to-end; `build-publish.yml` builds with `uv build`;
      workflows also trigger on the `v2` branch.
- [x] `pydantic >= 2.10, < 3` added as a **core** dependency (locked: 2.13.4).

## 3. Part B — Config instance pattern

Ported near-verbatim from the eluve-py2 pattern (`libs/base/config.py`,
`libs/base/auto_variant.py`, `libs/base/hashing.py` there are the reference
implementations):

- `ClassConfig(BaseModel)` with abstract `.instantiate()` and a `.hash` cached property.
- `ClassInstance(ABC)` whose `__init__` takes exactly its config.
- Per-domain base configs with `__registry__: ClassVar[dict[str, type]]`, a `variant`
  field **auto-derived from the class name** in `__init_subclass__`
  (`MultirotorConfig` → `"multirotor"`), and a `__new__` that dispatches
  `BaseConfig(variant="x", ...)` to the right subclass.
- Polymorphic fields via `AnyVariant = Annotated[SerializeAsAny[Base],
  BeforeValidator(resolver)]`, with `if TYPE_CHECKING:` aliasing to the plain base class
  for pyright.
- `_registry.py` import-trigger modules per domain.
- Strict field types (`StrictStr`, `StrictInt`, `StrictBool`, `StrictFloat`,
  `Literal[...]`); **`model_validator(mode="after")` is the only validator mechanism**.

### Two deliberate deviations from eluve-py2

1. **`instantiate()` takes a context.** Components need runtime handles that must never
   live in a config (they'd break serialization/hashing):

   ```python
   class DroneContext(NamedTuple):          # runtime-only, never serialized
       p: bullet_client.BulletClient
       uav_id: int
       physics_period: float
       np_random: np.random.Generator

   class ComponentConfig(ClassConfig):
       def instantiate(self, ctx: DroneContext) -> ComponentInstance: ...
   ```

2. **Configs hold plain Python; instances hold numpy.** Config fields are
   `tuple[float, float, float]` etc. The `np.array` boxing currently smeared across every
   drone constructor happens exactly once, in each component's `__init__`. Every
   scattered `assert` in `core/abstractions/*.py` becomes a `model_validator` (can't be
   stripped by `-O`, gives real error messages).

### What this kills from 1.0

| 1.0 | 2.0 |
| --- | --- |
| Per-vehicle ad-hoc YAML schemas (`cf2x.yaml`, `rocket.yaml`, …) | Canonical vehicles are Python config constants (e.g. `QUADX_CF2X`); YAML/JSON optional via `Config.model_validate(...)` — one generic loader for every vehicle type |
| Folder-name == URDF == YAML == `drone_model` convention | Explicit `urdf_path` field (URDF stays: geometry/inertia belong there) |
| `drone_type_mappings` string dict | `__init_subclass__` auto-registration; custom UAV = `MyDroneConfig` + `MyDrone` pair |
| Sign conventions / motor maps baked into `QuadX` Python | `RotorConfig` list with per-rotor position, thrust unit, spin sign; mixer derived from geometry |
| `assert` / `warnings.warn` / `ValueError` scattered across ~7 files | `model_validator`s on configs (e.g. allocation-matrix rank check for controllability) |
| `Aviary(BulletClient)` inheritance leaking pybullet's API | `Aviary` **owns** a `BulletClient` (`aviary.client`) |
| `drone_options` dicts mutated by envs | Env configs nest `AviaryConfig` nest `AnyDroneConfig` |

### Sketch (target API)

```python
class RotorConfig(ComponentConfig):
    position: Vec3
    thrust_unit: Vec3 = (0.0, 0.0, 1.0)
    thrust_coef: PositiveFloat
    torque_coef: float                  # sign = spin direction
    max_rpm: PositiveFloat
    tau: PositiveFloat = 0.01
    noise_ratio: NonNegativeFloat = 0.0

class MultirotorConfig(DroneConfig):    # variant auto-derives to "multirotor"
    rotors: list[RotorConfig]
    mixer: MixerConfig | None = None    # derived from rotor geometry if None
    control_surfaces: list[LiftingSurfaceConfig] = []   # → quadplane / VTOL
    controller: CascadedPIDConfig = CascadedPIDConfig()

    @model_validator(mode="after")
    def check_controllability(self) -> Self: ...

env = Aviary(drones=[QUADX_CF2X.with_pose(pos=(0, 0, 1)), FixedwingConfig(...)])
```

### Checklist

- [x] `PyFlyt/base/`: `config.py`, `auto_variant.py`, `hashing.py`, `types.py` + 27
      kernel tests (registration, dispatch, round-trips, hashing, ABC enforcement).
      Three improvements over the eluve original: `__variant_family__ = True` hoists the
      per-domain boilerplate into `ClassConfig`; polymorphic `resolve()` classmethod;
      `UnitVec3` self-normalizing type. Numeric fields are deliberately lax (int→float
      coercion) — strictness is for str/bool; see `base/types.py` docstring.
- [x] Component configs + instances (`PyFlyt/core/components/`): per-item **Spec**
      (plain pydantic) + plural **Config** (variant family member) + vectorized
      **Instance**; `DroneContext` carries runtime handles. All five 1.0 components
      ported (Rotors/Motors, LiftingSurfaces, BoringBodies, Boosters, Gimbals), each
      verified numerically exact vs 1.0 over 50–60 seeded steps. Camera and PID
      deliberately deferred to the drone layer: PID is pure math (controller config,
      not a component); Camera is a sensor with a different protocol — decide there
      whether it warrants a future `SensorConfig` family.
- [x] `DroneConfig` family + `DroneInstance` (`PyFlyt/core/vehicles/`): the 1.0
      five-method driver protocol is kept (it IS the Aviary⇄drone contract), but the
      base now owns URDF loading, state estimation, component bookkeeping, custom-
      controller dispatch, and camera capture — all previously copy-pasted per drone.
      Spawn pose lives on the config (full-experiment hashing). `FlightControllerConfig`
      family (cascades as data, `PIDGains`); `MixerConfig` family: `SignMixer` (legacy-
      exact) + `GeometryMixer` (URDF-geometry-derived allocation, rank-checked — the
      "hexacopter from config alone" feature). `CameraConfig` wraps the 1.0 camera.
      Still open: `Gimbals`-as-modulator seam — resolve during Fixedwing/Rocket port.
- [x] Generic `Multirotor` (replaces `QuadX`; cf2x is the `QUADX_CF2X` preset in
      `vehicles/presets.py`): verified **bit-exact** against 1.0 QuadX across all nine
      flight modes over 120-step trajectories with motor noise active, incl. mid-flight
      waypoint changes. GeometryMixer sign-matches the hand-written motor_map on cf2x.
      Deliberate deviation: z-loop PIDs reset on mode change (1.0 carried a stale
      z-integrator across `set_mode` — latent bug, not preserved).
- [x] Port `Fixedwing` (+ free `ACROWING` preset — same schema) and `Rocket`; both
      verified bit-exact vs 1.0 over 120–160-step trajectories with noise active
      (fixedwing: modes −1/0 + mid-flight setpoint change; rocket: ignition
      transitions, throttle sweeps, both gimbal axes). Notable: fixedwing's
      `starting_velocity` becomes config; rocket's custom-controller output drives
      the 8-elem actuator `cmd` directly (1.0 semantics preserved, documented).
      YAML files stay until `core/drones` + `core/abstractions` die with the env
      migration — legacy classes still read them.
- [x] `AviaryConfig` / composition-based `Aviary` (`core/simulation.py`): one hashable
      config describes the whole simulation; `Aviary` owns `.client` (delegation as
      the migration escape hatch); verified bit-exact vs the 1.0 Aviary, including a
      **heterogeneous quadx+fixedwing+rocket fleet** and polymorphic JSON round-trip
      of the full tree. `WindFieldConfig` family added (`core/wind/`).
- [x] `Randomizer` (`base/randomize.py`): base config + dotted-path (`*` wildcard)
      distribution rules → sampled configs; distributions are a variant family
      (serializable, hashed). DR proven complete-by-construction: a sampled config's
      live drone carries the sampled physics. Unmatched paths raise at construction.
      32 tests.
- [~] Custom-UAV example + test rewritten on the new pattern (`rocket_brick`) — in
      flight; proves a user defines a new vehicle with zero central registration.

## 4. Part C — Vehicles, physics, environments

Ordered by impact ÷ effort.

### Tier 1 — falls out of the redesign (do all)

- [ ] **Generic multirotor**: quad (+/x), hexa, octo, tri, coax purely from `RotorConfig`
      lists. Zero new physics.
- [ ] **Tiltrotor / quadplane VTOL**: `Gimbals` + rotors + `LiftingSurfaces` compose; the
      unused `quadplane` URDF already exists in `models/`. Transition-flight tasks.
- [ ] **Opt-in fidelity components** (each ~small, each a citable known model — the
      paper's fidelity section):
  - [ ] Ground effect (Cheeseman–Bennett)
  - [ ] Rotor drag / blade flapping (Faessler et al. linear rotor-drag model)
  - [ ] Battery voltage sag
  - [ ] (First-order motor dynamics: already exists, keep)
  - [ ] **Fix the 1.0 motor-noise bug** (deliberately preserved during the
        equivalence-locked ports): `np_random.normal(*throttle.shape)` passes the
        motor count as the *mean* — a single biased scalar shared across motors,
        not per-motor zero-mean noise. Fix to
        `np_random.normal(size=throttle.shape)` once envs are on 2.0 and
        bit-equivalence with 1.0 is no longer the gate. Same bug exists for
        booster noise — audit all `normal(*x.shape)` call sites.

### Tier 2 — one new physics primitive each (all three in scope per D1)

- [ ] **Airship/blimp**: `Buoyancy` component (constant force + drag + gimballed
      thrusters). Cheap; visually distinctive in figures.
- [ ] **Rotor-failure quadcopter**: fault injection via DR over `RotorConfig`; hot topic,
      trivial given the config pattern, best demo of the thesis.
- [ ] **Glider/soaring** via wind-field API (thermals) — exercises `WindFieldClass`,
      which is currently half-dead (empty string registry at `aviary.py:272`).
      *First cut candidate if the schedule bites — see §7.*

### Out of scope for 2.0

Helicopters (cyclic/collective + flapping is a project of its own), underwater, flapping
wing.

### Environments

- [x] Rebase all 8 gym envs on config-driven construction. Every env builds from
      `AviaryConfig`; QuadX/Fixedwing/Rocket bases take a `drone_config` + optional
      `Randomizer` (env-level DR/morphology hook). Legacy camera `drone_options`
      translated to `CameraConfig` for vision envs. Full suite 365 passing; all envs
      behaviourally equivalent to 1.0 (composed from already-bit-exact pieces). Fixed
      two pre-existing bugs that left QuadX-Gates fully broken on master (URDF path +
      camera coupling); added a Gates regression test.
- [ ] Hover/waypoint task definitions generalized across morphologies.
- [ ] New per-vehicle tasks: VTOL transition; + tasks for the two Tier-2 vehicles.
- [x] DR exposed at the env level via `Randomizer` (env `randomizer=` kwarg, sampled
      per reset).
- [x] PettingZoo envs: both (`MAQuadXHoverEnv`, `MAFixedwingDogfightEnv`) migrated onto
      config-driven fleet construction (per D2). Bit-exact vs 1.0 fleets (max diff 0.0);
      per-agent independent DR draws; 84 PZ tests pass. Dogfight keeps ACROWING,
      world_scale 5.0, the downing hook, and the 20 m/s launch velocity.
- [x] Retire the entire 1.0 stack (`core/aviary.py`, `core/drones/`, superseded
      `core/abstractions/*`, `test_core.py`, `tests/custom_uavs/`). Done in 3 phases:
      (B) 2.0 tests re-anchored on **golden fixtures** captured from the 2.0 stack
      (`tests/golden/`, byte-deterministic, shared rollout helpers) — the equivalence
      proof stays in git history; (A) the 4 genuinely-reused primitives relocated to 2.0
      homes (`PID`→controllers/_pid_impl, `Camera`→vehicles/_camera_impl,
      `ControlClass`→controllers/base, `WindFieldClass`→wind/base); (C) legacy deleted,
      `core/__init__` now exports the 2.0 `Aviary`/`AviaryConfig`, `test_camera` ported.
      Suite 356 green, pyright 0/0. **The codebase is now a single config-driven stack.**
- [x] Rewrote all 10 `examples/core/` on the 2.0 API; dropped the 1.0 `rocket_brick.py`.
      Each runs clean headless. 08 showcases a heterogeneous fleet in one line; 07 the
      register-free custom UAV.
- [ ] Docs (`docs_source/`) still reference the 1.0 API/classes — regenerate (manual
      Sphinx build per workflow). Last 1.0-era reference in the repo. Deferred; not a
      blocker for Part C.

> **MILESTONE (2026-07-25): the whole 2.0 stack is load-bearing.** kernel → components →
> vehicles → composed Aviary → all 8 gym + 2 PZ envs → DR → custom-UAV path, every layer
> verified bit-exact against 1.0. The 1.0 code is now dead weight with no consumers.

### Paper experiments

- [ ] Flagship: **one benchmark suite, N morphologies, shared tasks + DR**, PPO/SAC
      baselines.
- [ ] Stretch: morphology-conditioned policy trained across sampled vehicles — the config
      *is* the morphology encoding.
- [ ] Fidelity validation of the Tier-1 physics components against their published models.

## 5. Timeline (weeks from 2026-07-19)

| Weeks | Dates | Work |
| --- | --- | --- |
| 1 | Jul 19–26 | Part A (uv, ruff, CI, py3.10 floor) + `PyFlyt/base/` with tests |
| 2–3 | Jul 26–Aug 9 | Componentize with configs; generic `Multirotor`; port Fixedwing/Rocket; kill YAML |
| 3–4 | Aug 2–16 | Tier-1 physics; VTOL; two Tier-2 vehicles |
| 4–5 | Aug 9–23 | Env rework, DR API, new tasks; docs |
| 5–7 | Aug 16–Sep 6 | Baseline training + benchmarks (**start early — GPU-hours are the schedule risk**) |
| 7–8.5 | Aug 30–Sep 15 | Paper writing, figures, ablations |

Weeks overlap deliberately; training runs while writing.

## 6. Repo & release strategy

Per D3: development happens on a long-lived `v2` branch; 1.0 stays releasable on
`master` (it has PyPI users and `build-publish.yml` triggers on master). Merge
`v2` → `master` at release; version `2.0.0`.

## 7. Scope-cut order

If the schedule slips, cut in this order — **never** the config architecture (it is the
thesis):

1. Morphology-conditioned policy (stretch experiment)
2. Glider/soaring (third Tier-2 vehicle — added as scope expansion in D1)
3. Airship or rotor-failure quadx (down to one Tier-2 vehicle)
4. Reduce baseline algorithm count (keep one of PPO/SAC everywhere)
5. Slip venue: RA-L / IROS 2027

## 8. Decision log

### Open

*(none)*

### Resolved

- **2026-07-19 — D1 — Tier-2 vehicles: all three** (airship, rotor-failure quadx,
  glider/soaring). Deliberate scope expansion beyond the recommended two; glider is the
  designated first cut in §7. (Jet)
- **2026-07-19 — D2 — PettingZoo envs: migrate both** onto config-driven
  construction. (Jet)
- **2026-07-19 — D3 — Repo strategy: long-lived `v2` branch**; master stays 1.0 until
  release. (Jet)

- **2026-07-19 — Breaking changes**: 2.0 breaks 1.0 freely; no compat shims. (Jet)
- **2026-07-19 — Pydantic becomes a core dependency**; config pattern follows eluve-py2's
  `ClassConfig`/`ClassInstance`/auto-variant design with the two deviations in §3. (Jet)
- **2026-07-19 — uv for install & deps.** (Jet)
- **2026-07-19 — Paper target: ICRA 2027** (deadline 2026-09-15). (Jet)
