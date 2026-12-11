

<!-- Source: .ruler/AGENTS.md -->

# PyFlyt

UAV flight simulator on PyBullet with Gymnasium and PettingZoo environments for reinforcement learning research. This branch is 2.0: every configurable thing is a typed, immutable pydantic config that instantiates a live object. 2.0 breaks the 1.0 API and ships no compatibility layer.

## Shared Skills (Ruler)

Agent instructions and skills have one source: `.ruler/`. Edit `.ruler/AGENTS.md` and `.ruler/skills/`, then run `make ruler`.

Ruler generates `CLAUDE.md`, `AGENTS.md`, `.github/copilot-instructions.md`, and the per-agent skill directories (`.claude/skills/`, `.agents/skills/`, `.cursor/skills/`, `.gemini/skills/`, `.github/skills/`). Do not edit those generated copies; the next `make ruler` overwrites them. The generated files are committed, and CI fails when they are stale. Commit the source and the regenerated output together.

Skills: `/fanout-gardener` (`.ruler/skills/fanout-gardener/`) finds and reverts code-pattern drift against the pattern library named under Core Architecture.

## Quick Start

- `make install`: `uv sync` (package and dev dependencies)
- `make test-fast`: the fast test tier, headless; the inner-loop gate
- `make test`: the full test suite, headless; the pre-merge gate
- `make format`: the full pre-commit gate (ruff, codespell, pyright, import layers, drift ratchet)
- `make typecheck`, `make lint-imports`, `make drift`: one part of that gate alone
- `make help` lists every target.

## Core Architecture

The contract for all PyFlyt code is the pattern library of the `fanout-gardener` skill:

- `.ruler/skills/fanout-gardener/reference/patterns.md`: for each job, the canonical shape, the legit variants, the drift, the rulings (R1-R19) and the **Open** list.
- `.ruler/skills/fanout-gardener/reference/north_star.md`: the exemplar file for each tier, with its skeleton, its known blemishes and the established exceptions.

Read both before you add a config, a component, a vehicle, an env or a test. Copy the exemplar's shape, not its blemishes. An item under **Open** waits for an owner decision; do not add more of it and do not "fix" it in passing. `PYFLYT_V2_PLAN.md` section 2 holds the module map. The rules in short:

**Config -> `.instantiate(ctx)` -> Instance.** The kernel is `PyFlyt/base/`.

- A config is `<Name>Config(ClassConfig)`: typed fields and an `Attributes:` docstring. It is pure, immutable data (`FrozenModel`: frozen, unknown fields rejected) and the only construction input of its instance. To change one, derive a copy with `config.replace({...})`, which validates and keeps every untouched field bit-identical. A nested model takes a model, not a dict: `cfg.replace({"x": cfg.x.replace({...})})`. Do not use `model_copy(update=...)`.
- `instantiate(ctx)` is one line: `return X(self, ctx)`. The instance's `__init__` takes the config and a runtime context. Runtime handles (the simulation, a body id, the random generator) go in a context `NamedTuple` (`DroneContext`, `AviaryContext`), never in a config.
- `config.hash` is a SHA-256 of the canonical `model_dump()` (`PyFlyt/base/hashing.py`). Every config round-trips through `model_dump_json()` with its value, its hash and its concrete classes; `tests/test_serialization.py` checks this for every preset, family member and env config it discovers.

**Fields and validation.** Field types come from `PyFlyt/base/types.py`: `Strict*` for bool, str and int ids; lax floats and `Vec3` tuples for physical quantities; `UnitVec3` for directions; `FrozenSequence[T]` for a sequence (it stores a tuple; do not declare a `list` field; `tuple[T, ...]` only where the field needs a `()` default, `DroneConfig.mode_controllers`). A single-field constraint is a type alias. A cross-field invariant is a `@model_validator(mode="after")` named `_check_*` that raises `ValueError`. Do not validate in `instantiate`, in `model_post_init`, or by `assert`.

**Variant families.** A root config that sets `__variant_family__ = True` gets a registry and a `variant` field; each subclass registers under a string derived from its class name (`MultirotorConfig` -> `"multirotor"`). See `PyFlyt/base/auto_variant.py`.

- `__registry_module__` names a `_registry.py` that imports every member. When you add a member in a new module, add its import there.
- Build a member directly (`RotorsConfig(...)`); a family root cannot be constructed. Load serialized data with `Root.resolve(data)` (`ClassConfig.resolve(data)` finds the family by `variant`). `Root.model_validate(data)` raises.
- A field that accepts any member is annotated with an `Any*Config` alias:

```python
if TYPE_CHECKING:
    AnyDroneConfig = DroneConfig
else:
    AnyDroneConfig = AnyVariant(DroneConfig)
```

The family roots are `ComponentConfig`, `DroneConfig`, `MixerConfig`, `FlightControllerConfig`, `ModeControllerConfig`, `WindFieldConfig` and `DistributionConfig`.

**Components** (`PyFlyt/core/components/`, exemplar `boosters.py`). Three classes per module: a `<Thing>Spec` for one physical element, a plural `<Things>Config(ComponentConfig)` that holds `FrozenSequence[<Thing>Spec]`, and a plain-noun instance (`Boosters`) that stacks the specs into `(n, ...)` numpy arrays once, in `__init__`. Mutable state is created in `reset()`. A component acts on the simulation only through `self.ctx.p`, typed by the `SimulationHandle` protocol (`components/base.py`).

**Vehicles** (`PyFlyt/core/vehicles/`, exemplar `airship.py`). A `DroneConfig` subclass nests component configs; the `DroneInstance` calls `config.x.instantiate(self.drone_ctx)` and appends each component to `self.components`. Ready-made configs are builder functions in `presets.py` (`quadx_cf2x()`), each with an `UPPER_SNAKE` value beside it (`QUADX_CF2X`). A flight controller is a `FlightControllerConfig` with its gains as `PIDConfig` data. A custom flight mode is a `ModeControllerConfig` listed in `DroneConfig.mode_controllers`. The camera is a `CameraConfig` field of the vehicle config.

**Simulation and wind.** `AviaryConfig` (`PyFlyt/core/simulation.py`) is the root of the config tree; `AviaryConfig(...).instantiate(np_random=...)` returns the `Aviary`. The `Aviary` owns the PyBullet client: raw PyBullet calls are `aviary.client.X`, and the `Aviary` forwards nothing by `__getattr__`. A wind model is a `WindFieldConfig` member (`PyFlyt/core/wind/models.py`) set as `AviaryConfig.wind`.

**Randomness.** One `np.random.Generator` is passed in explicitly (`np_random`, `ctx.np_random`). No `RandomState`, no module-level `np.random.*`, no unseeded generator in library code (the one exception is the fallback of `Aviary.__init__`). `Randomizer` (`PyFlyt/base/randomize.py`) maps dotted field paths to distribution configs and samples a new validated config:

```python
rand = Randomizer(base=QUADX_CF2X, rules={"rotors.rotors.*.max_rpm": ScaledConfig(low=0.9, high=1.1)})
sampled = rand.sample(np_random)  # a new MultirotorConfig
```

**Envs** (`PyFlyt/env_base/`, `PyFlyt/gymnasium_envs/`, `PyFlyt/pettingzoo_envs/`; exemplars `gymnasium_envs/quadx_envs/quadx_waypoints_env.py` and `pettingzoo_envs/ma_base_env.py`). `PyFlyt.env_base` holds what both env packages share and imports neither env API: `BaseEnvConfig` and `EnvConfig` (`env_config.py`), the info models and reset options (`env_payloads.py`), the QuadX and airship action bounds (`action_bounds.py`) and the task handlers (`utils/`). Import shared names from `PyFlyt.env_base`; the env packages do not re-export them.

- Every env has one config class on the tree `BaseEnvConfig` -> `EnvConfig` (Gymnasium) or `MAEnvConfig` (PettingZoo) -> family config -> task config, with one vehicle slot, `vehicle_pool`: a non-empty tuple of vehicle configs and `Randomizer`s. Each episode flies one entry (no random draw for a one-entry pool), and a `Randomizer` entry is sampled. Write one vehicle as `vehicle_pool=(HEX_X,)`. An env takes `config` and `render_mode` and nothing else; `XEnvConfig().instantiate(render_mode)` builds it. The env passes `config` through `checked_env_config(config, XEnvConfig)`, which raises `TypeError` on any other type. The env sets the spawn pose: every vehicle of `vehicle_pool` keeps the default pose.
- The common bases `PyFlytBaseEnv` and `MAPyFlytBaseEnv` own `reset` and `step`. A task env overrides hooks (`reset_task`, `compute_state`, `compute_term_trunc_reward`, or the `*_by_id` hooks), never `reset` or `step`.
- A task env never imports or subclasses another task env (R20); shared logic goes in the family base or a `*_base_env.py` module, and an id with other defaults registers a private entry point in `gymnasium_envs/__init__.py` that builds its env with the id's default config when `config is None` (no `kwargs` in `register`). A hook that returns config (`sample_drone_config`, `scene_obstacles`, ...) writes no task state; set that in `reset_task` (R21). A non-trivial default is a preset in `presets.py` (a vehicle or a vehicle pool) or a private `_default_<field>()` builder in the config's module (R22).
- Info is a typed model (`EnvInfo` and its subclasses, `env_base/env_payloads.py`) set through attributes and dumped to a `dict` only at the env API boundary. Reset options are a `ResetOptions` subclass; an unknown key raises in a Gymnasium env and is ignored in a PettingZoo env (`parse_known_reset_options`; PettingZoo's `parallel_api_test` requires it).

**Layers.** Imports go one way: `PyFlyt.base` <- `PyFlyt.core` <- `PyFlyt.env_base` <- {`PyFlyt.gymnasium_envs`, `PyFlyt.pettingzoo_envs`}; the two env packages are independent siblings and never import each other, and `PyFlyt.env_base` imports neither Gymnasium nor PettingZoo. Inside `core`: wind and components <- vehicles <- simulation. `PyFlyt.base` imports no simulator and no env API. The contracts are in `pyproject.toml` under `[tool.importlinter]`.

## Repository Map

| Path | Contents |
| --- | --- |
| `PyFlyt/base/` | Config kernel: `config.py`, `auto_variant.py`, `hashing.py`, `randomize.py`, `types.py` |
| `PyFlyt/core/components/` | Physics elements: motors, lifting surfaces, boring bodies, boosters, gimbals, buoyancy; `base.py` holds `SimulationHandle` and `DroneContext` |
| `PyFlyt/core/vehicles/` | Vehicle configs and instances (multirotor, fixedwing, quadplane, rocket, airship), `presets.py`, `camera.py`, `controllers/` |
| `PyFlyt/core/wind/` | Wind field family: `base.py`, `models.py` |
| `PyFlyt/core/simulation.py` | `AviaryConfig`, `Aviary` |
| `PyFlyt/env_base/` | What both env packages share: `env_config.py`, `env_payloads.py`, `action_bounds.py`, `utils/` (waypoint, moving platform, tether, rotor fault handlers) |
| `PyFlyt/gymnasium_envs/` | `base_env.py`, one package per vehicle family, registration in `__init__.py`, `utils/` (pole handler, waypoint space, `FlattenWaypointEnv`) |
| `PyFlyt/pettingzoo_envs/` | `ma_base_env.py`, one package per vehicle family |
| `PyFlyt/models/` | URDFs and meshes, shipped as package data |
| `tests/` | `test_*.py`, `conftest.py` (tiers, headless guard), `tiers.py`, the golden fixtures in `tests/golden/` |
| `examples/core/` | Numbered example scripts; `tests/test_examples.py` runs each one |
| `tools/` | Generator scripts (vehicle URDFs, the JSON example experiment), `benchmark.py`, docs checks, `docs_site.py` (the versioned docs site) |
| `precommit/` | `check_drift.py` (the drift ratchet) and its baseline `drift_allowlist.json` |
| `docs_source/` | Documentation source, excluded from ruff; the built HTML is on the `gh-pages` branch, not on `v2` |
| `CHANGELOG.md`, `MIGRATION.md` | User-visible changes; the map from every 1.0 name to its replacement |
| `PYFLYT_V2_PLAN.md` | Living plan, architecture map and decision log |

## Development Workflow

**Environment.** uv manages the environment and the lock file; the dev tools are in the `dev` dependency group in `pyproject.toml`. Run every tool with `uv run ...`. Python 3.10 is the minimum version, so do not use newer syntax.

**The gate.** `make format` runs `.pre-commit-config.yaml` on all files, and CI runs the same. Its parts:

- ruff (rules `E`, `F`, `I`, `UP`, `D`, `C90`), ruff-format and codespell.
- pyright, as `uv run pyright` from the project environment so that it sees the installed dependencies (`make typecheck`). It checks `PyFlyt/` and `tests/` in `standard` mode and `PyFlyt/base` in `strict` mode.
- import-linter, as `uv run lint-imports` (`make lint-imports`): the layer contracts above.
- The drift ratchet, `precommit/check_drift.py` (`make drift`). It counts banned shapes in `PyFlyt/` (`Any`, `dict[str, Any]`, mutable defaults, `*args` / `**kwargs`, bare suppressions, a plain `BaseModel`, `model_copy(update=)`, module-level `np.random`, an unseeded `default_rng()`, bare `np.ndarray`) against the baseline in `precommit/drift_allowlist.json`. Each count must equal its baseline: when a count falls, lower the baseline in the same change (the hook prints the number). If the hook fails, give the code a real type or shape; raise a baseline only for a ruled exception, with its reason.

Do not add `# type: ignore`, a bare `# noqa`, or a `# pyright: ignore` with no rule.

**Docstrings.** Google style, enforced by ruff rule `D`. Each module, class and function needs one. Match the existing form: `name (type): description` in `Args:` and `Attributes:`.

**Tests.** Two tiers, both in parallel (`pytest-xdist`):

- `make test-fast` is the inner-loop gate. It passes `--fast`, which deselects tests marked `slow`. Run it after each change.
- `make test` is the pre-merge gate. It runs the full suite. Run it before you hand work over.
- `uv run pytest tests/test_<name>.py` runs one file. Add `--fast` for the fast tier or `-n auto` for parallel.

Mark a new test `@pytest.mark.slow` if it takes more than about one second. For a parametrized sweep, keep a few representative parameters fast with `slow_except` from `tests/tiers.py`, or mark the others with `pytest.param(..., marks=pytest.mark.slow)`. Markers are strict: register a new one in `pyproject.toml`.

A behaviour that waits for an owner decision has a test marked `@pytest.mark.xfail(strict=True, reason="owner decision: ...")` that states the expected behaviour. Do not delete such a test; remove the mark when the behaviour is fixed.

**Tests are headless.** No test opens a window: without `--gui`, a guard in `tests/conftest.py` makes any GUI-mode PyBullet connection raise. A test that needs the PyBullet GUI has `@pytest.mark.gui` and runs only with `--gui`. Never pass `render=True` or `render_mode="human"` in an unmarked test. On Linux, the make targets wrap pytest in `xvfb-run` when it is installed, and CI does the same and passes `--gui`. Xvfb does not work for PyBullet on macOS, so do not pass `--gui` there unless you want windows to open. Camera and `rgb_array` tests do not need a display: a `DIRECT` client renders in software.

**Golden fixtures.** `tests/golden/data/*.npz` are frozen, seeded reference trajectories. Tests re-run the rollout functions in `tests/golden/rollouts.py` and compare with the fixtures. The capture script and the tests import the same rollouts, so they cannot drift.

- Every platform, CI included, compares floats with `rtol=atol=1e-11`; integer and bool arrays, shapes, dtypes and keys must match exactly. Bitwise float equality holds only on the toolchain that captured the fixtures (measured: GCC 14 on `ubuntu-latest` differs by up to 9.99e-14, macOS arm64 by up to 2.3e-13). Set `PYFLYT_GOLDEN_EXACT=1` to compare bitwise on the capture machine.
- A golden failure means the physics output changed. Find the cause before you touch a fixture. Never loosen the tolerance to hide a regression.
- Recapture only when the change in output is intended, on one machine: `uv run python tests/golden/capture_golden.py` (on headless Linux, add the prefix `xvfb-run -a`). The script rewrites every fixture in `MANIFEST`.
- For a new rollout, add it to `MANIFEST` in `tests/golden/rollouts.py`, capture, and commit the new `.npz` with the test.
- State each recapture and its reason in the commit message.

**Generated files.** `examples/core/13_json_experiment.json` is written by `tools/generate_example_experiment.py`, and the multirotor and airship URDFs by `tools/generate_multirotor_frames.py` and `tools/generate_airship.py`. Change the script and regenerate; do not edit the output.

**Documentation.** The source is `docs_source/` (Sphinx). CI builds it with warnings as errors; the command is in `.github/workflows/docs.yml`:

```bash
uv run --locked --with-requirements docs_source/requirements.txt sphinx-build -W --keep-going -b html docs_source <output dir>
```

The built HTML is not committed on `v2`. GitHub Pages serves the `gh-pages` branch, one folder for each version (`stable/`, `<release>/`, `dev/`). The `deploy` job of `docs.yml` writes it with `tools/docs_site.py`: a push to `v2` updates `dev/`, a release adds its folder and, if it is not a pre-release, replaces `stable/`. `PYFLYT_DOCS_VERSION` (default `dev`) labels a build. `docs_source/build_docs.sh` builds a local preview. Do not commit to `gh-pages` by hand.

**Changelog.** Add a line to `CHANGELOG.md` under the unreleased version for every change that a user can notice. If the change breaks an API, also add a row to `MIGRATION.md`.

## Conventions

- **Models over dicts.** Structured data that crosses a function boundary is a pydantic model, not a `dict` or a bare tuple of unrelated fields.
- **No `**kwargs` passthrough.** Give each `instantiate` and `__init__` an explicit, typed signature. `ClassConfig.instantiate(*args: Any, **kwargs: Any) -> Any` is the one variadic signature, so that family roots can narrow it; do not copy it.
- **No new `Any`.** Give new code a real type: a protocol for a handle, `object` plus a narrowing helper for an untyped tree, `FloatArray` / `IntArray` / `BoolArray` for arrays.
- **No backwards-compatibility shims for 1.0.** 2.0 is a clean break. Do not add aliases, deprecated wrappers or fallback code paths for the 1.0 API.
- **Invariants are validators.** Put construction checks in `model_validator(mode="after")` or a field type, not in `assert` statements. A hot-path `assert` on a per-step command is the one accepted use.
- **Configs never hold runtime state.** No numpy arrays, physics clients or random generators in a config.
- Prefer the simple solution. If a request leads to a worse design, say so.
