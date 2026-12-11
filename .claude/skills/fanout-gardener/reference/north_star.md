# North star — the shapes drift is measured against

"Consistent with the repo" means consistent with **these files**. Each is the
best exemplar of its tier, so its shape is the one other code converges on.
When a reviewer proposes a revert, the target shape is a shape that exists here
or in `patterns.md`, cited by `file:line`.

This page is the *model*; `patterns.md` is the *catalogue* — job by job, with
legit variants, the rulings, and the open list. Read both.

No exemplar is perfect. Each tier lists its **blemishes**: shapes in the
exemplar that the rulings call drift or open. Never cite a blemish as the
north-star shape, and never copy one. The blemish tables are a snapshot: the
census on the north-star files (`SKILL.md`, `--survey` step 5) is the current
list, and a blemish it no longer prints is gone.

Line numbers were pinned on 2026-12-10 against the working tree of branch `v2`,
after the 2.0 migration finished. Every citation names its symbol: if a line
has moved, find the symbol; if the file no longer matches this page, trust the
file and say so in `notes`. `scripts/measure_drift.py` counts north-star usage
as `ns=` from `NORTH_STAR_GLOBS`; keep those globs and this page in step.

Exemplars re-picked on 2026-12-10:

| tier | was | is | why |
|---|---|---|---|
| 0 kernel | `PyFlyt/base/randomize.py` | unchanged | its two old blemishes are gone (`model_post_init` is now a `_check_*` validator; `sample` takes `object`, not `Any`) |
| 1 component | `PyFlyt/core/components/boosters.py` | unchanged | still the only module with the full triple, a cross-field validator and resettable state |
| 2 vehicle | `PyFlyt/core/vehicles/airship.py` | unchanged | every vehicle nests now; the airship is still the smallest complete one, with no census line |
| 3 Gymnasium env | `PyFlyt/gymnasium_envs/quadx_envs/quadx_waypoints_env.py` | unchanged, now with `gymnasium_envs/base_env.py`, `env_base/env_config.py`, `env_base/env_payloads.py` and `quadx_envs/quadx_waypoints_base_env.py` | the task shows config, hooks and typed info in 95 lines; since 2026-12-11 the task base `QuadXWaypointsTaskEnv`, which `MultirotorWaypointsEnv` shares, is in its own non-task module (R20); the shared modules carry the rest of the shape |
| 4 PettingZoo | `PyFlyt/pettingzoo_envs/fixedwing_envs/ma_fixedwing_base_env.py` | `PyFlyt/pettingzoo_envs/ma_base_env.py`, with the task `PyFlyt/pettingzoo_envs/quadx_envs/ma_quadx_hover_env.py` | `reset` and `step` moved into the common base `MAPyFlytBaseEnv`; the fixedwing base is now a thin action-space layer |
| 5 test file | `tests/test_vehicles_quadplane.py` | unchanged, with `tests/test_serialization.py` for config-tree tests | one blemish left; the serialization suite is the model for discovered, parametrized cases |

---

## Tier 0 — the kernel family: `PyFlyt/base/randomize.py`

With `PyFlyt/base/config.py` (`FrozenModel`, `ClassConfig`, `ClassInstance`),
`auto_variant.py`, `hashing.py`, `types.py` and `_narrowing.py`.

```python
class DistributionConfig(ClassConfig):
    """Family root for scalar sampling distributions. ..."""

    __variant_family__ = True
    __registry_module__ = "PyFlyt.base.randomize"


class BoundedDistributionConfig(DistributionConfig):
    __variant_abstract__ = True

    low: float
    high: float

    @model_validator(mode="after")
    def _check_bounds_ordered(self) -> Self:
        if self.low > self.high:
            raise ValueError(f"`low` must not exceed `high`, got ...")
        return self


if TYPE_CHECKING:
    AnyDistributionConfig = DistributionConfig
else:
    from PyFlyt.base.auto_variant import AnyVariant

    AnyDistributionConfig = AnyVariant(DistributionConfig)


class Randomizer(FrozenModel, Generic[T]):
    base: T
    rules: dict[str, AnyDistributionConfig]

    def sample(self, np_random: np.random.Generator) -> T: ...
```

Why it is the exemplar:

- A whole family in one file: the root `DistributionConfig`
  (`randomize.py:62-71`) with `__variant_family__` and `__registry_module__`,
  members whose variant strings are derived from their class names
  (`UniformConfig`, `randomize.py:142`), an intermediate base marked
  `__variant_abstract__` (`randomize.py:115-126`), and the `Any*Config` alias
  behind `TYPE_CHECKING` (`randomize.py:255-260`).
- Every field-bearing config has an `Attributes:` section in the
  `name (type): description` form.
- A cross-field invariant is a `@model_validator(mode="after")` named
  `_check_*` that raises `ValueError` (`_check_bounds_ordered`,
  `randomize.py:128-139`; `_check_rule_paths_match`, `randomize.py:336`).
- Field types come from `PyFlyt.base.types`, which defines the shared aliases
  once (`types.py:35-41`); a sequence field is `FrozenSequence[T]`
  (`ChoiceConfig.choices`, `randomize.py:240`), stored as a tuple.
- All config data is immutable: `FrozenModel` (`config.py:49-71`) is frozen,
  forbids unknown fields and writes non-finite floats to JSON as constants;
  `config.hash` (`config.py:74`) and `config.replace({...})` (`config.py:86`)
  live there.
- Randomness is an explicit generator argument: `Randomizer.sample(self,
  np_random: np.random.Generator)` (`randomize.py:355`).
- Untyped trees are walked as `object` with `TypeIs` helpers
  (`_narrowing.py:16`), not as `Any`.
- Errors name the class and the fix (`resolve_variant_class`,
  `auto_variant.py:84`).
- Module docstring, then `from __future__ import annotations`
  (`randomize.py:1-38`); the example in the docstring runs as a doctest
  (`tests/test_randomize.py`, `test_module_docstring_example_runs`).

Blemishes (do not copy):

| site | shape | ruling |
|---|---|---|
| `_as_scalar` (`randomize.py:96`) | a guard at use time, where a validator cannot see the base value | R4; legit, `patterns.md` 1.8 |
| the `else:` branch of the alias (`randomize.py:255-260`) | a branch-local import with no cycle to break | R14 |
| `Randomizer.rules: dict[...]` (`randomize.py:334`) | a mutable field on a frozen model | open, `patterns.md` Open 3 |
| `_DumpContainer = Any` (`randomize.py:58`) | an `Any` confined to one alias | legit, `patterns.md` 1.14; in the ratchet baseline |

## Tier 1 — a component: `PyFlyt/core/components/boosters.py`

With `PyFlyt/core/components/base.py` (`SimulationHandle`, `DroneContext`,
`ComponentConfig`, `ComponentInstance`).

```python
class BoosterSpec(FrozenModel):
    """Physical description of a single fueled booster. ...

    Attributes:
        link_id (StrictInt): URDF link ID where this booster's thrust is applied.
        tau (PositiveFloat): first-order ramp time constant, seconds; ...
    """

    link_id: StrictInt
    tau: PositiveFloat
    thrust_unit: UnitVec3 = (0.0, 0.0, 1.0)
    reignitable: StrictBool
    noise_ratio: NonNegativeFloat = 0.0


class BoostersConfig(ComponentConfig):
    boosters: FrozenSequence[BoosterSpec] = Field(min_length=1)

    def instantiate(self, ctx: DroneContext) -> Boosters:
        return Boosters(self, ctx)


class Boosters(ComponentInstance):
    def __init__(self, config: BoostersConfig, ctx: DroneContext) -> None:
        super().__init__(config, ctx)
        boosters = config.boosters
        self.num_boosters = len(boosters)
        self.booster_ids = [b.link_id for b in boosters]
        self.tau = np.array([b.tau for b in boosters])     # constants, stacked once
```

Why it is the exemplar:

- The full triple (R10): a singular `BoosterSpec` (`boosters.py:26`), a
  plural `BoostersConfig(ComponentConfig)` holding
  `FrozenSequence[BoosterSpec] = Field(min_length=1)` (`boosters.py:102-110`),
  and the plain-noun instance `Boosters` (`boosters.py:124`).
- `instantiate` is one line (`boosters.py:112-121`); `__init__` calls
  `super().__init__(config, ctx)` first (`boosters.py:140`).
- Constrained and strict types are imported from `PyFlyt.base.types`, never
  from pydantic (R4).
- Specs are stacked into arrays once, in `__init__` (`boosters.py:144-161`);
  the config holds plain Python values only.
- Mutable state is created in `reset()` (`boosters.py:163`);
  `get_states()` returns a flat array (`boosters.py:177`).
- Runtime handles are reached only through `self.ctx` (`DroneContext`,
  `components/base.py:298`), whose simulation handle is typed by the
  `SimulationHandle` protocol (`components/base.py:67`).
- A cross-field invariant is a `@model_validator(mode="after")` named
  `_check_*` that returns `self` and raises `ValueError` naming the fields in
  backticks (`_check_thrusts_and_masses`, `boosters.py:68-69`).
- Live arrays are annotated `FloatArray`, not `np.ndarray`.

Blemishes (do not copy):

| site | shape | ruling |
|---|---|---|
| `total_fuel_mass`, `max_fuel_rate`, `min_thrust`, `max_thrust` (`boosters.py:59-63`) | plain `float` fields checked by a hand loop in the validator | R4: `NonNegativeFloat` |
| `reset(self, starting_fuel_ratio=1.0)` (`boosters.py:163`) | a `reset` wider than the base signature | legit, `patterns.md` 2.4 |

## Tier 2 — a vehicle: `PyFlyt/core/vehicles/airship.py`

With `PyFlyt/core/vehicles/base.py` (`AviaryHandle`, `AviaryContext`,
`DroneConfig`, `DroneInstance`).

```python
class AirshipConfig(DroneConfig):
    envelope: BuoyancyConfig                    # nested component configs (R3)
    bodies: BoringBodiesConfig
    thrusters: RotorsConfig
    gimbal: GimbalsConfig

    @model_validator(mode="after")
    def _check_gimbal_count(self) -> AirshipConfig:
        ...
        if n_gimbals != n_thrusters:
            raise ValueError(f"`gimbal` must have one gimbal per thruster: ...")
        return self

    def builtin_modes(self) -> Sequence[int]: ...

    def instantiate(self, ctx: AviaryContext) -> Airship:
        return Airship(self, ctx)


class Airship(DroneInstance):
    def __init__(self, config: AirshipConfig, ctx: AviaryContext) -> None:
        super().__init__(config, ctx)
        self.config: AirshipConfig = config

        self.buoyancy: Buoyancy = config.envelope.instantiate(self.drone_ctx)
        self.motors: Motors = config.thrusters.instantiate(self.drone_ctx)

        # aux-state order: ...
        self.components.append(self.buoyancy)
        self.cmd = np.zeros(self.num_actuators)
```

Why it is the exemplar:

- The vehicle config **nests** component configs (`airship.py:51-54`), and
  the instance calls `.instantiate(self.drone_ctx)` on each
  (`airship.py:125-128`). This is the composition shape (R3).
- `_check_gimbal_count` is the canonical cross-field validator
  (`airship.py:56-73`).
- `instantiate` is one line (`airship.py:84-93`); `self.config` is narrowed
  with an annotation, no cast (`airship.py:123`).
- The full driver template: `builtin_modes` (`airship.py:75`), `_reset_hook`
  (`airship.py:141`), `set_mode` through `_select_mode` (`airship.py:146`),
  `update_control` with the control-rate early return and the mode-controller
  cascade (`airship.py:177`), `update_physics` (`airship.py:209`),
  `_component_state_update` (`airship.py:225`).
- Custom flight modes are configs: `DroneConfig.mode_controllers` holds
  `ModeControllerConfig` members, checked against `builtin_modes()` by
  `_check_mode_controllers` (`vehicles/base.py:117`).
- The preset lives in `presets.py`: a builder function returns the config,
  assembled from private builders, and `AIRSHIP_DEFAULT` holds its value
  (`presets.py:416`, `presets.py:453`, `presets.py:495`).
- `measure_drift.py` prints no `HACK` line for this file.

Blemishes (do not copy):

| site | shape | ruling |
|---|---|---|
| the mode-controller shape check in `update_control` (`airship.py:191`) | an `assert` on a controller's output | legit under R11 (a hot-path command check); the block is repeated in every vehicle |
| the `control_hz` check in `DroneInstance.__init__` (`vehicles/base.py:209-215`) | validation at construction of the instance | legit: it needs the runtime `physics_hz` (`patterns.md` 1.8) |
| `self.Id`, `rgbaImg` on `DroneInstance` | camelCase attributes from 1.0 | open, `patterns.md` Open 7 |

Controllers: `PyFlyt/core/vehicles/controllers/quadx_cascade.py` is the model
flight controller (root `FlightControllerConfig` in `controllers/base.py:42`),
with its gains as `PIDConfig` data (`controllers/pid.py:13`). A custom flight
mode follows `ModeControllerConfig` / `ModeController`
(`controllers/base.py:134,173`). A sensor follows `CameraConfig` / `Camera`
(`vehicles/camera.py:29,75`).

The simulation root: `AviaryConfig` / `Aviary` in `PyFlyt/core/simulation.py`
(`simulation.py:61,93`). The `Aviary` is a `ClassInstance` that owns
`self.client` and has no `__getattr__`. A wind model follows
`ConstantWindConfig` / `ConstantWind` (`PyFlyt/core/wind/models.py:26,47`).

## Tier 3 — a Gymnasium task env: `PyFlyt/gymnasium_envs/quadx_envs/quadx_waypoints_env.py`

With `PyFlyt/env_base/env_config.py` (`BaseEnvConfig`, `EnvConfig`),
`PyFlyt/env_base/env_payloads.py` (`EnvInfo`, `ResetOptions`),
`PyFlyt/gymnasium_envs/base_env.py` (`PyFlytBaseEnv`),
`quadx_envs/quadx_base_env.py` and the task base
`quadx_envs/quadx_waypoints_base_env.py` (`QuadXWaypointsTaskEnv`).

```python
class QuadXWaypointsEnvConfig(QuadXEnvConfig):
    sparse_reward: StrictBool = False
    waypoints: WaypointHandlerConfig = WaypointHandlerConfig()
    flight_dome_size: PositiveFloat = 5.0

    def instantiate(self, render_mode: None | RenderMode = None) -> QuadXWaypointsEnv:
        return QuadXWaypointsEnv(self, render_mode)


# quadx_waypoints_base_env.py: not a task env, so both task envs may import it (R20)
class QuadXWaypointsTaskEnv(QuadXBaseEnv[WaypointObs, QuadXConfigT, QuadXInfoT]):
    def __init__(self, config: QuadXConfigT, render_mode: None | RenderMode,
                 info_type: type[QuadXInfoT], waypoints: WaypointHandlerConfig) -> None:
        super().__init__(config=config, render_mode=render_mode, info_type=info_type)
        self.waypoints = waypoints.instantiate(WaypointContext(...))
        self.observation_space = self.waypoints.observation_space(self.combined_space)

    def reset_task(self) -> None:
        self.waypoints.reset(self.aviary, self.np_random)

    def compute_state(self) -> None: ...


# quadx_waypoints_env.py: the task env imports the task base, no other task env
class QuadXWaypointsEnv(QuadXWaypointsTaskEnv[QuadXWaypointsEnvConfig, WaypointEnvInfo]):
    def __init__(self, config: None | QuadXWaypointsEnvConfig = None,
                 render_mode: None | RenderMode = None) -> None:
        config = checked_env_config(config, QuadXWaypointsEnvConfig)
        super().__init__(config=config, render_mode=render_mode,
                         info_type=WaypointEnvInfo, waypoints=config.waypoints)

    def compute_term_trunc_reward(self) -> None:
        self.compute_base_term_trunc_reward()
        if not self.config.sparse_reward:
            ...
        if self.waypoints.target_reached:
            self.info.env_complete = self.waypoints.all_targets_reached
```

Why it is the exemplar:

- One config per env on the `EnvConfig` tree (`quadx_waypoints_env.py:17-41`,
  `env_config.py:33,148`); the env takes the config and the render mode and
  nothing else, and `checked_env_config` turns `None` into the default config
  and rejects any other type (`quadx_waypoints_env.py:53-72`).
- The task overrides hooks only: `reset_task` (`quadx_waypoints_base_env.py:58`),
  `compute_state` (`quadx_waypoints_base_env.py:62`), `compute_term_trunc_reward`
  calling the base first and gating dense shaping on `sparse_reward`
  (`quadx_waypoints_env.py:74-95`). `reset` and `step` belong to
  `PyFlytBaseEnv` (`base_env.py:162,438`).
- The task env is isolated from the other task envs (R20): it imports its
  family base and the task base, never another task env module
  (`tests/test_env_isolation.py`).
- A task shared by sibling envs lives once, on a public generic task base in
  a module that is not a task env (`QuadXWaypointsTaskEnv`,
  `quadx_waypoints_base_env.py:23`): it holds the shared `__init__` block,
  `reset_task` and `compute_state`; each env keeps its own
  `__init__(config, render_mode)`, `checked_env_config`, info type and
  `compute_term_trunc_reward` (`MultirotorWaypointsEnv` is the other user).
  The two configs stay separate, so neither env accepts the other's config.
- The hooks that return config write no task state (R21); the waypoints are
  drawn in `reset_task`, after the simulation is built.
- A reusable task feature is a handler with its own config and context
  (`WaypointHandlerConfig`, `quadx_waypoints_base_env.py:50-56`).
- Info is a typed model set through attributes (`self.info.env_complete`,
  `quadx_waypoints_env.py:94`) and dumped once, at the API boundary
  (`EnvInfo.to_info`, `env_payloads.py:44`).
- All sampling goes through gymnasium's seeded `self.np_random`.
- The base builds the simulator from the config tree each episode:
  one entry of `vehicle_pool` (sampled if it is a `Randomizer`), `.with_pose(...)`,
  `AviaryConfig(...).instantiate(np_random=self.np_random)`
  (`base_env.py:182-225`).

Blemishes (do not copy):

| site | shape | ruling |
|---|---|---|
| `self.truncation \|= self.waypoints.all_targets_reached` (`quadx_waypoints_env.py:93`) | success signalled through truncation | open, `patterns.md` Open 1 |
| `EnvInfo(BaseModel)` (`env_payloads.py:27`) | a model that is not frozen | established exception, below |
| `QuadXWaypointsTaskEnv.compute_state` (`quadx_waypoints_base_env.py:62-86`) | a near-copy of the fixedwing waypoints method (the census prints it as `DUP`) | counted |

## Tier 4 — the PettingZoo base: `PyFlyt/pettingzoo_envs/ma_base_env.py`

With the task env `PyFlyt/pettingzoo_envs/quadx_envs/ma_quadx_hover_env.py`.

```python
def step(self, actions: dict[str, FloatArray]) -> tuple[...]:
    self.past_actions = self.current_actions.copy()
    self.current_actions = self.zero_actions()
    for agent, action in actions.items():
        if agent in self.agents:                           # finished agents' actions are dropped
            self.current_actions[self.agent_name_mapping[agent]] = action
    self.aviary.set_all_setpoints(self.actions_to_setpoints(self.current_actions))

    self.clear_results()
    for _ in range(self.env_step_ratio):                   # the physics loop
        self.aviary.step()
        self.update_states()
        if self.results_per_substep:
            self.accumulate_results()
    if not self.results_per_substep:
        self.accumulate_results()                          # results once, after the loop (R9)

    agent_ids = [(agent, self.agent_name_mapping[agent]) for agent in self.agents]
    observations = self.observe_agents()                   # dicts keyed by name, in one place
    rewards = {agent: float(self.rewards[i]) for agent, i in agent_ids}
    ...
    self.agents = [a for a in self.agents if not (terminations[a] or truncations[a])]
    self.post_step()
    return observations, rewards, terminations, truncations, infos
```

Why it is the exemplar:

- `MAPyFlytBaseEnv` (`ma_base_env.py:96`) owns `reset` and `step` for every
  multi-agent env; a task implements three abstract hooks
  (`observation_space`, `compute_observation_by_id`,
  `compute_term_trunc_reward_by_id`; `ma_base_env.py:231,405,417`).
- `step` (`ma_base_env.py:498-557`) computes results **once per agent step**,
  after the physics loop, holds them as arrays indexed by agent id and one
  info model per agent, and turns them into dicts in one place.
- One generator, `self.np_random` (`ma_base_env.py:180`), reseeded by `reset`
  and shared by the vehicle pool, the spawn sampling and the simulation.
- The fleet is a list of configs built from the config tree in `begin_reset`
  (`ma_base_env.py:288-319`); a per-agent change derives a new config with
  `.replace({...})` in `configure_drone`.
- The config is `MAEnvConfig[DroneT]` on the shared root `BaseEnvConfig`
  (`ma_base_env.py:45`), with an abstract `num_agents`. The QuadX family
  splits in two (R18): `MAQuadXFleetEnvConfig` / `MAQuadXFleetEnv` hold the
  vehicle, the flight mode and the action space; `MAQuadXEnvConfig` /
  `MAQuadXBaseEnv` add the fixed spawn poses (`ma_quadx_base_env.py:34,124,
  193,226`). A task that samples its spawn poses builds on the first.
- The task env is config, spaces and two per-agent hooks
  (`ma_quadx_hover_env.py:16-42,56-92,94,130`).

Blemishes (do not copy):

| site | shape | ruling |
|---|---|---|
| `results_per_substep` (`ma_base_env.py:116`, set to `True` in `ma_quadx_base_env.py:101`) | a switch that keeps the QuadX per-substep accumulation alive | open, `patterns.md` Open 2; a new env leaves it `False` |
| `as_vec3` (`ma_base_env.py:84`) | a public module-level helper in an env module | counted |

## Tier 5 — a test file: `tests/test_vehicles_quadplane.py`

With `tests/test_serialization.py` for tests over the whole config tree.

```python
SEED = 42


def _make_env(config: QuadplaneConfig) -> Aviary:
    """Spawns a headless single-drone 2.0 Aviary seeded deterministically. ..."""
    return AviaryConfig(drones=[config]).instantiate(np_random=np.random.default_rng(SEED))


def test_quadplane_variant_and_round_trip():
    """The preset reports its variants and round-trips via DroneConfig.resolve. ..."""
    assert QUADPLANE_DEFAULT.variant == "quadplane"
    restored = DroneConfig.resolve(QUADPLANE_DEFAULT.model_dump())
    assert type(restored) is QuadplaneConfig
    assert restored == QUADPLANE_DEFAULT
    assert restored.hash == QUADPLANE_DEFAULT.hash


def test_quadplane_hover_matches_golden():
    """..."""
    assert_matches_golden("quadplane_hover", rollout_quadplane_hover())
```

Why it is the exemplar:

- Module docstring with a `Covers:` list, then the future import
  (`test_vehicles_quadplane.py:1-23`).
- Plain `test_` functions, each with a docstring; no fixtures, no classes;
  setup is the private helper `_make_env` (`test_vehicles_quadplane.py:42`)
  seeded from `SEED` (`test_vehicles_quadplane.py:39`).
- Numbered `# ====` section banners (`test_vehicles_quadplane.py:56-58`).
- Every live simulation is closed in `finally`
  (`test_vehicles_quadplane.py:91-103`).
- The round-trip test asserts the variant, the type, equality and the hash
  (`test_vehicles_quadplane.py:61-75`).
- Golden tests are one line (`test_vehicles_quadplane.py:213-222`), and the
  rollout is registered in `MANIFEST` by direct reference under a key equal to
  its name (`tests/golden/rollouts.py:1018-1019`).
- It is headless: no test opens a window (`tests/conftest.py:83`).

`tests/test_serialization.py` is the model for a test over every config: the
cases are discovered (`_discover`, `test_serialization.py:238`), with a floor
on each count, so a new preset or env config is covered with no edit.

Blemishes (do not copy):

| site | shape | ruling |
|---|---|---|
| `test_quadplane_rejects_invalid_mode` (`test_vehicles_quadplane.py:182-193`) | `pytest.raises(ValueError)` with no `match=` (`test:raises-without-match`) | R12 |
| `drone: Any = env.drones[0]` in four tests | `Any` used to reach subclass attributes | R13; new tests narrow with `assert isinstance(drone, Quadplane)` |
| `getattr`, `vars` and `importlib.import_module` in `test_serialization.py` | dynamic access | legit there: the discovery walks modules and models it does not name |

For validation tests the model is `tests/test_components_rocket.py:151`:
`with pytest.raises(ValidationError, match="min_thrust"):` (R4).

---

## Established exceptions — counted, not flagged

A **new** copy of one of these outside its listed place is still drift. The
first four are in `allowed.yaml` (R15 to R17 are owner-confirmed rulings,
2026-12-10); those in `PyFlyt/` that
the pre-commit ratchet counts are also in `precommit/drift_allowlist.json`,
each with its reason.

| shape | where | why |
|---|---|---|
| `instantiate` returning `self` (`shape:instantiate-not-constructor`) | `DistributionConfig.instantiate`, `PyFlyt/base/randomize.py:73` | R15: a stateless value-object config (a distribution) is its own live form |
| an unseeded `default_rng()` (`rng:unseeded-default-rng`) | `Aviary.__init__`, `PyFlyt/core/simulation.py:115` | R16: only as the fallback of a root entry point, when the caller passes no generator |
| `(*args: Any, **kwargs: Any) -> Any` (`sig:var-args`, `sig:var-kwargs`, `type:any-annotation`) | `ClassConfig.instantiate`, `PyFlyt/base/config.py:215` | R17: the one sanctioned variadic signature; every family root narrows it. `ClassConfig.__new__(**data: object)` mirrors the pydantic constructor (it only refuses a family root) and shares the file's entry |
| a model on plain `BaseModel` (`shape:basemodel-not-frozen`) | `EnvInfo`, `PyFlyt/env_base/env_payloads.py:27`; `FrozenModel` itself | `EnvInfo` is live per-episode state, mutable with validated assignment; it is not config data |
| `instantiate` returning `None` in a test stub | `tests/` (in `allowed.yaml`) | R2: the abstract method must be implemented |
| the wind callable escape hatch, `register_wind_field_function` | `PyFlyt/core/simulation.py:241` | an ad-hoc wind model outside the config tree, by design; it is not serialized or hashed |
| a hot-path command `assert` with an f-string message | `physics_update`, `compute_rotation`, `update_control` (`PyFlyt/core/components/motors.py:233`) | R11: a per-step check on a command, not config validation |
| an `Any` confined to one alias | `_DumpContainer` (`randomize.py:58`), `_ClientCall` (`simulation.py:55`) | a `model_dump()` slot and an untyped PyBullet function; the `SimulationHandle` protocol holds the signatures components are checked against |
| `# pyright: ignore[<rule>]` on class machinery | `PyFlyt/base/auto_variant.py:74,171`, `PyFlyt/base/config.py:160`, `PyFlyt/core/utils/compile_helpers.py:47` | pydantic and numba class machinery pyright cannot follow |
| `importlib.import_module`, `getattr(self, name)` and `model_copy(update=...)` in the kernel | `auto_variant.py:111` (the lazy registry trigger), `FrozenModel.replace` (`config.py:102`), `FrozenModel.model_copy` (`config.py:124`) | generic code over arbitrary models; the `model_copy` override keeps `hash` fresh, callers use `replace` |
| derivation inside `instantiate` (`shape:instantiate-does-work`) | `GeometryMixerConfig.instantiate`, `PyFlyt/core/vehicles/multirotor.py:153` | the allocation matrix needs the rotor positions of the loaded URDF |
| a `<Owner>Context(NamedTuple)` | `components/base.py`, `vehicles/base.py`, `env_base/utils/waypoint_handler.py` | runtime handles, never serialized; not a data model |
| unknown reset-option keys ignored (`parse_known_reset_options`) | `PyFlyt/pettingzoo_envs/ma_base_env.py` | owner-confirmed, 2026-12-10: PettingZoo's own `parallel_api_test` resets with an undeclared option; the Gymnasium envs stay strict |
| `@staticmethod` + `@jitter` kernels and the `numba` import | `PyFlyt/core/components/`, `PyFlyt/core/utils/compile_helpers.py`, `controllers/_pid_impl.py` | the one acceleration path |
