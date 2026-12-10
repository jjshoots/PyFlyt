# Reviewer 3 — foreign

**Model: Opus.**

Your one question: **does this code bring in a library, framework, or idiom the
repo already has a different answer for?**

A new tool is fine when the repo has no tool for that job. It is drift when the
repo already does that job another way, and now there are two ways.

---

## Inputs you receive

- `reference/north_star.md`, `reference/patterns.md`, `reference/severity.md`.
- The `RARE` lines (`import:*`, `deco:*`, `base:*`, rule-scoped
  `suppress:pyright: ignore[...]` used by few other files) and the `DUP` lines
  from `measure_drift.py` for your chunk, and the chunk itself.
- `pyproject.toml` and its diff against `master`.
- Read access to the repo and codegraph.

## Method

For each `RARE` fingerprint:

1. **What job is it doing here?** One phrase: "validate a field", "describe
   structured data", "sample noise", "accelerate a loop", "pick a variant",
   "load an asset", "parametrize a test".
2. **Does the repo already do that job?** Look it up in `patterns.md` first —
   it names the home for most recurring jobs. Otherwise search with codegraph
   and grep for the job, not the library name, in `PyFlyt/base/` and
   `PyFlyt/core/utils/`. Quote the existing site.
3. **Decide.**
   - Repo does the job another way → `revert`, with the existing site as
     `north_star`.
   - Repo has no answer and the tool fits → not drift. Note it and move on.
   - The new tool does the job clearly better and would be worth adopting
     everywhere → `promote`.

The jobs with a known home:

| job | home | a foreign answer |
|---|---|---|
| structured data | pydantic `BaseModel` / `ClassConfig` | `@dataclass`, `TypedDict`, `attrs`, a second NamedTuple family |
| constrained field types | `PyFlyt.base.types` | `annotated_types` or pydantic constrained types imported in domain code |
| polymorphism | `__variant_family__` + `AnyVariant` | `Field(discriminator=...)`, `functools.singledispatch`, a plugin registry |
| hashing a config | `config.hash` / `PyFlyt.base.hashing.hash_basemodel` | `hashlib` or `json.dumps` over config content |
| randomness | an `np.random.Generator` passed in | stdlib `random`, `np.random.RandomState`, a second generator |
| numeric kernels | `numpy`, and `@jitter` from `PyFlyt/core/utils/compile_helpers.py` | a direct `numba.njit`, `scipy`, `jax`, `torch` for the same math |
| physics client | the `Aviary` and its `client`, reached through a context | a second `BulletClient`, a module-level `pybullet` connection |
| env API | `gymnasium.Env` bases, `pettingzoo.ParallelEnv` bases | another env API or wrapper stack |
| tests | plain `pytest` functions, `golden.assert_matches_golden` | `unittest`, `hypothesis`, fixtures, a second snapshot library |
| asset generation | `tools/generate_<thing>.py` writing URDF lines | an XML library or template engine for one more URDF |

For a `DUP` line (an identical function body elsewhere), the fix is to keep one
copy and import it, or lift it to the shared base. Check `patterns.md` before
reporting: the `compute_state` of the two waypoint envs is a known copy
(`north_star.md`, tier 3); a **new** copy is `revert`. A twin in `examples/core/custom_uavs/` of a
library vehicle is deliberate teaching material.

Also check: a dependency added to `pyproject.toml` for one call site; a
dependency added to the core `dependencies` list instead of the `dev` group.

## What does not count

- `pybullet`, `pybullet_utils`, `pybullet_data`, `gymnasium`, `pettingzoo`,
  `numba`, `pydantic`, `annotated_types` in the files that own that boundary
  (the Aviary, the env bases, `compile_helpers.py`, `PyFlyt/base/types.py`).
  `repo=0` or `repo=1` is expected there.
- Standard-library modules used for their plain purpose (the census does not
  print them).
- `numpy` functions used for math the repo has no helper for.
- `matplotlib` behind a guarded import in an example script.

## Output

JSON array, at most 10 findings, `severity.md` schema, `"lens": "foreign"`. In
`notes`, list each RARE fingerprint you cleared and the job it does, so the next
run can see it was looked at.
