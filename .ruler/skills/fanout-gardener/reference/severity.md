# Finding schema, verdicts, and ranking

Every reviewer emits findings in exactly this shape. The tally is mechanical, so
a finding that deviates from the schema is dropped.

## Finding schema

```json
{
  "file": "PyFlyt/core/vehicles/foo.py",
  "lines": [49, 75],
  "lens": "hack|structure|foreign",
  "fingerprint": "shape:component-config-built-in-init",
  "claim": "One sentence. What the code does differently from the repo.",
  "census": "Verbatim HACK/RARE/DUP/SHAPE line from measure_drift.py.",
  "north_star": "file:line of the shape the repo uses instead, with the line quoted.",
  "verdict": "revert|promote|allow",
  "spread": "contained|copied|spreading",
  "fix": "For revert: the exact change. For promote: the rule to write and where. For allow: the reason to record."
}
```

- `census` is quoted from the pre-pass. A finding with no census line is a
  judgement finding; it is allowed only in the `structure` lens and must say why
  the script could not see it.
- `north_star` is required for `revert`. **No north-star shape to point to → it is
  not drift.** Drop it, or say it needs a design decision.
- `fix` for `revert` names the symbol, the file, and the replacement shape.
  "Use a validator" is not a fix; "move the row-count check from
  `SignMixerConfig.instantiate` into a `@model_validator(mode="after")` named
  `_check_matrix_rows` in `multirotor.py`, same message" is.

## The three verdicts

| verdict | meaning | what happens |
|---|---|---|
| **revert** | the new shape is worse than, or merely different from, the north-star shape | auto-fixed in the fix stage |
| **promote** | the new shape is clearly better than what the repo does, and would be worth copying everywhere; **or** the site is an **Open** item in `patterns.md` | reported; the owner decides; never auto-applied |
| **allow** | a real exception: a PyBullet or gymnasium boundary, a performance need with a measurement, a documented reason in the code | appended to `reference/allowed.yaml` after the owner agrees |

A reviewer that cannot tell `revert` from `promote` writes `promote`. Reverting
a good idea costs more than leaving it for the owner.

**Open shapes.** A shape listed under Open (success by truncation, the QuadX
per-substep results, a `MANIFEST` lambda, ...) is `promote` with its Open item
named when the site is old code. The same shape on **new
lines** (`first=new`, or the line is in the `--diff`) is `revert`: Open
tolerates what exists, it does not license more.

**Behaviour.** A revert must not change simulation output, a config's
`model_dump()` or `hash`, or a variant string. A fix that would is `promote`,
or `revert` with `fix` set to "report only".

## Spread — what ranks a finding

Drift is ranked by how fast it is spreading, not by how ugly it is.

| spread | test (from the census) |
|---|---|
| **spreading** | 2+ copies in the target **and** the fingerprint is young (`first=` within 60 days) or `repo=` is small next to the target count |
| **copied** | 2+ copies, old and stable |
| **contained** | one site |

Ranking: `spreading` → `copied` → `contained`; within each, library code before
`tests/`, before `tools/` and example scripts; then by file.

## Tier

| tier | what is reported |
|---|---|
| `PyFlyt/`, `examples/core/custom_uavs/` | everything |
| `tests/` | the `test:` fingerprints and `patterns.md` §7 rows; suppressions; unseeded generators; anything a test copies **from** that would leak into `PyFlyt/`. Simplicity is the intended shape here: throwaway configs, inline literals and private-helper calls are not drift |
| `tools/`, `examples/core/*.py` scripts | only a pattern copied across 2+ files, or one that contradicts a ruling users will copy (an example that seeds from module-level `np.random`, say) |
| `docs/`, `docs_source/`, `PyFlyt/models/`, `tests/golden/data/`, generated skill copies | never looked at |

## Volume

Each reviewer returns **at most 10 findings**. Collapse every site of one
fingerprint into one finding (`lines` holds them all). If there are more, report
the 10 that spread fastest and say in `notes` how many were dropped.
