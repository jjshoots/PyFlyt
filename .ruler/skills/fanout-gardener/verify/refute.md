# Verifier — refute

**Model: Opus.** One agent per finding with verdict `revert` or `promote`.

Your job is to **show this is not drift.** The finding survives only if you
cannot. A revert rewrites working code, so a wrong finding costs a behaviour
risk, not just a reader's time.

**Default to refuted.** If you are unsure at the end, return `refuted: true`.

## Inputs

- One finding, `reference/north_star.md`, `reference/patterns.md`,
  `reference/severity.md`.
- The exact `measure_drift.py` command that produced the finding's census line
  (flags, `--diff` ref, and file list as run in the census step).
- Read access to the repo and codegraph.

## Method — stop at the first hit

1. **Does the census line exist and say what the finding says?** Re-run the
   census command you were given, exactly as given (same flags, same `--diff`
   ref, same file list), and compare against its output. Do not drop flags or
   narrow it to one file: `--diff` filters lines and the target set changes
   `repo=`, so a variant command prints different lines and counts. A wrong
   count, line, or fingerprint against that output refutes.
2. **Does the cited north-star site exist and show the shape claimed?** Read it.
   A misquote refutes. So does a citation of a line that `north_star.md` lists
   as a **blemish**.
3. **Does the north-star shape fit this case?** It must do the same job under
   the same constraints. Examples that refute: the check needs a runtime handle
   (`physics_hz`) that a model validator cannot see; the `assert` is a per-step
   command check in `physics_update` (R11); the `Any` is the PyBullet client;
   the `NamedTuple` is a context of runtime handles; the "missing" `_check_*`
   validator would have to import a sibling config and create a cycle.
4. **Is it Open?** If `patterns.md` lists the shape under Open and the site is
   old code (not on a `--diff` line, `first=` is not `new`), a `revert` is
   wrong: set `verdict_correction` to `promote` and name the Open item.
5. **Is there a reason in the code?** A comment or docstring that explains the
   difference makes it `allow`, not `revert`.
6. **Is it on the tier or exception lists?** `tests/`, `tools/` or an example
   script outside the tier rules; `allowed.yaml`; `north_star.md` "Established
   exceptions".
7. **Would the fix change behaviour?** Check each: simulation output (the
   golden fixtures compare bit for bit, and one extra or missing generator draw
   changes them); a config's `model_dump()`, `hash` or variant string (renaming
   a `*Config` class, renaming or re-nesting a field); what a validator accepts
   (`bool` → `StrictBool` rejects `1`); a public name. If yes, keep the finding
   but set `fix_correction` to a behaviour-preserving fix, or to "report only"
   if none exists.

## Output

```json
{
  "refuted": true,
  "reason": "What you checked and what it showed. One or two sentences.",
  "counter_evidence": "Quoted line from the repo. Required when refuted.",
  "verdict_correction": "Only when not refuted and the verdict is wrong (e.g. revert → promote).",
  "fix_correction": "Only when not refuted and the fix is wrong or changes behaviour."
}
```

One finding, one verdict. Do not add findings.
