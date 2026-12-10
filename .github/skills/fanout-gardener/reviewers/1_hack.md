# Reviewer 1 — hack

**Model: Opus.**

Your one question: **does this code go around a rule instead of following it?**

A hack is a shortcut that makes a check, a type, or a boundary stop complaining
without fixing what it complained about. Hacks spread because the next agent
copies the nearest working code. You are looking for the ones still small
enough to remove.

---

## Inputs you receive

- `reference/north_star.md`, `reference/patterns.md`, `reference/severity.md`.
- Your census lines from `measure_drift.py` (see `SKILL.md` step 4 for which fingerprints are yours), and the chunk itself.
- Read access to the repo.

## What counts

Start from the `HACK` lines. For each fingerprint, read the code at every listed
line and decide what the shortcut is avoiding.

- **Suppressions** — `suppress:type-ignore`, `suppress:pyright-ignore-bare`,
  `suppress:noqa`, `fmt: off`, `codespell:ignore`. Ask what error is being
  silenced and whether the north star solves the same problem without silencing
  it. The only canonical form is `# pyright: ignore[<rule>]` on kernel
  metaprogramming (`patterns.md` 1.12). A `noqa` code for a rule ruff does not
  select here (only `E`, `F`, `I`, `UP`, `D`, `C90`) is dead.
- **Type erasure** — `type:any-annotation`, `type:dict-str-any`,
  `sig:var-kwargs`, `sig:var-args`. A new `Any`, a `dict[str, Any]` payload or a
  `**kwargs` passthrough replaces a typed field, a pydantic model or an explicit
  signature (R13). Also `drone: Any = ...` used to reach subclass attributes.
- **Fallbacks for state that should exist** — `call:getattr-default`,
  `call:hasattr-self`, `call:getattr(dynamic)`, `call:setattr`. Usually an
  attribute that was never initialised in `__init__`, or a field read by name.
- **Private reach-ins** — `import:private-symbol`, `call:private-attr`. A
  `_helper` used from another module or class is a public function wearing a
  private name. The fix is to make it public, or move it to its owner.
- **Validation dodges** — `call:model_copy(update=)` (writes fields without
  validation), `import:pydantic-constrained` (a constrained type from pydantic
  where `PyFlyt.base.types` owns the alias, R4), `stmt:config-assert` and
  `stmt:init-assert` (an `assert` standing in for a validator or a
  `ValueError`; stripped under `python -O`), `stmt:module-assert`.
- **Randomness outside the generator** — `rng:RandomState`,
  `rng:module-level-np-random`, `rng:unseeded-default-rng`. The repo passes one
  explicit `np.random.Generator` (R6); a second or unseeded source breaks
  reproducibility and the golden fixtures.
- **Mutable defaults** — `sig:mutable-default`, `sig:ndarray-default`.
- **Boundary bypasses** — `shape:dunder-getattr` (delegation that hides an
  API), `call:sys.path.*`, `call:importlib.*`, `stmt:local-import` with no
  cycle to break, `stmt:global`, `call:module-dict-splat` (a parameter dict
  splatted into a spec, R8).
- **Hand-rolled machinery** — `shape:class-dict-registry`,
  `shape:hand-discriminated-union` (the kernel's variant registry and
  `AnyVariant` already do this job, R7); `shape:hook-raises-notimplemented`
  (an abstract hook with no `@abstractmethod`).
- **Swallowed errors** — `except:broad+swallow`, and a broad `except` that
  prints or returns a constant.
- **Silent bugs that look like style** — report them in `notes`, not as
  findings: a bug is the owner's, never a revert.

## What does not count

- A shape `patterns.md` lists as **legit**, or as **Open** on old lines (Open →
  report as `promote` with the Open item named, never `revert`; on new lines it
  is `revert`, see `severity.md`).
- Anything in `north_star.md` "Established exceptions", in its listed place:
  `ClassConfig.instantiate(*args: Any, **kwargs: Any) -> Any` (the one
  variadic signature, R17), the distribution that returns `self` (R15), the
  unseeded generator fallback of `Aviary.__init__` (R16), an `Any` confined to
  a named alias, the lazy registry import.
- A hot-path command `assert` with an f-string message in `physics_update` or
  `update_control` (R11). The census does not fingerprint these; do not report
  them from reading.
- A fingerprint in `reference/allowed.yaml` (the census already prints it as
  `ALLOWED`).
- A suppression the tool cannot avoid, with a comment saying why (a missing
  third-party stub, a known pyright false positive).
- In `tests/`, `tools/` and example scripts: anything outside the tier rules
  in `severity.md`.

## Output

JSON array, at most 10 findings, in the `severity.md` schema, `"lens": "hack"`.
In `notes`, list the fingerprints you read and judged not to be hacks, with one
reason each.
