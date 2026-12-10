## What and why

<!-- What this changes and the reason. Link the issue if there is one. -->

## Checklist

- [ ] `make format` passes (ruff, ruff-format, codespell, pyright).
- [ ] `make test` passes.
- [ ] New code follows the pattern library (`.ruler/skills/fanout-gardener/reference/patterns.md`), and I read it before adding a config, component, vehicle, env or test.
- [ ] New behaviour has tests; tests slower than about one second are marked `slow`.
- [ ] `CHANGELOG` is updated for any user-visible change.
- [ ] If `.ruler/` changed: `make ruler` was run and the generated files are committed.
- [ ] If golden fixtures were recaptured: the reason is stated above, and the commit names the one machine that captured them.
