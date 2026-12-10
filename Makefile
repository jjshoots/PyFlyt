.PHONY: help install format typecheck lint-imports drift test test-fast ruler

# Pinned so every contributor generates identical files. Bump deliberately.
RULER_VERSION := 0.3.46

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-13s %s\n", $$1, $$2}'

install: ## Install the package and dev dependencies (uv sync)
	uv sync

format: ## Run the full pre-commit gate (ruff, codespell, pyright, import layers, drift ratchet)
	uv run pre-commit run --all-files

typecheck: ## Run pyright alone (standard; strict on PyFlyt/base)
	uv run pyright --project=pyproject.toml

lint-imports: ## Check the layering contract alone (import-linter)
	uv run lint-imports

drift: ## Run the drift ratchet alone (self-check, then counts) and list every counted site
	uv run python precommit/check_drift.py --list

# Tests are headless. On Linux, wrap pytest in Xvfb when it is installed so that
# anything needing an X display gets a virtual one. Xvfb cannot capture PyBullet's
# GUI on macOS (Cocoa, not X11); there, headless means no test opens a window:
# tests marked `gui` stay deselected unless `--gui` is passed (see tests/conftest.py).
XVFB :=
ifeq ($(shell uname -s),Linux)
ifneq ($(shell command -v xvfb-run 2>/dev/null),)
XVFB := xvfb-run -a -s "-screen 0 1024x768x24"
endif
endif

# Extra pytest arguments, e.g. `make test PYTEST_ARGS="--gui -k render"`.
PYTEST_ARGS ?=
PYTEST := $(XVFB) uv run pytest -n auto

test: ## Run the full test suite, headless (pre-merge gate)
	$(PYTEST) $(PYTEST_ARGS)

test-fast: ## Run the fast tier, headless: core essentials only (inner-loop gate)
	$(PYTEST) --fast $(PYTEST_ARGS)

ruler: ## Regenerate agent instructions and skills from .ruler/
	npx -y @intellectronica/ruler@$(RULER_VERSION) apply
	@# ruler writes .gemini/settings.json without a final newline; end-of-file-fixer would rewrite it
	python3 -c 'from pathlib import Path; p = Path(".gemini/settings.json"); p.write_bytes(p.read_bytes().rstrip(b"\n") + b"\n")'
