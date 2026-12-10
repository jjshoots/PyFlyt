"""Captures the canonical 2.0 golden reference trajectories.

Runs every rollout in :data:`golden.rollouts.MANIFEST` (using ONLY the PyFlyt
2.0 stack) and writes each as a compact, deterministic ``.npz`` fixture under
``tests/golden/data/``. The tests then re-run the identical rollout functions and
assert equality against these fixtures (floats within ``rtol=atol=1e-11``; bitwise
only with ``PYFLYT_GOLDEN_EXACT=1``, which holds on the capture machine alone) — so
this script and the tests can never disagree. Recapture only for an intended
output change, on one machine, and name that machine in the commit message.

The capture is fully seeded and re-runnable to identical bytes. Run it headless::

    xvfb-run -a uv run python tests/golden/capture_golden.py
"""

from __future__ import annotations

import os
import sys

# make the `golden` package importable whether run as a script or a module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from golden import data_dir, save_golden  # noqa: E402
from golden.rollouts import MANIFEST  # noqa: E402


def main() -> None:
    """Captures every golden fixture and prints what was written."""
    print(f"writing golden fixtures to {data_dir()}")
    total = 0
    for name, rollout in MANIFEST.items():
        arrays = rollout()
        path = save_golden(name, arrays)
        size = os.path.getsize(path)
        total += size
        shapes = ", ".join(f"{key}{tuple(val.shape)}" for key, val in arrays.items())
        print(f"  wrote {os.path.basename(path):<32} {size:>7} bytes  [{shapes}]")
    print(f"done: {len(MANIFEST)} fixtures, {total} bytes total")


if __name__ == "__main__":
    main()
