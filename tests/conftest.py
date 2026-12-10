"""Shared pytest configuration: test tiers and headless-by-default behaviour.

Two opt-in/opt-out flags are defined here:

- ``--fast`` deselects tests marked ``slow`` so the inner-loop run only covers
  the core essentials of every layer.
- ``--gui`` selects tests marked ``gui``, which open a PyBullet GUI window and
  therefore need a display (or Xvfb on Linux). They are deselected by default,
  so a plain ``pytest`` run is fully headless.

Headless is also enforced, not just assumed: without ``--gui`` an autouse fixture
makes any PyBullet connection in a GUI mode raise, so a test that reaches the GUI
by accident fails loudly instead of opening a window.

Pytest's rootdir-relative import mode already puts ``tests/`` on ``sys.path``
(there is no ``tests/__init__.py``), so the ``golden`` helper package is
importable from every test module without any path edits.
"""

from __future__ import annotations

from typing import Any

import pybullet
import pytest

# every PyBullet connection mode that opens a window
_GUI_MODES = frozenset(
    getattr(pybullet, name)
    for name in ("GUI", "GUI_SERVER", "GUI_MAIN_THREAD")
    if hasattr(pybullet, name)
)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Registers the ``--fast`` and ``--gui`` command line flags.

    Args:
        parser (pytest.Parser): the pytest argument parser.
    """
    group = parser.getgroup("pyflyt")
    group.addoption(
        "--fast",
        action="store_true",
        default=False,
        help="deselect tests marked `slow` (fast tier covering the core essentials)",
    )
    group.addoption(
        "--gui",
        action="store_true",
        default=False,
        help="also run tests marked `gui`, which open a PyBullet GUI window",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Deselects ``slow`` tests under ``--fast`` and ``gui`` tests without ``--gui``.

    Args:
        config (pytest.Config): the active pytest config.
        items (list[pytest.Item]): the collected test items, modified in place.
    """
    drop_slow = config.getoption("--fast")
    drop_gui = not config.getoption("--gui")

    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        if (drop_slow and item.get_closest_marker("slow")) or (
            drop_gui and item.get_closest_marker("gui")
        ):
            deselected.append(item)
        else:
            selected.append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


@pytest.fixture(autouse=True)
def _forbid_gui_connection(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Makes any GUI-mode PyBullet connection raise unless ``--gui`` was passed.

    Every physics client is created through ``pybullet.connect`` (the
    ``BulletClient`` wrapper looks it up on the module at call time), so guarding
    that one function guarantees no test can open a window in a headless run.

    Args:
        request (pytest.FixtureRequest): the requesting test's context.
        monkeypatch (pytest.MonkeyPatch): patches ``pybullet.connect`` per test.
    """
    if request.config.getoption("--gui"):
        return

    real_connect = pybullet.connect

    def guarded_connect(*args: Any, **kwargs: Any) -> int:
        """Connects to PyBullet, rejecting every GUI connection mode.

        Args:
            *args (Any): positional arguments for ``pybullet.connect``.
            **kwargs (Any): keyword arguments for ``pybullet.connect``.

        Returns:
            int: the physics client id.

        Raises:
            RuntimeError: if a GUI connection mode is requested.
        """
        mode = args[0] if args else kwargs.get("method")
        if mode in _GUI_MODES:
            raise RuntimeError(
                f"{request.node.nodeid} tried to open a PyBullet GUI window in a "
                "headless test run. Use DIRECT mode (`render=False`, no "
                "`render_mode='human'`), or mark the test `gui` and pass `--gui`."
            )
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(pybullet, "connect", guarded_connect)
