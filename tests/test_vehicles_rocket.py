"""Tests the ported thrust-vectored rocket vehicle.

Covers:

- config round-trips (``model_dump`` -> ``resolve``), stable hashing, and the
  auto-derived ``"rocket"`` variant for :data:`ROCKET_DEFAULT`;
- full-trajectory regression against a captured GOLDEN fixture: the new
  :class:`~PyFlyt.core.vehicles.rocket.Rocket` is driven through a mode-0
  trajectory that exercises every setpoint channel (finlets, an ignition
  transition, a throttle sweep, both gimbal axes) via a seeded 2.0
  :class:`~PyFlyt.core.simulation.AviaryConfig` and compared state-for-state and
  aux-state-for-aux-state against a ``.npz`` fixture captured from the current
  2.0 stack (proven bit-exact to PyFlyt 1.0 in git history). The rollout logic is
  shared verbatim with the capture script in :mod:`golden.rollouts`;
- the custom-controller escape hatch, whose output is the raw 8-element
  actuator command.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from golden import assert_matches_golden, load_golden
from golden.rollouts import rollout_rocket

from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.base import DroneConfig
from PyFlyt.core.vehicles.controllers.base import ControlClass
from PyFlyt.core.vehicles.rocket import ROCKET_DEFAULT, RocketConfig

SEED = 42


def _make_env(config: RocketConfig = ROCKET_DEFAULT) -> Aviary:
    """Spawns a headless single-drone rocket 2.0 Aviary seeded deterministically.

    Args:
        config (RocketConfig): the vehicle config to spawn.

    Returns:
        Aviary: the running 2.0 simulation.
    """
    return AviaryConfig(drones=[config.with_pose((0.0, 0.0, 20.0))]).instantiate(
        np_random=np.random.default_rng(SEED)
    )


# ===========================================================================
# 1. config round-trip, hashing, and variant derivation
# ===========================================================================


def test_rocket_default_variant_and_round_trip():
    """ROCKET_DEFAULT derives its variant and round-trips via DroneConfig.resolve."""
    assert ROCKET_DEFAULT.variant == "rocket"
    assert ROCKET_DEFAULT.boosters.variant == "boosters"
    assert ROCKET_DEFAULT.bodies.variant == "boring_bodies"
    assert ROCKET_DEFAULT.gimbal.variant == "gimbals"

    restored = DroneConfig.resolve(ROCKET_DEFAULT.model_dump())
    assert type(restored) is RocketConfig
    assert restored == ROCKET_DEFAULT
    assert restored.hash == ROCKET_DEFAULT.hash


def test_rocket_default_hash_stable_and_content_sensitive():
    """A stable hash that changes when a booster parameter changes.

    The mutated config is rebuilt through ``resolve`` (a fresh instance) rather
    than ``model_copy`` — the latter copies the object's ``__dict__``, which
    carries over the ``cached_property`` ``hash`` and would mask the change.
    """
    assert DroneConfig.resolve(ROCKET_DEFAULT.model_dump()).hash == ROCKET_DEFAULT.hash

    dumped = ROCKET_DEFAULT.model_dump()
    dumped["boosters"]["boosters"][0]["max_thrust"] = 9999.0
    changed = DroneConfig.resolve(dumped)
    assert changed.hash != ROCKET_DEFAULT.hash


# ===========================================================================
# 2. full-trajectory regression vs a captured golden fixture
# ===========================================================================


def test_full_trajectory_matches_golden():
    """The new Rocket bit-matches its captured golden mode-0 trajectory.

    :data:`ROCKET_DEFAULT` is driven in mode 0 through three setpoint phases
    exercising every channel (finlets, an ignition on->off transition, a throttle
    sweep, and both gimbal axes), and every ``state`` / ``aux_state`` array is
    required to be exactly equal to the ``.npz`` fixture captured from the current
    2.0 stack (bit-exact to 1.0 in git history), via the shared
    :func:`rollout_rocket`.
    """
    assert_matches_golden("rocket", rollout_rocket())


def test_aux_state_layout_matches_golden():
    """The 2.0 aux_state keeps the [finlets, booster, gimbal] layout and size.

    Four finlet actuations, then three booster values (ignition, fuel ratio,
    throttle), then two gimbal-axis states: nine values total. The captured
    trajectory must match the golden and preserve this layout, with the fuel
    ratio depleting below its 0.05 starting ratio after a few ignited steps.
    """
    result = rollout_rocket()
    assert_matches_golden("rocket", result)

    golden = load_golden("rocket")
    # nine aux values in the [finlets(4), booster(3), gimbal(2)] layout
    assert golden["aux_state"].shape[1] == 9
    # the fuel ratio (aux index 5) has depleted below the 0.05 starting ratio
    # after the first ~10 ignited steps
    assert golden["aux_state"][9][5] < 0.05


# ===========================================================================
# 3. custom-controller escape hatch
# ===========================================================================


class _Passthrough(ControlClass):
    """A trivial custom controller emitting a fixed 8-element actuator command."""

    OUTPUT = np.array([0.1, -0.1, 0.2, -0.2, 1.0, 0.5, 0.3, -0.4])

    def reset(self) -> None:
        """No internal state to reset."""

    def step(self, state: np.ndarray, setpoint: np.ndarray) -> np.ndarray:
        """Returns the fixed command regardless of inputs.

        Args:
            state (np.ndarray): the vehicle state, unused.
            setpoint (np.ndarray): the setpoint, unused.

        Returns:
            np.ndarray: the fixed (8,) actuator command.
        """
        return self.OUTPUT.copy()


def test_custom_controller_escape_hatch():
    """A custom controller at id 1 drives the 8-element actuator command directly.

    A registered controller runs in place of mode 0's finlet mixing, and its
    (8,) output becomes the raw ``cmd`` with no mixing.
    """
    env = _make_env()
    try:
        drone: Any = env.drones[0]
        drone.register_controller(
            controller_id=1, controller_constructor=_Passthrough, base_mode=0
        )
        env.set_mode(1)
        env.step()
        np.testing.assert_array_equal(drone.cmd, _Passthrough.OUTPUT)
    finally:
        env.disconnect()
