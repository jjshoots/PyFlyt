"""Tests the ported thrust-vectored rocket vehicle.

Covers:

- config round-trips (``model_dump`` -> ``resolve``), stable hashing, and the
  auto-derived ``"rocket"`` variant for :data:`ROCKET_DEFAULT`;
- full-trajectory bitwise equivalence against PyFlyt 1.0's ``Rocket``: two
  headless :class:`~PyFlyt.core.Aviary` instances seeded identically, one on the
  1.0 ``rocket`` drone and one driving the new
  :class:`~PyFlyt.core.vehicles.rocket.Rocket` through a drone-type adapter,
  stepped through a full 130-step mode-0 trajectory that exercises every
  setpoint channel (finlets, an ignition transition, a throttle sweep, both
  gimbal axes) plus a pair of mid-flight setpoint changes, and compared
  state-for-state and aux-state-for-aux-state;
- the 1.0-compatible custom-controller escape hatch, whose output is the raw
  8-element actuator command.

The only stochastic term is booster throttle noise, and its RNG draw is
byte-identical between the 1.0 and 2.0 ``Boosters`` (one scalar per physics
step, in the same order), so equivalence is required to be *exact*.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from PyFlyt.core import Aviary
from PyFlyt.core.abstractions.base_controller import ControlClass
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig
from PyFlyt.core.vehicles.rocket import ROCKET_DEFAULT, RocketConfig

SEED = 42
START_POS = np.array([[0.0, 0.0, 20.0]])
START_ORN = np.zeros((1, 3))

# mode-0 setpoints, 7 channels each:
#   [finlet_x, finlet_y, finlet_yaw, ignition, throttle, gimbal_1, gimbal_2]
# three phases exercise the ignition transition (on -> off), a throttle sweep
# (0.3 -> 0.9 -> 0.5), and both gimbal axes with opposing signs.
_PHASE_A = np.array([0.3, -0.2, 0.5, 1.0, 0.3, 0.2, -0.3])
_PHASE_B = np.array([-0.4, 0.3, -0.6, 1.0, 0.9, -0.5, 0.4])
_PHASE_C = np.array([0.1, 0.1, 0.2, 0.0, 0.5, 0.3, 0.3])


def _adapter(config: RocketConfig):
    """Builds an Aviary drone-type constructor that spawns ``config``.

    The returned callable matches the signature the 1.0 :class:`Aviary` uses to
    construct drones (``(p, start_pos, start_orn, physics_hz, np_random, **kw)``),
    letting the old Aviary drive the new config-instance
    :class:`~PyFlyt.core.vehicles.rocket.Rocket`.

    Args:
        config (RocketConfig): the vehicle config to instantiate per spawn.

    Returns:
        Callable: an Aviary-compatible drone constructor.
    """

    def _construct(p, start_pos, start_orn, physics_hz, np_random, **kwargs):  # noqa: ANN001, ANN003
        posed = config.with_pose(tuple(start_pos), tuple(start_orn))
        return posed.instantiate(
            AviaryContext(p=p, physics_hz=physics_hz, np_random=np_random)
        )

    return _construct


def _make_aviary(mappings: dict[str, Any] | None = None) -> Aviary:
    """Spawns a headless single-drone rocket Aviary seeded deterministically.

    Args:
        mappings (dict[str, Any] | None): optional ``drone_type_mappings``; when
            given, ``"rocket"`` is redirected to the mapped constructor.

    Returns:
        Aviary: the running simulation.
    """
    return Aviary(
        start_pos=START_POS,
        start_orn=START_ORN,
        drone_type="rocket",
        render=False,
        np_random=np.random.default_rng(SEED),
        drone_type_mappings=mappings,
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
# 2. full-trajectory equivalence vs PyFlyt 1.0
# ===========================================================================


def test_full_trajectory_matches_1p0():
    """The new Rocket bit-matches 1.0's Rocket over a full mode-0 trajectory.

    Two identically seeded aviaries — one on the built-in 1.0 ``rocket`` drone,
    one on :data:`ROCKET_DEFAULT` via the adapter — are reset, put in mode 0,
    and stepped through three setpoint phases exercising every channel (finlets,
    an ignition on->off transition, a throttle sweep, and both gimbal axes),
    with the setpoint changed mid-flight at steps 40 and 80. Every ``state`` and
    ``aux_state`` array is required to be exactly equal at every physics step,
    with booster noise active.
    """
    old_env = _make_aviary()
    new_env = _make_aviary(mappings={"rocket": _adapter(ROCKET_DEFAULT)})
    try:
        old_env.reset()
        new_env.reset()
        old_env.set_mode(0)
        new_env.set_mode(0)

        old_env.set_setpoint(0, _PHASE_A.copy())
        new_env.set_setpoint(0, _PHASE_A.copy())

        for step in range(130):
            if step == 40:
                old_env.set_setpoint(0, _PHASE_B.copy())
                new_env.set_setpoint(0, _PHASE_B.copy())
            elif step == 80:
                old_env.set_setpoint(0, _PHASE_C.copy())
                new_env.set_setpoint(0, _PHASE_C.copy())
            old_env.step()
            new_env.step()
            np.testing.assert_array_equal(old_env.state(0), new_env.state(0))
            np.testing.assert_array_equal(old_env.aux_state(0), new_env.aux_state(0))
    finally:
        old_env.disconnect()
        new_env.disconnect()


def test_aux_state_layout_matches_1p0():
    """The 2.0 aux_state has 1.0's [finlets, booster, gimbal] layout and size.

    Four finlet actuations, then three booster values (ignition, fuel ratio,
    throttle), then two gimbal-axis states: nine values total. Both drones must
    agree exactly after a few ignited, gimballed steps.
    """
    old_env = _make_aviary()
    new_env = _make_aviary(mappings={"rocket": _adapter(ROCKET_DEFAULT)})
    try:
        old_env.reset()
        new_env.reset()
        old_env.set_mode(0)
        new_env.set_mode(0)
        old_env.set_setpoint(0, _PHASE_A.copy())
        new_env.set_setpoint(0, _PHASE_A.copy())

        for _ in range(10):
            old_env.step()
            new_env.step()

        assert new_env.aux_state(0).shape == (9,)
        np.testing.assert_array_equal(old_env.aux_state(0), new_env.aux_state(0))
        # the fuel ratio (index 5) has depleted below the 0.05 starting ratio
        assert new_env.aux_state(0)[5] < 0.05
    finally:
        old_env.disconnect()
        new_env.disconnect()


# ===========================================================================
# 3. custom-controller escape hatch (1.0-compatible)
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

    Mirrors 1.0 semantics: a registered controller runs in place of mode 0's
    finlet mixing, and its (8,) output becomes the raw ``cmd`` with no mixing.
    """
    env = _make_aviary(mappings={"rocket": _adapter(ROCKET_DEFAULT)})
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
