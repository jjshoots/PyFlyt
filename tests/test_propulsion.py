"""Tests the noise of the motors and boosters."""

from __future__ import annotations

import numpy as np

from PyFlyt.core import Aviary


def _spawn(drone_type: str) -> Aviary:
    """Spawns a single drone.

    Args:
        drone_type (str): drone_type

    Returns:
        Aviary: the environment

    """
    return Aviary(
        start_pos=np.array([[0.0, 0.0, 1.0]]),
        start_orn=np.array([[0.0, 0.0, 0.0]]),
        render=False,
        drone_type=drone_type,
        seed=1,
    )


def test_motor_noise():
    """Tests that motor noise averages to zero and differs between motors."""
    env = _spawn("quadx")
    motors = env.drones[0].motors
    motors.reset()

    throttle = []
    for _ in range(2000):
        motors.physics_update(np.full(motors.num_motors, 0.5))
        throttle.append(motors.get_states())
    env.disconnect()

    # skip the ramp up
    throttle = np.array(throttle)[100:]

    np.testing.assert_allclose(throttle.mean(axis=0), 0.5, rtol=0.01)
    correlation = np.corrcoef(throttle.T)
    assert np.all(np.abs(correlation[~np.eye(motors.num_motors, dtype=bool)]) < 0.2)


def test_booster_noise():
    """Tests that booster noise averages to zero."""
    env = _spawn("rocket")
    boosters = env.drones[0].boosters
    boosters.reset()

    pwm = np.full(boosters.num_boosters, 0.5)
    target = pwm * boosters.ratio_throttleable + boosters.ratio_min_throttle

    throttle = []
    for _ in range(2000):
        boosters.physics_update(np.ones(boosters.num_boosters), pwm)
        throttle.append(boosters.throttle.copy())
    env.disconnect()

    # skip the ramp up
    throttle = np.array(throttle)[1000:]

    np.testing.assert_allclose(throttle.mean(axis=0), target, rtol=0.01)
