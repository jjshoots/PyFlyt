"""Tests the moving platform handler and the QuadX platform landing env.

Covers :class:`~PyFlyt.gym_envs.utils.moving_platform_handler.MovingPlatformHandler`
and :class:`~PyFlyt.gym_envs.quadx_envs.quadx_platform_landing_env.QuadXPlatformLandingEnv`.

Covers:

- the handler: the pose is a pure function of time, the velocities are the
  time derivatives of the pose, the phases come from the generator, a still
  platform does not move, the config rejects a platform that reaches the floor
  and an unknown axis, and a resting vehicle is carried along;
- the Gymnasium API: ``check_env``, seeded determinism, observations inside
  their space, ``rgb_array`` frames;
- the env config: JSON round trip, the spawn, dome and settle-speed
  validators, flight mode 0, the type check of ``config`` and unknown reset
  options;
- the task: a floor contact and a hard landing each give exactly the failure
  penalty, a soft landing completes the episode, contact off the footprint
  does not count as settled, the sparse reward has no dense terms, and a
  scripted lander lands.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pydantic
import pytest
from gymnasium import spaces
from gymnasium.error import Error
from gymnasium.utils.env_checker import check_env, data_equivalence
from tiers import slow_except

from PyFlyt.base.types import FloatArray
from PyFlyt.core.simulation import Aviary, AviaryConfig
from PyFlyt.core.vehicles.presets import QUADX_CF2X
from PyFlyt.gym_envs.env_config import FAILURE_PENALTY
from PyFlyt.gym_envs.quadx_envs.quadx_hover_env import QuadXHoverEnvConfig
from PyFlyt.gym_envs.quadx_envs.quadx_platform_landing_env import (
    QuadXPlatformLandingEnv,
    QuadXPlatformLandingEnvConfig,
)
from PyFlyt.gym_envs.utils.moving_platform_handler import (
    MovingPlatformContext,
    MovingPlatformHandler,
    MovingPlatformHandlerConfig,
    PlatformOscillationSpec,
)

SEED = 42

CHECK_ENV_IGNORE_WARNINGS = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "For Box action spaces, we recommend using a symmetric and normalized space (range=[-1, 1] or [0, 1]). See https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html for more information.",
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is -infinity. This is probably too high.",
        "A Box observation space minimum value is infinity. This is probably too low.",
        "A Box observation space maximum value is infinity. This is probably too high.",
        "Human rendering should return `None`, got <class 'numpy.ndarray'>",
        "RGB-array rendering should return a numpy array in which the last axis has three dimensions, got 4",
    ]
]

_ALL_AXES = (
    PlatformOscillationSpec(axis="x", amplitude=0.4, period=8.0, phase=0.3),
    PlatformOscillationSpec(axis="y", amplitude=0.2, period=10.0, phase=1.1),
    PlatformOscillationSpec(axis="z", amplitude=0.1, period=4.0, phase=2.0),
    PlatformOscillationSpec(axis="roll", amplitude=0.05, period=6.0, phase=0.7),
    PlatformOscillationSpec(axis="pitch", amplitude=0.1, period=5.0, phase=4.0),
    PlatformOscillationSpec(axis="yaw", amplitude=0.4, period=7.0, phase=5.5),
)


def _make_aviary(start_pos: tuple[float, float, float] = (2.0, 2.0, 1.0)) -> Aviary:
    """Spawns a headless one-vehicle Aviary, seeded deterministically.

    Args:
        start_pos (tuple[float, float, float]): where the vehicle spawns.

    Returns:
        Aviary: the running simulation.
    """
    return AviaryConfig(drones=[QUADX_CF2X.with_pose(start_pos=start_pos)]).instantiate(
        np_random=np.random.default_rng(SEED)
    )


def _make_platform(
    aviary: Aviary, config: MovingPlatformHandlerConfig, seed: int = SEED
) -> MovingPlatformHandler:
    """Spawns a platform in an Aviary and registers its body.

    Args:
        aviary (Aviary): the simulation.
        config (MovingPlatformHandlerConfig): the platform.
        seed (int): seed of the generator that draws the phases.

    Returns:
        MovingPlatformHandler: the live platform.
    """
    platform = config.instantiate(
        MovingPlatformContext(aviary=aviary, np_random=np.random.default_rng(seed))
    )
    aviary.register_all_new_bodies()
    return platform


def _still_platform_config() -> MovingPlatformHandlerConfig:
    """A platform that does not move.

    Returns:
        MovingPlatformHandlerConfig: the default platform with no oscillation.
    """
    return MovingPlatformHandlerConfig(oscillations=())


def _make_env(
    config: None | QuadXPlatformLandingEnvConfig = None,
) -> QuadXPlatformLandingEnv:
    """Builds the env headless.

    Args:
        config (None | QuadXPlatformLandingEnvConfig): the config; ``None`` is
            the default.

    Returns:
        QuadXPlatformLandingEnv: the env.
    """
    return QuadXPlatformLandingEnv(config)


def _still_landing_config(
    height_above_top: float, flight_mode: int
) -> QuadXPlatformLandingEnvConfig:
    """An env config with a still platform and a fixed spawn above its centre.

    Args:
        height_above_top (float): spawn height above the top face, m.
        flight_mode (int): the flight mode of the vehicle.

    Returns:
        QuadXPlatformLandingEnvConfig: the config.
    """
    platform = _still_platform_config()
    top = platform.rest_position[2] + platform.thickness / 2.0
    return QuadXPlatformLandingEnvConfig(
        platform=platform,
        flight_mode=flight_mode,
        spawn_spread=(0.0, 0.0, 0.0),
        start_pos=(0.0, 0.0, top + height_above_top),
    )


def _action_bounds(env: QuadXPlatformLandingEnv) -> tuple[FloatArray, FloatArray]:
    """The bounds of the env's action space.

    Args:
        env (QuadXPlatformLandingEnv): the env.

    Returns:
        tuple[FloatArray, FloatArray]: the low and the high bounds.
    """
    assert isinstance(env.action_space, spaces.Box)
    return env.action_space.low, env.action_space.high


def _scripted_action(env: QuadXPlatformLandingEnv) -> FloatArray:
    """A flight mode 6 lander: match the platform's velocity, then descend.

    Args:
        env (QuadXPlatformLandingEnv): the env, after a reset.

    Returns:
        FloatArray: the action (vx, vy, vr, vz).
    """
    platform = env.platform
    target = platform.landing_point
    platform_vel = platform.point_velocity(target)
    action = np.zeros(4)
    action[:2] = platform_vel[:2] + 1.5 * env.rel_pos[:2]
    if np.linalg.norm(env.rel_pos[:2]) < 0.1:
        height_above = -env.rel_pos[2]
        action[3] = platform_vel[2] - 0.5 * min(1.0, 2.0 * height_above + 0.3)
    else:
        action[3] = 0.2
    low, high = _action_bounds(env)
    return np.clip(action, low, high)


def _relative_angular_velocity(
    aviary: Aviary, platform: MovingPlatformHandler, time: float, h: float
) -> FloatArray:
    """The angular velocity of the platform by a central finite difference.

    Args:
        aviary (Aviary): the simulation, for the quaternion helpers.
        platform (MovingPlatformHandler): the platform.
        time (float): the time, s.
        h (float): the half step of the difference, s.

    Returns:
        FloatArray: (3,) angular velocity, ground frame.
    """

    def rotation(t: float) -> FloatArray:
        _, euler = platform.pose(t)
        quaternion = aviary.client.getQuaternionFromEuler(euler)
        return np.array(aviary.client.getMatrixFromQuaternion(quaternion)).reshape(3, 3)

    r_dot = (rotation(time + h) - rotation(time - h)) / (2.0 * h)
    skew = r_dot @ rotation(time).T
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]])


# ===========================================================================
# 1. the moving platform handler
# ===========================================================================


def test_platform_pose_is_a_pure_function_of_time() -> None:
    """Two fixed-phase platforms in two Aviaries have the same pose at equal times."""
    config = MovingPlatformHandlerConfig(oscillations=_ALL_AXES, randomize_phase=False)
    aviary_1, aviary_2 = _make_aviary(), _make_aviary()
    try:
        platform_1 = _make_platform(aviary_1, config, seed=1)
        platform_2 = _make_platform(aviary_2, config, seed=2)
        for _ in range(30):
            aviary_1.step()
            aviary_2.step()
            platform_1.track()
            platform_2.track()
        assert aviary_1.elapsed_time == aviary_2.elapsed_time
        np.testing.assert_array_equal(platform_1.position, platform_2.position)
        assert platform_1.quaternion == platform_2.quaternion
        position, quaternion = aviary_1.client.getBasePositionAndOrientation(
            platform_1.body_id
        )
        np.testing.assert_allclose(position, platform_1.position, atol=1e-9)
        np.testing.assert_allclose(quaternion, platform_1.quaternion, atol=1e-9)
    finally:
        aviary_1.disconnect()
        aviary_2.disconnect()


def test_platform_velocity_is_the_derivative_of_its_pose() -> None:
    """`lin_vel` and `ang_vel` match a finite difference of the pose, yaw included."""
    config = MovingPlatformHandlerConfig(oscillations=_ALL_AXES, randomize_phase=False)
    aviary = _make_aviary()
    try:
        platform = _make_platform(aviary, config)
        h = 1e-5
        for _ in range(4):
            for _ in range(37):
                aviary.step()
            platform.track()
            t = aviary.elapsed_time
            position_plus, _ = platform.pose(t + h)
            position_minus, _ = platform.pose(t - h)
            np.testing.assert_allclose(
                platform.lin_vel,
                (position_plus - position_minus) / (2.0 * h),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                platform.ang_vel,
                _relative_angular_velocity(aviary, platform, t, h),
                atol=1e-6,
            )
    finally:
        aviary.disconnect()


def test_platform_phases_come_from_the_generator() -> None:
    """Same seed, same phases; another seed, other phases; fixed phases from the specs."""
    aviary = _make_aviary()
    try:
        random_config = MovingPlatformHandlerConfig()
        phases_a = _make_platform(aviary, random_config, seed=3).phases
        phases_b = _make_platform(aviary, random_config, seed=3).phases
        phases_c = _make_platform(aviary, random_config, seed=4).phases
        np.testing.assert_array_equal(phases_a, phases_b)
        assert not np.array_equal(phases_a, phases_c)
        assert np.all((phases_a >= 0.0) & (phases_a < 2.0 * math.pi))

        fixed_config = MovingPlatformHandlerConfig(
            oscillations=_ALL_AXES, randomize_phase=False
        )
        fixed = _make_platform(aviary, fixed_config, seed=3).phases
        np.testing.assert_array_equal(fixed, [s.phase for s in _ALL_AXES])
    finally:
        aviary.disconnect()


def test_still_platform_does_not_move() -> None:
    """With no oscillation, the platform stays at its rest pose with zero velocity."""
    config = _still_platform_config()
    aviary = _make_aviary()
    try:
        platform = _make_platform(aviary, config)
        for _ in range(120):
            aviary.step()
            platform.track()
        np.testing.assert_array_equal(platform.position, config.rest_position)
        assert platform.quaternion == (0.0, 0.0, 0.0, 1.0)
        np.testing.assert_array_equal(platform.lin_vel, np.zeros(3))
        np.testing.assert_array_equal(platform.ang_vel, np.zeros(3))
    finally:
        aviary.disconnect()


def test_platform_config_rejects_a_platform_below_the_floor() -> None:
    """A rest height that a heave can take through the floor is rejected."""
    with pytest.raises(pydantic.ValidationError, match="rest_position"):
        MovingPlatformHandlerConfig(rest_position=(0.0, 0.0, 0.1))


def test_platform_config_rejects_an_unknown_axis() -> None:
    """An axis that is not a platform degree of freedom is rejected."""
    with pytest.raises(pydantic.ValidationError, match="axis"):
        PlatformOscillationSpec.model_validate(
            {"axis": "surge", "amplitude": 0.1, "period": 1.0}
        )


@pytest.mark.slow
def test_platform_carries_a_resting_vehicle() -> None:
    """A vehicle with its motors off rides the moving platform for 3 s."""
    config = MovingPlatformHandlerConfig(randomize_phase=False)
    top = config.rest_position[2] + config.thickness / 2.0
    aviary = _make_aviary(start_pos=(0.0, 0.0, top + 0.02))
    try:
        platform = _make_platform(aviary, config)
        aviary.set_mode(0)
        aviary.set_setpoint(0, np.zeros(4))
        drone_id = aviary.drones[0].Id
        speeds = []
        for step in range(360):
            aviary.step()
            platform.track()
            assert not np.any(aviary.contact_array[aviary.planeId])
            if step < 60:
                continue
            position, _ = aviary.client.getBasePositionAndOrientation(drone_id)
            velocity, _ = aviary.client.getBaseVelocity(drone_id)
            relative = np.array(velocity) - platform.point_velocity(np.array(position))
            speeds.append(float(np.linalg.norm(relative)))
        assert np.mean(speeds) < 0.05
    finally:
        aviary.disconnect()


# ===========================================================================
# 2. the Gymnasium API
# ===========================================================================

_CHECK_ENV_CONFIGS = [
    QuadXPlatformLandingEnvConfig(angle_representation=angle, sparse_reward=sparse)
    for angle in ("euler", "quaternion")
    for sparse in (True, False)
]


@pytest.mark.parametrize("config", slow_except(_CHECK_ENV_CONFIGS, {0}))
def test_check_env(config: QuadXPlatformLandingEnvConfig) -> None:
    """The env passes Gymnasium's `check_env` with no unexpected warning."""
    env = _make_env(config)
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            check_env(env.unwrapped, skip_render_check=True)
        for warning_message in caught_warnings:
            assert isinstance(warning_message.message, Warning)
            if warning_message.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
                raise Error(f"Unexpected warning: {warning_message.message}")
    finally:
        env.close()


def test_seeded_determinism() -> None:
    """The same seed and the same actions give bitwise-equal episodes."""
    env_1, env_2 = _make_env(), _make_env()
    try:
        obs_1, info_1 = env_1.reset(seed=SEED)
        obs_2, info_2 = env_2.reset(seed=SEED)
        assert data_equivalence(obs_1, obs_2)
        assert data_equivalence(info_1, info_2)
        env_1.action_space.seed(SEED)
        for _ in range(60):
            action = env_1.action_space.sample()
            result_1 = env_1.step(action)
            result_2 = env_2.step(action)
            assert data_equivalence(result_1, result_2)
            if result_1[2] or result_1[3]:
                break
    finally:
        env_1.close()
        env_2.close()


def test_observation_is_inside_its_space() -> None:
    """Every observation of 100 random steps is inside the observation space."""
    env = _make_env()
    try:
        obs, _ = env.reset(seed=SEED)
        assert obs.shape == (31,)
        assert obs in env.observation_space
        env.action_space.seed(SEED)
        for _ in range(100):
            obs, _, termination, truncation, _ = env.step(env.action_space.sample())
            assert obs in env.observation_space
            if termination or truncation:
                obs, _ = env.reset()
                assert obs in env.observation_space
    finally:
        env.close()


@pytest.mark.slow
def test_rgb_array_render() -> None:
    """An `rgb_array` frame is a (height, width, 3) uint8 image."""
    config = QuadXPlatformLandingEnvConfig(render_resolution=(32, 48))
    env = QuadXPlatformLandingEnv(config, render_mode="rgb_array")
    try:
        env.reset(seed=SEED)
        env.step(np.zeros(4))
        frame = env.render()
        assert frame.shape == (32, 48, 3)
        assert frame.dtype == np.uint8
    finally:
        env.close()


# ===========================================================================
# 3. the config
# ===========================================================================


def test_config_round_trip() -> None:
    """The config survives JSON with its value, hash and concrete classes."""
    config = QuadXPlatformLandingEnvConfig(
        platform=MovingPlatformHandlerConfig(oscillations=_ALL_AXES)
    )
    restored = QuadXPlatformLandingEnvConfig.model_validate_json(
        config.model_dump_json()
    )
    assert restored == config
    assert restored.hash == config.hash
    assert type(restored.platform) is MovingPlatformHandlerConfig
    assert all(
        type(s) is PlatformOscillationSpec for s in restored.platform.oscillations
    )
    assert restored.platform.oscillations == _ALL_AXES


def test_config_rejects_a_spawn_inside_the_platform() -> None:
    """A spawn box that reaches the platform is rejected."""
    with pytest.raises(pydantic.ValidationError, match="spawn_spread"):
        QuadXPlatformLandingEnvConfig(spawn_spread=(1.0, 1.0, 1.2))


def test_config_rejects_a_task_outside_the_dome() -> None:
    """A dome smaller than the spawn box is rejected."""
    with pytest.raises(pydantic.ValidationError, match="flight_dome_size"):
        QuadXPlatformLandingEnvConfig(flight_dome_size=1.0)


def test_config_rejects_a_settle_speed_above_the_touchdown_speed() -> None:
    """A settle speed at or above the touchdown speed is rejected."""
    with pytest.raises(pydantic.ValidationError, match="max_settle_speed"):
        QuadXPlatformLandingEnvConfig(max_settle_speed=1.5)


def test_config_accepts_flight_mode_zero() -> None:
    """Flight mode 0 builds, with the rate and thrust action bounds."""
    env = _make_env(QuadXPlatformLandingEnvConfig(flight_mode=0))
    try:
        low, high = _action_bounds(env)
        np.testing.assert_array_equal(low, [-math.pi, -math.pi, -math.pi, 0.0])
        np.testing.assert_array_equal(high, [math.pi, math.pi, math.pi, 0.8])
    finally:
        env.close()


def test_default_action_space_is_ground_velocity() -> None:
    """The default flight mode 6 has the (vx, vy, vr, vz) bounds of plus or minus pi."""
    env = _make_env()
    try:
        low, high = _action_bounds(env)
        np.testing.assert_array_equal(low, [-math.pi] * 4)
        np.testing.assert_array_equal(high, [math.pi] * 4)
    finally:
        env.close()


def test_env_rejects_a_config_of_the_wrong_type() -> None:
    """The config of another env raises `TypeError`."""
    with pytest.raises(TypeError, match="QuadXPlatformLandingEnvConfig"):
        QuadXPlatformLandingEnv(QuadXHoverEnvConfig())  # pyright: ignore[reportArgumentType]


def test_reset_rejects_an_unknown_option() -> None:
    """An unknown reset option raises."""
    env = _make_env()
    try:
        with pytest.raises(pydantic.ValidationError, match="x"):
            env.reset(seed=SEED, options={"x": 1})
    finally:
        env.close()


def test_platform_before_reset_raises() -> None:
    """The live platform does not exist before the first reset."""
    env = _make_env()
    try:
        with pytest.raises(RuntimeError, match="reset"):
            _ = env.platform
    finally:
        env.close()


# ===========================================================================
# 4. the task
# ===========================================================================


def test_floor_contact_step_reward_is_the_failure_penalty() -> None:
    """A vehicle in the floor ends the step at exactly the failure penalty."""
    env = _make_env()
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBasePositionAndOrientation(
            env.aviary.drones[0].Id, [0.0, 0.0, -0.1], [0.0, 0.0, 0.0, 1.0]
        )
        _, reward, termination, _, info = env.step(np.zeros(4))
        assert termination and info["collision"]
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_hard_landing_is_a_failure() -> None:
    """A touchdown at 3 m/s ends the episode at exactly the failure penalty.

    The motors are off (flight mode 0, zero thrust): in flight mode 6 a zero
    action commands zero vertical velocity, which brakes the fall before the
    vehicle reaches the platform.
    """
    env = _make_env(_still_landing_config(height_above_top=0.3, flight_mode=0))
    try:
        env.reset(seed=SEED)
        env.aviary.client.resetBaseVelocity(
            env.aviary.drones[0].Id, (0.0, 0.0, -3.0), (0.0, 0.0, 0.0)
        )
        termination = truncation = False
        reward = 0.0
        info = {}
        for _ in range(10):
            _, reward, termination, truncation, info = env.step(np.zeros(4))
            if termination or truncation:
                break
        assert termination
        assert info["hard_landing"]
        assert not info["env_complete"]
        assert reward == FAILURE_PENALTY
    finally:
        env.close()


def test_soft_landing_completes_the_episode() -> None:
    """A vehicle dropped 2 cm onto a still platform completes the landing."""
    config = _still_landing_config(height_above_top=0.02, flight_mode=0)
    env = _make_env(config)
    try:
        env.reset(seed=SEED)
        termination = truncation = False
        reward = 0.0
        info = {}
        for _ in range(60):
            _, reward, termination, truncation, info = env.step(np.zeros(4))
            if termination or truncation:
                break
        assert termination and not truncation
        assert info["env_complete"]
        assert not info["hard_landing"]
        assert info["platform_contact"]
        assert reward >= config.landing_bonus - 1.0
    finally:
        env.close()


def test_contact_off_the_footprint_does_not_complete() -> None:
    """Contact counts as settled only over the top face and above its plane."""
    env = _make_env(_still_landing_config(height_above_top=0.3, flight_mode=6))
    try:
        env.reset(seed=SEED)
        half_length = env.config.platform.length / 2.0
        for position, expected in (
            ((0.0, 0.0, 0.02), True),
            ((half_length + 0.05, 0.0, 0.02), False),
            ((0.0, 0.0, -0.06), False),
        ):
            env.platform_contact = env.previous_platform_contact = True
            env.rel_vel = np.zeros(3)
            env.previous_rel_vel = np.zeros(3)
            env.tilt = 0.0
            env.platform_frame_pos = np.array(position)
            env.settle_time = 0.0
            env.compute_term_trunc_reward()
            assert env.settled is expected
            assert (env.settle_time > 0.0) is expected
    finally:
        env.close()


def test_sparse_reward_has_no_dense_terms() -> None:
    """With sparse rewards, a step in flight earns exactly the step reward."""
    env = _make_env(QuadXPlatformLandingEnvConfig(sparse_reward=True))
    try:
        env.reset(seed=SEED)
        for _ in range(10):
            _, reward, termination, truncation, _ = env.step(np.zeros(4))
            assert not (termination or truncation)
            assert reward == env.step_reward
    finally:
        env.close()


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scripted_lander_lands(seed: int) -> None:
    """A velocity-matching scripted lander completes the landing."""
    env = _make_env()
    try:
        env.reset(seed=seed)
        termination = truncation = False
        info = {}
        while not (termination or truncation):
            _, _, termination, truncation, info = env.step(_scripted_action(env))
        assert termination and not truncation
        assert info["env_complete"]
        assert not info["hard_landing"]
    finally:
        env.close()
