"""Renders the clips and the poster images of the documentation, headless.

Each clip comes from a real preset or a real environment. The script steps
the simulation in PyBullet ``DIRECT`` mode and takes each frame with the
software renderer of PyBullet, thus it needs no display. Each scene has a fixed
seed and a scripted command, so two runs give the same frames.

For each scene the script writes, into ``docs_source/_static/clips/``:

- ``<name>.mp4`` (H.264): a loop of 5 s, 480 x 360;
- ``<name>.jpg``: the poster frame.

It also copies each environment poster into ``readme_assets/posters/``.

Usage::

    uv run python tools/docs_render_clips.py             # all scenes
    uv run python tools/docs_render_clips.py NAME ...    # only these scenes
    uv run python tools/docs_render_clips.py --list

The script needs ``ffmpeg`` with the ``libx264`` encoder.
It adds no dependency to the project.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import gymnasium
import numpy as np
import pybullet

from PyFlyt.base.types import FloatArray
from PyFlyt.core import Aviary, AviaryConfig
from PyFlyt.core.vehicles import (
    AIRSHIP_DEFAULT,
    FIXEDWING_DEFAULT,
    QUADPLANE_DEFAULT,
    QUADX_CF2X,
    ROCKET_DEFAULT,
)
from PyFlyt.core.vehicles.presets import HEX_X
from PyFlyt.gym_envs import (
    AirshipStationKeepingEnvConfig,
    FixedwingThermalSoaringEnvConfig,
    FixedwingWaypointsEnvConfig,
    MultirotorRotorFaultEnvConfig,
    MultirotorWaypointsEnvConfig,
    QuadXBallInCupEnvConfig,
    QuadXGatesEnvConfig,
    QuadXHoverEnvConfig,
    QuadXObstacleAvoidanceEnvConfig,
    QuadXPlatformLandingEnvConfig,
    QuadXPoleBalanceEnvConfig,
    QuadXPoleWaypointsEnvConfig,
    QuadXWaypointsEnvConfig,
    RocketLandingEnvConfig,
    RotorFaultSampler,
)
from PyFlyt.pz_envs import (
    MAFixedwingDogfightEnvConfig,
    MAQuadXFormationEnvConfig,
    MAQuadXHoverEnvConfig,
    MAQuadXPursuitEvasionEnvConfig,
    MAQuadXSlungLoadEnvConfig,
    MARelayScoutEnvConfig,
)
from PyFlyt.pz_envs.mixed_envs.ma_relay_scout_env import RELAY_ID

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "docs_source" / "_static" / "clips"
POSTERS = ROOT / "readme_assets" / "posters"

WIDTH, HEIGHT = 480, 360
FPS = 20
SECONDS = 5
FRAMES = FPS * SECONDS

Frame = np.ndarray
Scene = Callable[[], Iterator[Frame]]


def capture(
    aviary: Aviary,
    target: FloatArray,
    distance: float,
    yaw: float,
    pitch: float = -18.0,
    fov: float = 50.0,
) -> Frame:
    """Takes one frame of an Aviary with the software renderer.

    Args:
        aviary (Aviary): the simulation.
        target (FloatArray): the point that the camera looks at.
        distance (float): the distance from the camera to the target, in m.
        yaw (float): the yaw angle of the camera, in degrees.
        pitch (float): the pitch angle of the camera, in degrees.
        fov (float): the field of view, in degrees.

    Returns:
        Frame: a (HEIGHT, WIDTH, 3) uint8 RGB image.
    """
    view = aviary.client.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[float(v) for v in target],
        distance=distance,
        yaw=yaw,
        pitch=pitch,
        roll=0.0,
        upAxisIndex=2,
    )
    projection = aviary.client.computeProjectionMatrixFOV(
        fov=fov, aspect=WIDTH / HEIGHT, nearVal=0.02, farVal=400.0
    )
    _, _, rgba, _, _ = aviary.client.getCameraImage(
        width=WIDTH,
        height=HEIGHT,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=pybullet.ER_TINY_RENDERER,
        shadow=1,
        lightDirection=[0.4, -0.6, 1.0],
    )
    return np.asarray(rgba, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3]


def capture_from(
    aviary: Aviary, eye: FloatArray, target: FloatArray, fov: float = 50.0
) -> Frame:
    """Takes one frame from a camera at ``eye`` that looks at ``target``.

    Args:
        aviary (Aviary): the simulation.
        eye (FloatArray): the position of the camera, in m.
        target (FloatArray): the point that the camera looks at, in m.
        fov (float): the field of view, in degrees.

    Returns:
        Frame: a (HEIGHT, WIDTH, 3) uint8 RGB image.
    """
    view = aviary.client.computeViewMatrix(
        cameraEyePosition=[float(v) for v in eye],
        cameraTargetPosition=[float(v) for v in target],
        cameraUpVector=[0.0, 0.0, 1.0],
    )
    projection = aviary.client.computeProjectionMatrixFOV(
        fov=fov, aspect=WIDTH / HEIGHT, nearVal=0.05, farVal=600.0
    )
    _, _, rgba, _, _ = aviary.client.getCameraImage(
        width=WIDTH,
        height=HEIGHT,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=pybullet.ER_TINY_RENDERER,
        shadow=1,
        lightDirection=[0.4, -0.6, 1.0],
    )
    return np.asarray(rgba, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3]


class ChaseCamera:
    """A camera behind and to the side of a moving vehicle.

    The camera follows the heading of the vehicle with a lag, so that a turn
    shows as a slow swing of the view and not as a jump. Thus the vehicle
    stays near the centre of the frame and fills a fixed part of it.
    """

    def __init__(self, back: float, side: float, up: float, lag: float = 0.85) -> None:
        """Sets the offset of the camera from the vehicle.

        Args:
            back (float): the distance behind the vehicle, in m.
            side (float): the distance to the right of the vehicle, in m.
            up (float): the height above the vehicle, in m.
            lag (float): 0 follows the heading at once, near 1 follows it slowly.
        """
        self.back, self.side, self.up, self.lag = back, side, up, lag
        self.heading: None | FloatArray = None

    def frame(self, aviary: Aviary, position: FloatArray, yaw: float) -> Frame:
        """Takes one frame of the vehicle at ``position`` with heading ``yaw``.

        Args:
            aviary (Aviary): the simulation.
            position (FloatArray): the position of the vehicle, in m.
            yaw (float): the heading of the vehicle, in rad.

        Returns:
            Frame: a (HEIGHT, WIDTH, 3) uint8 RGB image.
        """
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        if self.heading is None:
            self.heading = heading
        self.heading = self.lag * self.heading + (1.0 - self.lag) * heading
        forward = np.array([*self.heading / np.linalg.norm(self.heading), 0.0])
        right = np.array([forward[1], -forward[0], 0.0])
        eye = position - self.back * forward + self.side * right + [0.0, 0.0, self.up]
        return capture_from(aviary, eye, position + 0.5 * forward)


def landing_burn(state: np.ndarray, floor: float = 3.0) -> float:
    """The booster ignition of a landing burn, from the state of a rocket.

    The lowest throttle of the booster lifts the rocket, so the burn starts
    only when the rocket needs all of its height to stop above ``floor``.

    Args:
        state (np.ndarray): the (4, 3) state of the rocket.
        floor (float): the height at which the rocket stops, in m.

    Returns:
        float: 1.0 to light the booster, else 0.0.
    """
    height, speed = state[3][2], state[2][2]
    # 8 m/s^2: the net deceleration of the booster at its lowest throttle
    return 1.0 if speed < -0.5 and speed * speed / 16.0 > height - floor else 0.0


def steps_per_frame(rate_hz: int) -> int:
    """How many steps at a rate make one frame.

    Args:
        rate_hz (int): the rate of the steps.

    Returns:
        int: the number of steps, 1 or more.
    """
    return max(1, rate_hz // FPS)


# --------------------------------------------------------------------------- #
# scenes of the vehicle classes: an Aviary with one preset
# --------------------------------------------------------------------------- #


def preset_scene(
    config: AviaryConfig,
    mode: int | list[int],
    command: Callable[[Aviary, int], None],
    distance: float,
    pitch: float = -18.0,
    yaw_rate: float = 0.6,
    focus: int = 0,
) -> Iterator[Frame]:
    """Renders an Aviary with a scripted setpoint.

    Args:
        config (AviaryConfig): the simulation.
        mode (int | list[int]): the flight mode of the vehicles.
        command (Callable[[Aviary, int], None]): sets the setpoints for a frame.
        distance (float): the distance of the camera, in m.
        pitch (float): the pitch angle of the camera, in degrees.
        yaw_rate (float): how far the camera turns for each frame, in degrees.
        focus (int): the index of the vehicle that the camera follows.

    Yields:
        Frame: the frames of the clip.
    """
    aviary = config.instantiate(np_random=np.random.default_rng(0))
    aviary.set_mode(mode)
    control_hz = int(round(1.0 / aviary.step_period))
    for index in range(FRAMES):
        command(aviary, index)
        for _ in range(steps_per_frame(control_hz)):
            aviary.step()
        target = aviary.state(focus)[3]
        yield capture(aviary, target, distance, 35.0 + yaw_rate * index, pitch)
    aviary.disconnect()


def multirotor() -> Iterator[Frame]:
    """A hexacopter and a quadrotor that fly a circle in position control.

    Yields:
        Frame: the frames of the clip.
    """
    config = AviaryConfig(
        drones=[
            HEX_X.with_pose(start_pos=(0.0, 0.0, 1.0)),
            QUADX_CF2X.with_pose(start_pos=(0.6, 0.0, 1.0)),
        ]
    )

    def command(aviary: Aviary, index: int) -> None:
        angle = 2.0 * np.pi * index / FRAMES
        aviary.set_setpoint(
            0, np.array([0.5 * np.sin(angle), 0.5 - 0.5 * np.cos(angle), 0.0, 1.2])
        )
        aviary.set_setpoint(1, np.array([0.6, 0.3 * np.sin(angle), angle, 1.0]))

    yield from preset_scene(config, 7, command, distance=1.7, pitch=-20.0)


def fixedwing() -> Iterator[Frame]:
    """The fixed-wing preset in a gentle turn.

    Yields:
        Frame: the frames of the clip.
    """
    config = AviaryConfig(
        drones=[FIXEDWING_DEFAULT.with_pose(start_pos=(0.0, 0.0, 12.0))]
    )

    aviary = config.instantiate(np_random=np.random.default_rng(0))
    aviary.set_mode(0)
    per_frame = steps_per_frame(int(round(1.0 / aviary.step_period)))
    camera = ChaseCamera(back=4.2, side=1.6, up=1.1)
    for index in range(FRAMES):
        roll = 0.25 * np.sin(2.0 * np.pi * index / FRAMES)
        aviary.set_setpoint(0, np.array([roll, 0.05, 0.0, 0.7]))
        for _ in range(per_frame):
            aviary.step()
        state = aviary.state(0)
        yield camera.frame(aviary, state[3], state[1][2])
    aviary.disconnect()


def rocket() -> Iterator[Frame]:
    """The rocket preset with its booster on.

    Yields:
        Frame: the frames of the clip.
    """
    config = AviaryConfig(drones=[ROCKET_DEFAULT.with_pose(start_pos=(0.0, 0.0, 30.0))])

    def command(aviary: Aviary, index: int) -> None:
        ignition = landing_burn(aviary.state(0))
        aviary.set_setpoint(0, np.array([0.0, 0.0, 0.0, ignition, 0.0, 0.0, 0.0]))

    # the rocket is 5.7 m tall: at 13 m it fills about half the frame height,
    # and the camera looks down so that the ground is behind it
    yield from preset_scene(
        config, 0, command, distance=13.0, pitch=-28.0, yaw_rate=0.8
    )


def quadplane() -> Iterator[Frame]:
    """The quadplane preset in a hover on its lift rotors.

    Yields:
        Frame: the frames of the clip.
    """
    config = AviaryConfig(
        drones=[QUADPLANE_DEFAULT.with_pose(start_pos=(0.0, 0.0, 3.0))]
    )

    def command(aviary: Aviary, index: int) -> None:
        angle = 2.0 * np.pi * index / FRAMES
        aviary.set_setpoint(0, np.array([0.0, 0.0, 0.5 * np.sin(angle), 3.5]))

    yield from preset_scene(config, 7, command, distance=5.0, pitch=-20.0)


def airship() -> Iterator[Frame]:
    """The airship preset in forward flight.

    Yields:
        Frame: the frames of the clip.
    """
    config = AviaryConfig(drones=[AIRSHIP_DEFAULT.with_pose(start_pos=(0.0, 0.0, 8.0))])

    def command(aviary: Aviary, index: int) -> None:
        aviary.set_setpoint(0, np.array([0.6, 0.15, 0.2]))

    yield from preset_scene(config, 0, command, distance=9.0, pitch=-10.0)


# --------------------------------------------------------------------------- #
# scenes of the environments: a real environment with a scripted action
# --------------------------------------------------------------------------- #


def gym_scene(
    env: object,
    action: Callable[[object, int], FloatArray],
    distance: float,
    pitch: float = -18.0,
    yaw_rate: float = 0.6,
    yaw: float = 35.0,
    look_at: None | Callable[[object], FloatArray] = None,
    options: None | dict[str, object] = None,
) -> Iterator[Frame]:
    """Renders a Gymnasium environment with a scripted action.

    If the episode ends, the environment resets with the next seed.

    Args:
        env (object): the environment, made with ``render_mode=None``.
        action (Callable[[object, int], FloatArray]): gives the action of a frame.
        distance (float): the distance of the camera, in m.
        pitch (float): the pitch angle of the camera, in degrees.
        yaw_rate (float): how far the camera turns for each frame, in degrees.
        yaw (float): the yaw angle of the camera at the start, in degrees.
        look_at (None | Callable[[object], FloatArray]): gives the camera
            target; the default is the position of the vehicle.
        options (None | dict[str, object]): the options of each ``reset``.

    Yields:
        Frame: the frames of the clip.
    """
    seed = 0
    env.reset(seed=seed, options=options)  # pyright: ignore[reportAttributeAccessIssue]
    per_frame = steps_per_frame(env.config.agent_hz)  # pyright: ignore[reportAttributeAccessIssue]
    for index in range(FRAMES):
        for _ in range(per_frame):
            _, _, termination, truncation, _ = env.step(action(env, index))  # pyright: ignore[reportAttributeAccessIssue]
            if termination or truncation:
                seed += 1
                env.reset(seed=seed, options=options)  # pyright: ignore[reportAttributeAccessIssue]
        aviary: Aviary = env.aviary  # pyright: ignore[reportAttributeAccessIssue]
        target = look_at(env) if look_at is not None else aviary.state(0)[3]
        yield capture(aviary, target, distance, yaw + yaw_rate * index, pitch)
    env.close()  # pyright: ignore[reportAttributeAccessIssue]


def hold(position: tuple[float, float, float]) -> Callable[[object, int], FloatArray]:
    """An action for flight mode 7 that holds a position.

    Args:
        position (tuple[float, float, float]): the position to hold.

    Returns:
        Callable[[object, int], FloatArray]: the action function.
    """
    setpoint = np.array([position[0], position[1], 0.0, position[2]])
    return lambda env, index: setpoint


def to_waypoint(env: object, index: int) -> FloatArray:
    """An action for flight mode 7 that flies to the next waypoint.

    Args:
        env (object): a waypoint environment.
        index (int): the index of the frame.

    Returns:
        FloatArray: the setpoint ``x, y, yaw, z``.
    """
    target = env.waypoints.targets[0]  # pyright: ignore[reportAttributeAccessIssue]
    return np.array([target[0], target[1], 0.0, target[2]])


def quadx_hover() -> Iterator[Frame]:
    """``PyFlyt/QuadX-Hover-v5``: the quadrotor holds the hover point.

    Yields:
        Frame: the frames of the clip.
    """
    env = QuadXHoverEnvConfig(flight_mode=7, start_pos=(0.4, -0.3, 0.6)).instantiate()
    yield from gym_scene(env, hold((0.0, 0.0, 1.0)), distance=0.8, pitch=-22.0)


def quadx_waypoints() -> Iterator[Frame]:
    """``PyFlyt/QuadX-Waypoints-v5``: the quadrotor flies to each waypoint.

    Yields:
        Frame: the frames of the clip.
    """
    env = QuadXWaypointsEnvConfig(flight_mode=7, flight_dome_size=3.0).instantiate()
    yield from gym_scene(env, to_waypoint, distance=1.5, pitch=-24.0)


def quadx_gates() -> Iterator[Frame]:
    """``PyFlyt/QuadX-Gates-v4``: the quadrotor flies to the next gate.

    Yields:
        Frame: the frames of the clip.
    """
    env = QuadXGatesEnvConfig(flight_mode=7, flight_dome_size=30.0).instantiate()

    def action(env: object, index: int) -> FloatArray:
        target = env.targets[0]  # pyright: ignore[reportAttributeAccessIssue]
        return np.array([target[0], target[1], 0.0, target[2]])

    yield from gym_scene(
        env, action, distance=3.2, pitch=-16.0, yaw=200.0, yaw_rate=0.3
    )


def quadx_pole_balance() -> Iterator[Frame]:
    """``PyFlyt/QuadX-Pole-Balance-v5``: the quadrotor holds position below the pole.

    Yields:
        Frame: the frames of the clip.
    """
    env = QuadXPoleBalanceEnvConfig(flight_mode=7).instantiate()
    yield from gym_scene(
        env,
        hold((0.0, 0.0, 1.0)),
        distance=2.6,
        pitch=-10.0,
        look_at=lambda env: env.aviary.state(0)[3] + np.array([0.0, 0.0, 0.5]),  # pyright: ignore[reportAttributeAccessIssue]
    )


def quadx_pole_waypoints() -> Iterator[Frame]:
    """``PyFlyt/QuadX-Pole-Waypoints-v5``: the quadrotor carries the pole to a waypoint.

    Yields:
        Frame: the frames of the clip.
    """
    env = QuadXPoleWaypointsEnvConfig(flight_mode=7).instantiate()
    yield from gym_scene(env, to_waypoint, distance=2.6, pitch=-16.0)


def quadx_ball_in_cup() -> Iterator[Frame]:
    """``PyFlyt/QuadX-Ball-In-Cup-v5``: the quadrotor moves and the ball swings.

    Yields:
        Frame: the frames of the clip.
    """
    env = QuadXBallInCupEnvConfig(flight_mode=7).instantiate()

    def action(env: object, index: int) -> FloatArray:
        sway = 0.6 * np.sin(2.0 * np.pi * index / (FRAMES / 2))
        return np.array([sway, 0.0, 0.0, 2.0])

    yield from gym_scene(env, action, distance=1.8, pitch=-10.0)


def fixedwing_waypoints() -> Iterator[Frame]:
    """``PyFlyt/Fixedwing-Waypoints-v5``: the plane flies level with a slow roll.

    Yields:
        Frame: the frames of the clip.
    """
    env = FixedwingWaypointsEnvConfig().instantiate()

    env.reset(seed=0)
    per_frame = steps_per_frame(env.config.agent_hz)
    camera = ChaseCamera(back=4.2, side=1.6, up=1.1)
    for index in range(FRAMES):
        roll = 0.06 * np.sin(2.0 * np.pi * index / FRAMES)
        for _ in range(per_frame):
            env.step(np.array([roll, 0.02, 0.0, 0.7]))
        state = env.aviary.state(0)
        yield camera.frame(env.aviary, state[3], state[1][2])
    env.close()


def rocket_landing() -> Iterator[Frame]:
    """``PyFlyt/Rocket-Landing-v5``: the rocket falls, then lands on the pad with a burn.

    After the episode ends, the last frame stays until the clip ends.

    Yields:
        Frame: the frames of the clip.
    """
    env = RocketLandingEnvConfig(start_pos=(0.0, 0.0, 30.0)).instantiate()
    env.reset(seed=0, options={"randomize_drop": False, "accelerate_drop": False})
    per_frame = steps_per_frame(env.config.agent_hz)
    ended = False
    for index in range(FRAMES):
        for _ in range(per_frame):
            if ended:
                break
            ignition = landing_burn(env.aviary.state(0))
            action = np.array([0.0, 0.0, 0.0, ignition, 0.0, 0.0, 0.0])
            _, _, termination, truncation, _ = env.step(action)
            ended = termination or truncation
        target = env.aviary.state(0)[3]
        yield capture(env.aviary, target, 15.0, 35.0 + 0.5 * index, -26.0)
    env.close()


def ma_quadx_hover() -> Iterator[Frame]:
    """``MAQuadXHoverEnv``: each quadrotor holds its start position.

    Yields:
        Frame: the frames of the clip.
    """
    config = MAQuadXHoverEnvConfig(flight_mode=7)
    env = config.instantiate()
    env.reset(seed=0)
    per_frame = steps_per_frame(config.agent_hz)
    for index in range(FRAMES):
        bob = 0.15 * np.sin(2.0 * np.pi * index / FRAMES)
        for _ in range(per_frame):
            actions = {
                agent: np.array([pos[0], pos[1], 0.0, pos[2] + bob * (-1) ** i])
                for i, (agent, pos) in enumerate(zip(env.agents, config.start_pos))
            }
            env.step(actions)
        yield capture(
            env.aviary, np.array([0.0, 0.0, 1.0]), 2.9, 30.0 + 0.7 * index, -24.0
        )
    env.close()


def pursuit(env: object) -> dict[str, FloatArray]:
    """Actions that turn each aircraft toward the nearest aircraft of the other team.

    Args:
        env (object): a ``MAFixedwingDogfightEnv``.

    Returns:
        dict[str, FloatArray]: the action of each agent that is alive.
    """
    states = env.aviary.all_states  # pyright: ignore[reportAttributeAccessIssue]
    team_size = len(states) // 2
    actions = {}
    for agent in env.agents:  # pyright: ignore[reportAttributeAccessIssue]
        index = env.possible_agents.index(agent)  # pyright: ignore[reportAttributeAccessIssue]
        (roll, pitch, yaw), position = states[index][1], states[index][3]
        enemies = [
            state[3]
            for other, state in enumerate(states)
            if (other < team_size) != (index < team_size)
        ]
        target = min(enemies, key=lambda enemy: np.linalg.norm(enemy - position))
        bearing = np.arctan2(target[1] - position[1], target[0] - position[0])
        error = (bearing - yaw + np.pi) % (2.0 * np.pi) - np.pi
        bank = np.clip(0.8 * error, -0.6, 0.6)
        # a negative pitch command lifts the nose; hold a height of about 30 m
        lift = -0.3 * abs(roll) + 0.5 * pitch + 0.03 * (position[2] - 30.0) - 0.03
        actions[agent] = np.array(
            [np.clip(1.0 * (bank - roll), -1, 1), np.clip(lift, -1, 1), 0.0, 0.6]
        )
    return actions


def ma_fixedwing_dogfight() -> Iterator[Frame]:
    """``MAFixedwingDogfightEnv``: each aircraft turns toward an enemy.

    A chase camera follows the first aircraft; the others pass through the view.

    Yields:
        Frame: the frames of the clip.
    """
    config = MAFixedwingDogfightEnvConfig(
        team_size=2,
        spawn_min_radius=2.0,
        spawn_max_radius=2.5,
        spawn_min_height=30.0,
        spawn_max_height=30.5,
    )
    env = config.instantiate()
    env.reset(seed=3)
    per_frame = steps_per_frame(config.agent_hz)
    camera = ChaseCamera(back=5.0, side=1.8, up=1.6, lag=0.8)
    for index in range(FRAMES):
        for _ in range(per_frame):
            actions = pursuit(env)
            if actions:
                env.step(actions)
        state = env.aviary.state(0)
        yield camera.frame(env.aviary, state[3], state[1][2])
    env.close()


# --------------------------------------------------------------------------- #
# scenes of the unverified environments
# --------------------------------------------------------------------------- #


def avoid_pillars(env: object, index: int) -> FloatArray:
    """An action for flight mode 6 that flies to the goal around the pillars.

    It reads the simulation: an attraction to the goal, plus a push away from
    and around each pillar closer than 1 m, toward the side of the goal.

    Args:
        env (object): a ``QuadXObstacleAvoidanceEnv`` in flight mode 6.
        index (int): the index of the frame.

    Returns:
        FloatArray: the ground-frame velocity setpoint ``vx, vy, vr, vz``.
    """
    speed, repel_range, repel_gain = 1.0, 1.0, 1.5
    aviary: Aviary = env.aviary  # pyright: ignore[reportAttributeAccessIssue]
    goal = env.goal  # pyright: ignore[reportAttributeAccessIssue]
    position = aviary.state(0)[-1]
    to_goal = goal[:2] - position[:2]
    velocity = speed * to_goal / max(float(np.linalg.norm(to_goal)), 1e-6)
    for spec in aviary.config.obstacles:
        offset = position[:2] - np.array(spec.position[:2])
        surface = float(np.linalg.norm(offset)) - spec.half_extents[0]
        if surface < repel_range:
            away = offset / np.linalg.norm(offset)
            push = repel_gain * (1.0 / max(surface, 0.05) - 1.0 / repel_range)
            around = np.array([-away[1], away[0]])
            if around @ to_goal < 0.0:
                around = -around
            velocity += push * (away + around)
    norm = float(np.linalg.norm(velocity))
    if norm > speed:
        velocity *= speed / norm
    start_height = env.config.start_pos[2]  # pyright: ignore[reportAttributeAccessIssue]
    climb = 2.0 * (start_height - position[2])
    return np.array([velocity[0], velocity[1], 0.0, climb])


def quadx_obstacle_avoidance() -> Iterator[Frame]:
    """``PyFlyt/QuadX-Obstacle-Avoidance-v0``: the quadrotor flies between the pillars.

    Yields:
        Frame: the frames of the clip.
    """
    env = QuadXObstacleAvoidanceEnvConfig(flight_mode=6).instantiate()
    yield from gym_scene(env, avoid_pillars, distance=4.0, pitch=-60.0)


def land_on_platform(env: object, index: int) -> FloatArray:
    """An action for flight mode 6 that matches the platform velocity, then descends.

    Args:
        env (object): a ``QuadXPlatformLandingEnv`` in flight mode 6.
        index (int): the index of the frame.

    Returns:
        FloatArray: the action ``vx, vy, vr, vz``.
    """
    platform = env.platform  # pyright: ignore[reportAttributeAccessIssue]
    rel_pos = env.rel_pos  # pyright: ignore[reportAttributeAccessIssue]
    space = env.action_space  # pyright: ignore[reportAttributeAccessIssue]
    platform_vel = platform.point_velocity(platform.landing_point)
    action = np.zeros(4)
    action[:2] = platform_vel[:2] + 1.5 * rel_pos[:2]
    if np.linalg.norm(rel_pos[:2]) < 0.1:
        action[3] = platform_vel[2] - 0.5 * min(1.0, -2.0 * rel_pos[2] + 0.3)
    else:
        action[3] = 0.2
    return np.clip(action, space.low, space.high)


def quadx_platform_landing() -> Iterator[Frame]:
    """``PyFlyt/QuadX-Platform-Landing-v0``: the quadrotor lands on the moving platform.

    Yields:
        Frame: the frames of the clip.
    """
    env = QuadXPlatformLandingEnvConfig().instantiate()
    yield from gym_scene(
        env,
        land_on_platform,
        distance=2.5,
        pitch=-20.0,
        look_at=lambda env: 0.5 * (env.platform.landing_point + env.aviary.state(0)[3]),  # pyright: ignore[reportAttributeAccessIssue]
    )


def multirotor_waypoints() -> Iterator[Frame]:
    """``PyFlyt/Multirotor-Waypoints-v0``: an octorotor flies to each waypoint.

    Yields:
        Frame: the frames of the clip.
    """
    env = MultirotorWaypointsEnvConfig(
        flight_mode=7, flight_dome_size=3.0
    ).instantiate()
    yield from gym_scene(
        env, to_waypoint, distance=1.5, pitch=-24.0, options={"frame_index": 2}
    )


def multirotor_rotor_fault() -> Iterator[Frame]:
    """``PyFlyt/Multirotor-Rotor-Fault-v0``: a rotor stops at 2 s; the stock controller fails.

    Yields:
        Frame: the frames of the clip.
    """
    env = MultirotorRotorFaultEnvConfig(
        flight_mode=7, faults=RotorFaultSampler(onset_range=(2.0, 2.0))
    ).instantiate()
    yield from gym_scene(env, hold((0.0, 0.0, 1.0)), distance=1.0, pitch=-20.0)


def fixedwing_thermal_soaring() -> Iterator[Frame]:
    """``PyFlyt/Fixedwing-Thermal-Soaring-v0``: the glider flies a constant-bank circle.

    Yields:
        Frame: the frames of the clip.
    """
    env = FixedwingThermalSoaringEnvConfig().instantiate()
    env.reset(seed=0)
    per_frame = steps_per_frame(env.config.agent_hz)
    camera = ChaseCamera(back=4.2, side=1.6, up=1.1)
    for _ in range(FRAMES):
        for _ in range(per_frame):
            ang_vel, ang_pos, _, _ = env.aviary.state(0)
            roll = np.clip(2.0 * (0.5 - ang_pos[0]) - 0.3 * ang_vel[0], -1.0, 1.0)
            env.step(np.array([roll, -0.45, 0.0]))
        state = env.aviary.state(0)
        yield camera.frame(env.aviary, state[3], state[1][2])
    env.close()


def rocket_landing_wind() -> Iterator[Frame]:
    """``PyFlyt/Rocket-Landing-Wind-v0``: the landing burn of the v5 clip, in wind.

    The scripted burn does not correct for the wind, so the rocket drifts off
    the pad. After the episode ends, the last frame stays until the clip ends.

    Yields:
        Frame: the frames of the clip.
    """
    probe = gymnasium.make("PyFlyt/Rocket-Landing-Wind-v0")
    registered = probe.unwrapped.config
    probe.close()
    assert isinstance(registered, RocketLandingEnvConfig)
    env = registered.replace({"start_pos": (0.0, 0.0, 30.0)}).instantiate()
    env.reset(seed=0, options={"randomize_drop": False, "accelerate_drop": False})
    per_frame = steps_per_frame(env.config.agent_hz)
    ended = False
    for index in range(FRAMES):
        for _ in range(per_frame):
            if ended:
                break
            ignition = landing_burn(env.aviary.state(0))
            action = np.array([0.0, 0.0, 0.0, ignition, 0.0, 0.0, 0.0])
            _, _, termination, truncation, _ = env.step(action)
            ended = termination or truncation
        target = env.aviary.state(0)[3]
        yield capture(env.aviary, target, 15.0, 35.0 + 0.5 * index, -26.0)
    env.close()


def wrap_angle(angle: float) -> float:
    """Wraps an angle to [-pi, pi).

    Args:
        angle (float): the angle, in rad.

    Returns:
        float: the wrapped angle, in rad.
    """
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class StationKeeper:
    """A scripted force-vectoring pilot for the airship in flight mode 0.

    A PD law on the position gives a desired force. The airship turns its nose
    along the horizontal force and tilts its thrusters to split the force
    between forward and up.
    """

    tilt_limit = math.pi / 3.0

    def __init__(self) -> None:
        """Starts with forward thrust and no heading target."""
        self.thrust_sign = 1.0
        self.heading: None | float = None

    def __call__(self, env: object, index: int) -> FloatArray:
        """The ``forward, yaw, climb`` action for the current state.

        Args:
            env (object): an ``AirshipStationKeepingEnv``.
            index (int): the index of the frame.

        Returns:
            FloatArray: the action.
        """
        aviary: Aviary = env.aviary  # pyright: ignore[reportAttributeAccessIssue]
        station = env.station  # pyright: ignore[reportAttributeAccessIssue]
        ang_vel, ang_pos, lin_vel_body, lin_pos = aviary.state(0)
        rotation = np.array(
            aviary.client.getMatrixFromQuaternion(
                aviary.client.getQuaternionFromEuler(ang_pos)
            )
        ).reshape(3, 3)
        lin_vel = rotation @ lin_vel_body
        error = station - lin_pos
        force_h = 0.6 * error[:2] - 2.0 * lin_vel[:2]
        force_z = 1.0 * error[2] - 2.0 * lin_vel[2]
        yaw = float(ang_pos[2])
        if self.heading is None:
            self.heading = yaw
        if np.linalg.norm(force_h) > 0.15:
            self.heading = math.atan2(force_h[1], force_h[0])
        force_x = float(force_h[0] * math.cos(yaw) + force_h[1] * math.sin(yaw))
        yaw_cmd = float(
            np.clip(0.8 * wrap_angle(self.heading - yaw) - 0.6 * ang_vel[2], -1.0, 1.0)
        )
        if abs(force_x) > 0.2:
            self.thrust_sign = 1.0 if force_x > 0.0 else -1.0
        sign = self.thrust_sign
        tilt = float(
            np.clip(
                math.atan2(sign * force_z, sign * force_x),
                -self.tilt_limit,
                self.tilt_limit,
            )
        )
        pwm = sign * math.sqrt(min(math.hypot(force_x, force_z), 10.0) / 10.0)
        return np.array([pwm, yaw_cmd, tilt / self.tilt_limit])


def airship_station_keeping() -> Iterator[Frame]:
    """``PyFlyt/Airship-Station-Keeping-v0``: the airship turns into the wind and holds.

    Yields:
        Frame: the frames of the clip.
    """
    env = AirshipStationKeepingEnvConfig().instantiate()
    yield from gym_scene(env, StationKeeper(), distance=9.0, pitch=-12.0)


def ma_quadx_formation() -> Iterator[Frame]:
    """``MAQuadXFormationEnv``: the square flies its centre to the waypoints.

    Yields:
        Frame: the frames of the clip.
    """
    config = MAQuadXFormationEnvConfig(flight_mode=7)
    env = config.instantiate()
    env.reset(seed=0)
    offsets = np.array(config.slot_offsets)
    command = env.centre.copy()
    per_frame = steps_per_frame(config.agent_hz)
    for index in range(FRAMES):
        for _ in range(per_frame):
            if not env.agents:
                break
            delta = env.waypoints.targets[0] - command
            step = (1.5 / config.agent_hz) / max(float(np.linalg.norm(delta)), 1e-9)
            command = command + delta * min(1.0, step)
            actions = {}
            for agent in env.agents:
                slot = command + offsets[env.agent_name_mapping[agent]]
                actions[agent] = np.array([slot[0], slot[1], 0.0, slot[2]])
            env.step(actions)
        yield capture(env.aviary, env.centre, 3.5, 30.0 + 0.5 * index, -24.0)
    env.close()


def ma_quadx_pursuit_evasion() -> Iterator[Frame]:
    """``MAQuadXPursuitEvasionEnv``: two pursuers fly to a hovering evader.

    Yields:
        Frame: the frames of the clip.
    """
    config = MAQuadXPursuitEvasionEnvConfig()
    env = config.instantiate()
    env.reset(seed=0)
    env.aviary.client.changeVisualShape(
        env.aviary.drones[0].Id, -1, rgbaColor=(1.0, 0.2, 0.2, 1.0)
    )
    per_frame = steps_per_frame(config.agent_hz)
    for index in range(FRAMES):
        for _ in range(per_frame):
            if not env.agents:
                break
            positions = [env.aviary.state(i)[3] for i in range(env.num_possible_agents)]
            actions = {}
            for agent in env.agents:
                i = env.agent_name_mapping[agent]
                if i == 0:
                    climb = np.clip(1.5 * (2.0 - positions[0][2]), -2.0, 2.0)
                    actions[agent] = np.array([0.0, 0.0, 0.0, climb])
                else:
                    offset = positions[0] - positions[i]
                    v = 1.2 * offset / max(np.linalg.norm(offset), 1e-6)
                    actions[agent] = np.array([v[0], v[1], 0.0, v[2]])
            env.step(actions)
        centroid = np.mean(
            [env.aviary.state(i)[3] for i in range(env.num_possible_agents)], axis=0
        )
        yield capture(env.aviary, centroid, 3.5, 30.0 + 0.5 * index, -24.0)
    env.close()


def ma_quadx_slung_load() -> Iterator[Frame]:
    """``MAQuadXSlungLoadEnv``: two quadrotors carry the payload to the goal.

    Each vehicle flies in flight mode 6 to its slot above the goal. After the
    episode ends, the last state stays until the clip ends.

    Yields:
        Frame: the frames of the clip.
    """
    config = MAQuadXSlungLoadEnvConfig(flight_mode=6)
    env = config.instantiate()
    env.reset(seed=0, options={"goal": (1.5, 0.5, 1.0)})
    starts = np.array(config.start_pos)
    centroid = starts.mean(axis=0)
    drop = centroid[2] - config.payload_start_pos[2]
    per_frame = steps_per_frame(config.agent_hz)
    for index in range(FRAMES):
        for _ in range(per_frame):
            if not env.agents:
                break
            actions = {}
            for agent in env.agents:
                i = env.agent_name_mapping[agent]
                target = (
                    env.goal
                    + (starts[i] - centroid) * np.array([1.0, 1.0, 0.0])
                    + np.array([0.0, 0.0, drop])
                )
                error = target - env.aviary.state(i)[3]
                vx, vy = np.clip(error[:2] - 0.3 * env.payload_vel[:2], -1.0, 1.0)
                # a bias for the sag of the vertical velocity under the load
                vz = np.clip(error[2] + 0.3, -1.0, 1.0)
                actions[agent] = np.array([vx, vy, 0.0, vz])
            env.step(actions)
        yield capture(
            env.aviary, np.array([0.75, 0.25, 1.2]), 3.2, 30.0 + 0.5 * index, -22.0
        )
    env.close()


def relay_scout(env: object) -> dict[str, FloatArray]:
    """The scripted team: the relay flies to the nearest open target.

    Scout ``uav_1`` flies to that target once the target is within
    ``link_range - 1`` m of the relay. Else both scouts hold 2 m beside the
    relay. The scouts use the default flight mode 4.

    Args:
        env (object): a ``MARelayScoutEnv``.

    Returns:
        dict[str, FloatArray]: the action of each agent that is alive.
    """
    cfg = env.config  # pyright: ignore[reportAttributeAccessIssue]
    aviary: Aviary = env.aviary  # pyright: ignore[reportAttributeAccessIssue]
    agents: list[str] = env.agents  # pyright: ignore[reportAttributeAccessIssue]
    mapping: dict[str, int] = env.agent_name_mapping  # pyright: ignore[reportAttributeAccessIssue]
    targets = env.targets  # pyright: ignore[reportAttributeAccessIssue]
    states = [aviary.state(i) for i in range(len(mapping))]
    relay_pos = states[RELAY_ID][3]
    relay_yaw = states[RELAY_ID][1][2]
    open_ids = np.flatnonzero(~env.visited)  # pyright: ignore[reportAttributeAccessIssue]
    if open_ids.size == 0:
        return {
            agent: np.zeros(3)
            if mapping[agent] == RELAY_ID
            else np.array([0.0, 0.0, 0.0, cfg.scout_spawn_height])
            for agent in agents
        }
    distances = np.linalg.norm(targets[open_ids, :2] - relay_pos[:2], axis=1)
    target = targets[open_ids[np.argmin(distances)]]

    delta = target[:2] - relay_pos[:2]
    distance = float(np.linalg.norm(delta))
    heading_error = wrap_angle(math.atan2(delta[1], delta[0]) - relay_yaw)
    forward = float(np.clip(0.08 * distance, 0, 0.3) * max(math.cos(heading_error), 0))
    yaw = float(np.clip(0.8 * heading_error - 0.5 * states[RELAY_ID][0][2], -0.5, 0.5))
    climb = float(
        np.clip(
            0.6 * (cfg.relay_spawn_height - relay_pos[2])
            - 1.0 * states[RELAY_ID][2][2],
            -1,
            1,
        )
    )
    if forward < 0.05:
        forward = max(forward, 0.1 * abs(climb))

    actions: dict[str, FloatArray] = {}
    for agent in agents:
        agent_id = mapping[agent]
        if agent_id == RELAY_ID:
            actions[agent] = np.array([forward, yaw, climb])
            continue
        scout_pos = states[agent_id][3]
        scout_yaw = states[agent_id][1][2]
        in_reach = np.linalg.norm(target - relay_pos) < cfg.link_range - 1.0
        if agent_id == 1 and in_reach:
            goal = target[:2]
        else:
            side = 2.0 if agent_id == 1 else -2.0
            goal = relay_pos[:2] + np.array([0.0, side])
        velocity = goal - scout_pos[:2]
        speed = float(np.linalg.norm(velocity))
        velocity = velocity * (min(1.0, 2.0 / speed) if speed > 0.3 else 1.5)
        c, s = math.cos(scout_yaw), math.sin(scout_yaw)
        bound = cfg.max_setpoint_velocity
        actions[agent] = np.array(
            [
                float(np.clip(c * velocity[0] + s * velocity[1], -bound, bound)),
                float(np.clip(-s * velocity[0] + c * velocity[1], -bound, bound)),
                float(np.clip(-0.5 * scout_yaw, -math.pi, math.pi)),
                cfg.target_height,
            ]
        )
    return actions


def ma_relay_scout() -> Iterator[Frame]:
    """``MARelayScoutEnv``: the airship relay and the scouts go to the targets.

    Yields:
        Frame: the frames of the clip.
    """
    config = MARelayScoutEnvConfig()
    env = config.instantiate()
    env.reset(seed=0)
    per_frame = steps_per_frame(config.agent_hz)
    for index in range(FRAMES):
        for _ in range(per_frame):
            if not env.agents:
                break
            env.step(relay_scout(env))
        centroid = np.mean(
            [env.aviary.state(i)[3] for i in range(env.num_possible_agents)], axis=0
        )
        yield capture(env.aviary, centroid, 9.0, 30.0 + 0.5 * index, -30.0)
    env.close()


SCENES: dict[str, Scene] = {
    "multirotor": multirotor,
    "fixedwing": fixedwing,
    "rocket": rocket,
    "quadplane": quadplane,
    "airship": airship,
    "quadx_hover": quadx_hover,
    "quadx_waypoints": quadx_waypoints,
    "quadx_gates": quadx_gates,
    "quadx_pole_balance": quadx_pole_balance,
    "quadx_pole_waypoints": quadx_pole_waypoints,
    "quadx_ball_in_cup": quadx_ball_in_cup,
    "fixedwing_waypoints": fixedwing_waypoints,
    "rocket_landing": rocket_landing,
    "ma_quadx_hover": ma_quadx_hover,
    "ma_fixedwing_dogfight": ma_fixedwing_dogfight,
    "quadx_obstacle_avoidance": quadx_obstacle_avoidance,
    "quadx_platform_landing": quadx_platform_landing,
    "multirotor_waypoints": multirotor_waypoints,
    "multirotor_rotor_fault": multirotor_rotor_fault,
    "fixedwing_thermal_soaring": fixedwing_thermal_soaring,
    "rocket_landing_wind": rocket_landing_wind,
    "airship_station_keeping": airship_station_keeping,
    "ma_quadx_formation": ma_quadx_formation,
    "ma_quadx_pursuit_evasion": ma_quadx_pursuit_evasion,
    "ma_quadx_slung_load": ma_quadx_slung_load,
    "ma_relay_scout": ma_relay_scout,
}
ENVIRONMENT_SCENES = [name for name in SCENES if name.startswith(("quadx_", "ma_"))] + [
    "fixedwing_waypoints",
    "rocket_landing",
    "multirotor_waypoints",
    "multirotor_rotor_fault",
    "fixedwing_thermal_soaring",
    "rocket_landing_wind",
    "airship_station_keeping",
]


# --------------------------------------------------------------------------- #
# encode
# --------------------------------------------------------------------------- #


def ffmpeg(arguments: list[str], frames: bytes) -> None:
    """Runs ffmpeg with raw RGB frames on its standard input.

    Args:
        arguments (list[str]): the output arguments.
        frames (bytes): the raw frames.
    """
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS), "-i", "-", *arguments,
    ]  # fmt: skip
    subprocess.run(command, input=frames, check=True)


def encode(
    name: str, frames: list[Frame], readme_posters: bool = True
) -> dict[str, int]:
    """Writes the video and the poster of a clip.

    Args:
        name (str): the name of the scene.
        frames (list[Frame]): the frames.
        readme_posters (bool): also copy an environment poster to ``readme_assets``.

    Returns:
        dict[str, int]: the size of each file that the function wrote, in bytes.
    """
    CLIPS.mkdir(parents=True, exist_ok=True)
    raw = b"".join(np.ascontiguousarray(frame).tobytes() for frame in frames)
    mp4, poster = (CLIPS / f"{name}.{ext}" for ext in ("mp4", "jpg"))
    ffmpeg(
        ["-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "-an", str(mp4)],
        raw,
    )  # fmt: skip
    middle = np.ascontiguousarray(frames[len(frames) // 2]).tobytes()
    ffmpeg(["-frames:v", "1", "-q:v", "4", "-update", "1", str(poster)], middle)
    if readme_posters and name in ENVIRONMENT_SCENES:
        POSTERS.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(poster, POSTERS / poster.name)
    return {path.name: path.stat().st_size for path in (mp4, poster)}


def main() -> int:
    """Renders the scenes that the command line selects.

    Returns:
        int: 0 if each scene rendered, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="scenes to render (default: all)")
    parser.add_argument("--list", action="store_true", help="list the scenes")
    parser.add_argument(
        "--no-readme-posters",
        action="store_true",
        help="do not copy the environment posters to readme_assets/posters",
    )
    args = parser.parse_args()
    if args.list:
        print("\n".join(SCENES))
        return 0
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not installed.", file=sys.stderr)
        return 1
    unknown = [name for name in args.names if name not in SCENES]
    if unknown:
        print(f"unknown scenes: {unknown}", file=sys.stderr)
        return 1
    for name in args.names or list(SCENES):
        frames = list(SCENES[name]())
        sizes = encode(name, frames, readme_posters=not args.no_readme_posters)
        report = ", ".join(
            f"{file} {size / 1024:.0f} KB" for file, size in sizes.items()
        )
        print(f"{name}: {len(frames)} frames, {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
