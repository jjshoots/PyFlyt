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
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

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
    FixedwingWaypointsEnvConfig,
    QuadXBallInCupEnvConfig,
    QuadXGatesEnvConfig,
    QuadXHoverEnvConfig,
    QuadXPoleBalanceEnvConfig,
    QuadXPoleWaypointsEnvConfig,
    QuadXWaypointsEnvConfig,
    RocketLandingEnvConfig,
)
from PyFlyt.pz_envs import MAFixedwingDogfightEnvConfig, MAQuadXHoverEnvConfig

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
}
ENVIRONMENT_SCENES = [name for name in SCENES if name.startswith(("quadx_", "ma_"))] + [
    "fixedwing_waypoints",
    "rocket_landing",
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
