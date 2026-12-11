"""Handler for a scripted, moving platform in the environments.

The platform is a box whose pose is a sum of sinusoids about a rest pose. It
is a kinematic body: it has a mass of 0, so no force moves it, and the handler
re-poses it and gives it its analytic velocity once per control step
(:meth:`MovingPlatformHandler.track`). PyBullet integrates that velocity over
the physics steps between two calls, so a body that rests on the platform is
carried with it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

import numpy as np
import pybullet
from pydantic import Field, model_validator
from typing_extensions import Self

from PyFlyt.base import ClassConfig, ClassInstance, FrozenModel
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    IntArray,
    NonNegativeFloat,
    PositiveFloat,
    StrictBool,
    Vec3,
    Vec4,
)
from PyFlyt.core.simulation import Aviary

PlatformAxis = Literal["x", "y", "z", "roll", "pitch", "yaw"]
"""One degree of freedom of the platform: a translation along a ground-frame
axis (m) or a rotation about the platform's roll / pitch / yaw axis (rad)."""

_AXIS_INDEX: Mapping[PlatformAxis, int] = MappingProxyType(
    {"x": 0, "y": 1, "z": 2, "roll": 3, "pitch": 4, "yaw": 5}
)

_PLATFORM_COLOR: Vec4 = (0.55, 0.55, 0.6, 1.0)
"""The RGBA colour of the platform."""


class PlatformOscillationSpec(FrozenModel):
    """One sinusoidal motion of the platform about its rest pose.

    The offset along `axis` at time t is `amplitude * sin(2 pi t / period + phase)`.

    Attributes:
        axis (PlatformAxis): the degree of freedom that oscillates.
        amplitude (NonNegativeFloat): peak offset, m or rad.
        period (PositiveFloat): period of one cycle, s.
        phase (float): phase at t = 0, rad; replaced by a uniform draw in
            [0, 2 pi) when the handler's `randomize_phase` is set.
    """

    axis: PlatformAxis
    amplitude: NonNegativeFloat
    period: PositiveFloat
    phase: float = 0.0


def _default_oscillations() -> tuple[PlatformOscillationSpec, ...]:
    """Builds the default motion: surge, sway, heave, roll and pitch.

    Returns:
        tuple[PlatformOscillationSpec, ...]: five sinusoids, one per axis.
    """
    return (
        PlatformOscillationSpec(axis="x", amplitude=0.4, period=8.0),  # surge
        PlatformOscillationSpec(axis="y", amplitude=0.2, period=10.0),  # sway
        PlatformOscillationSpec(axis="z", amplitude=0.1, period=4.0),  # heave
        PlatformOscillationSpec(axis="roll", amplitude=0.05, period=6.0),
        PlatformOscillationSpec(axis="pitch", amplitude=0.1, period=5.0),
    )


class MovingPlatformHandlerConfig(ClassConfig):
    """Config of a scripted, kinematic platform: a box that moves along a sum of sinusoids.

    Attributes:
        length (PositiveFloat): size along the platform's x axis, m.
        width (PositiveFloat): size along the platform's y axis, m.
        thickness (PositiveFloat): size along the platform's z axis, m.
        rest_position (Vec3): centre of the box at zero offset, ground frame, m.
        oscillations (FrozenSequence[PlatformOscillationSpec]): the motions
            summed on the rest pose; empty for a still platform.
        randomize_phase (StrictBool): draw each phase uniformly in [0, 2 pi)
            every episode instead of using the spec's `phase`.
        lateral_friction (PositiveFloat): PyBullet lateral friction of the top.
    """

    length: PositiveFloat = 0.6
    width: PositiveFloat = 0.6
    thickness: PositiveFloat = 0.05
    rest_position: Vec3 = (0.0, 0.0, 0.5)
    oscillations: FrozenSequence[PlatformOscillationSpec] = Field(
        default=_default_oscillations(), validate_default=True
    )
    randomize_phase: StrictBool = True
    lateral_friction: PositiveFloat = 1.0

    @model_validator(mode="after")
    def _check_platform_clear_of_floor(self) -> Self:
        """Rejects a platform whose lowest point can reach the floor.

        Returns:
            Self: the validated config.
        """
        if self.lowest_point <= 0.0:
            raise ValueError(
                f"The platform can reach the floor: its lowest point is "
                f"{self.lowest_point:.3f} m. Raise the z of `rest_position` "
                f"({self.rest_position[2]}) or lower the z, roll and pitch "
                f"amplitudes of `oscillations`."
            )
        return self

    def _amplitude_sum(self, axes: frozenset[PlatformAxis]) -> float:
        """The sum of the amplitudes of the oscillations along some axes.

        Args:
            axes (frozenset[PlatformAxis]): the axes to sum over.

        Returns:
            float: the sum, m or rad.
        """
        return sum(s.amplitude for s in self.oscillations if s.axis in axes)

    @property
    def half_diagonal(self) -> float:
        """Half the diagonal of the top face.

        Returns:
            float: `hypot(length, width) / 2`, m.
        """
        return math.hypot(self.length, self.width) / 2.0

    @property
    def max_drop(self) -> float:
        """The largest height change of a corner because of roll and pitch.

        Returns:
            float: `half_diagonal * sin(min(pi / 2, roll + pitch amplitudes))`, m.
        """
        tilt = min(math.pi / 2.0, self._amplitude_sum(frozenset({"roll", "pitch"})))
        return self.half_diagonal * math.sin(tilt)

    @property
    def highest_point(self) -> float:
        """An upper bound on the height of any point of the platform.

        Returns:
            float: the bound, m.
        """
        return (
            self.rest_position[2]
            + self.thickness / 2.0
            + self._amplitude_sum(frozenset({"z"}))
            + self.max_drop
        )

    @property
    def lowest_point(self) -> float:
        """A lower bound on the height of any point of the platform.

        Returns:
            float: the bound, m.
        """
        return (
            self.rest_position[2]
            - self.thickness / 2.0
            - self._amplitude_sum(frozenset({"z"}))
            - self.max_drop
        )

    @property
    def max_horizontal_reach(self) -> float:
        """An upper bound on the horizontal distance of the platform from the origin.

        Returns:
            float: the bound, m.
        """
        return (
            math.hypot(self.rest_position[0], self.rest_position[1])
            + self._amplitude_sum(frozenset({"x"}))
            + self._amplitude_sum(frozenset({"y"}))
            + self.half_diagonal
        )

    def instantiate(self) -> MovingPlatformHandler:
        """Instantiates the handler.

        The handler needs no runtime handle at construction: the simulation
        and the generator of each episode are given to
        :meth:`MovingPlatformHandler.reset`, which spawns the body.

        Returns:
            MovingPlatformHandler: the handler.
        """
        return MovingPlatformHandler(self)


class MovingPlatformHandler(ClassInstance):
    """A live platform: spawns the body and keeps it on its scripted trajectory."""

    def __init__(self, config: MovingPlatformHandlerConfig) -> None:
        """Stacks the motions; the per-episode state is created in ``reset``.

        Args:
            config (MovingPlatformHandlerConfig): the platform and its motion.
        """
        super().__init__(config)
        self.config: MovingPlatformHandlerConfig = config
        self.live_aviary: None | Aviary = None

        # the motions, stacked once
        specs = config.oscillations
        self.axes: IntArray = np.array(
            [_AXIS_INDEX[s.axis] for s in specs], dtype=np.int64
        )
        self.amplitudes: FloatArray = np.array(
            [s.amplitude for s in specs], dtype=np.float64
        )
        self.omegas: FloatArray = (
            2.0 * np.pi / np.array([s.period for s in specs], dtype=np.float64)
        )
        self.phases: FloatArray = np.array([s.phase for s in specs], dtype=np.float64)
        self.rest_pose: FloatArray = np.array(
            [*config.rest_position, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self.half_thickness: float = config.thickness / 2.0

        # per-episode state, created in `reset`
        self.body_id: int = -1
        self.position: FloatArray = np.zeros(3)
        self.quaternion: Vec4 = (0.0, 0.0, 0.0, 1.0)
        self.rotation: FloatArray = np.eye(3)
        self.lin_vel: FloatArray = np.zeros(3)
        self.ang_vel: FloatArray = np.zeros(3)

    def reset(self, aviary: Aviary, np_random: np.random.Generator) -> None:
        """Draws the phases, spawns the body and puts it at its pose for now.

        The caller registers the new body with the simulation
        (`Aviary.register_all_new_bodies`).

        Args:
            aviary (Aviary): the simulation of the new episode; the platform
                spawns in it.
            np_random (np.random.Generator): the env's generator; draws the
                phases.
        """
        config = self.config
        self.live_aviary = aviary
        specs = config.oscillations
        self.phases = (
            np_random.uniform(0.0, 2.0 * np.pi, size=len(specs))
            if config.randomize_phase
            else np.array([s.phase for s in specs], dtype=np.float64)
        )

        # the body: a box with no mass, so only `track` moves it
        client = aviary.client
        half_extents = (config.length / 2.0, config.width / 2.0, self.half_thickness)
        collision = client.createCollisionShape(
            pybullet.GEOM_BOX, halfExtents=half_extents
        )
        visual = client.createVisualShape(
            pybullet.GEOM_BOX, halfExtents=half_extents, rgbaColor=_PLATFORM_COLOR
        )
        self.body_id = client.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=config.rest_position,
        )
        client.changeDynamics(self.body_id, -1, lateralFriction=config.lateral_friction)

        # live kinematic state, set by `track`
        self.position = np.zeros(3)
        self.quaternion = (0.0, 0.0, 0.0, 1.0)
        self.rotation = np.eye(3)
        self.lin_vel = np.zeros(3)
        self.ang_vel = np.zeros(3)
        self.track()

    @property
    def aviary(self) -> Aviary:
        """The simulation of the current episode.

        Returns:
            Aviary: the simulation given to the last ``reset``.

        Raises:
            RuntimeError: if the handler has not been reset yet.
        """
        if self.live_aviary is None:
            raise RuntimeError("The platform has no simulation, call `reset()` first.")
        return self.live_aviary

    def _offsets(self, time: float) -> tuple[FloatArray, FloatArray]:
        """The offsets from the rest pose and their rates at a time.

        Args:
            time (float): the simulation time, s.

        Returns:
            tuple[FloatArray, FloatArray]: (6,) offsets (x, y, z, roll, pitch,
                yaw) and their (6,) time derivatives.
        """
        angles = self.omegas * time + self.phases
        offsets = np.zeros(6)
        rates = np.zeros(6)
        np.add.at(offsets, self.axes, self.amplitudes * np.sin(angles))
        np.add.at(rates, self.axes, self.amplitudes * self.omegas * np.cos(angles))
        return offsets, rates

    def pose(self, time: float) -> tuple[FloatArray, FloatArray]:
        """The pose of the platform at a time, with no effect on the simulation.

        Args:
            time (float): the simulation time, s.

        Returns:
            tuple[FloatArray, FloatArray]: the (3,) position of the box centre
                and the (3,) Euler angles (roll, pitch, yaw), ground frame.
        """
        offsets, _ = self._offsets(time)
        pose = self.rest_pose + offsets
        return pose[:3], pose[3:]

    def track(self) -> None:
        """Moves the body to its pose at the simulation time and sets its velocity."""
        aviary = self.aviary
        client = aviary.client
        offsets, rates = self._offsets(aviary.elapsed_time)
        pose = self.rest_pose + offsets
        roll, pitch, yaw = pose[3:]
        droll, dpitch, dyaw = rates[3:]

        self.position = pose[:3]
        self.quaternion = client.getQuaternionFromEuler(pose[3:])
        self.rotation = np.array(
            client.getMatrixFromQuaternion(self.quaternion)
        ).reshape(3, 3)
        self.lin_vel = rates[:3]

        # Euler rates to a ground-frame angular velocity, for R = Rz(yaw) Ry(pitch) Rx(roll)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        self.ang_vel = np.array(
            [
                cy * cp * droll - sy * dpitch,
                sy * cp * droll + cy * dpitch,
                -sp * droll + dyaw,
            ]
        )

        client.resetBasePositionAndOrientation(
            self.body_id, self.position, self.quaternion
        )
        client.resetBaseVelocity(self.body_id, self.lin_vel, self.ang_vel)

    @property
    def landing_point(self) -> FloatArray:
        """The centre of the top face, as of the last `track`.

        Returns:
            FloatArray: (3,) position, ground frame, m.
        """
        return self.position + self.rotation[:, 2] * self.half_thickness

    @property
    def normal(self) -> FloatArray:
        """The unit normal of the top face, as of the last `track`.

        Returns:
            FloatArray: (3,) direction, ground frame.
        """
        return self.rotation[:, 2]

    def point_velocity(self, point: FloatArray) -> FloatArray:
        """The velocity of a point fixed to the platform.

        Args:
            point (FloatArray): (3,) position of the point, ground frame, m.

        Returns:
            FloatArray: (3,) velocity of the point, ground frame, m/s.
        """
        return self.lin_vel + np.cross(self.ang_vel, point - self.position)

    def to_platform_frame(self, point: FloatArray) -> FloatArray:
        """Expresses a point in the platform frame, origin at the top-face centre.

        Args:
            point (FloatArray): (3,) position, ground frame, m.

        Returns:
            FloatArray: (3,) position along the platform's x, y and z axes, m.
        """
        return self.rotation.T @ (point - self.landing_point)
