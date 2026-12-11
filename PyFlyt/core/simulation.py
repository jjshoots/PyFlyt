"""The 2.0 Aviary: a config-driven simulation owning (not being) its client.

``AviaryConfig`` is the top of the config tree — drones, wind, physics rates —
so one hashable object describes an entire simulation. ``Aviary`` *composes* a
``BulletClient`` (1.0 subclassed it, leaking the whole pybullet API into the
public surface). ``aviary.client`` is the explicit handle for raw pybullet.

The aviary itself exposes only the pybullet subset that components and the
onboard camera act through
(:class:`~PyFlyt.core.components.base.SimulationHandle`). Nothing else is
forwarded: every other pybullet call goes through ``aviary.client.<name>``.

The step/reset loop, collision tracking, and looprate handling are ported
verbatim from the 1.0 Aviary.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from pprint import pprint
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pybullet
import pybullet_data
from pybullet_utils import bullet_client
from pydantic import Field, model_validator

from PyFlyt.base import (
    AnyVariant,
    ClassConfig,
    ClassInstance,
    FrozenModel,
    PositiveFloat,
    PositiveInt,
    StrictBool,
)
from PyFlyt.base.types import (
    BoolArray,
    FloatArray,
    FrozenSequence,
    IntArray,
    Vec3,
    Vec4,
)
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance
from PyFlyt.core.wind.base import (
    WindFieldConfig,
    WindFunction,
    validate_wind_function,
)

if TYPE_CHECKING:
    AnyDroneConfig = DroneConfig
    AnyWindFieldConfig = WindFieldConfig
else:
    AnyDroneConfig = AnyVariant(DroneConfig)
    AnyWindFieldConfig = AnyVariant(WindFieldConfig)

DroneIndex = int

_ClientCall = Callable[..., Any]
"""A pybullet client function. Pybullet ships no types, so its arguments and
return are unchecked here; ``SimulationHandle`` types the subset components use.
"""


class _QuietBulletClient(bullet_client.BulletClient):
    """A ``BulletClient`` that connects without printing ``argv[0]=``.

    ``BulletClient.__init__`` always passes ``options=""`` to
    ``pybullet.connect``, and PyBullet's C code prints each parsed option
    (``argv[0]=``) to stdout on every connect. With no ``options`` argument
    PyBullet connects the same way and prints nothing. This sets the three
    attributes that ``BulletClient.__init__`` sets, and inherits the rest.
    """

    def __init__(self, connection_mode: int) -> None:
        """Connects a new physics client.

        Args:
            connection_mode (int): ``pybullet.DIRECT`` or ``pybullet.GUI``.
        """
        self._shapes: dict[object, object] = {}
        self._pid = os.getpid()
        self._client = pybullet.connect(connection_mode)


ObstacleShape = Literal["box", "cylinder", "sphere"]
"""The geometry of a static obstacle."""

# module-local alias for the one field that needs three positive sizes
_HalfExtents = tuple[PositiveFloat, PositiveFloat, PositiveFloat]


class ObstacleSpec(FrozenModel):
    """One static obstacle: a fixed body that vehicles collide with.

    Attributes:
        shape (ObstacleShape): the geometry.
        position (Vec3): the centre of the body in the ground frame, m.
        orientation (Vec3): Euler angles of the body, rad.
        half_extents (tuple[PositiveFloat, PositiveFloat, PositiveFloat]): half
            the size of the body along its own x, y and z axes, m. A box uses all three. A cylinder (axis along
            z) has radius ``half_extents[0]``, which must equal
            ``half_extents[1]``, and height ``2 * half_extents[2]``. A sphere
            has radius ``half_extents[0]``, and all three must be equal.
        rgba (Vec4): colour of the visual shape.
    """

    shape: ObstacleShape
    position: Vec3
    orientation: Vec3 = (0.0, 0.0, 0.0)
    half_extents: _HalfExtents = (0.5, 0.5, 0.5)
    rgba: Vec4 = (0.5, 0.5, 0.5, 1.0)

    @model_validator(mode="after")
    def _check_half_extents_fit_shape(self) -> ObstacleSpec:
        """Requires the half extents that the shape's geometry can express.

        Returns:
            ObstacleSpec: the validated spec.

        Raises:
            ValueError: if a cylinder has unequal x and y half extents, or a
                sphere has unequal half extents.
        """
        hx, hy, hz = self.half_extents
        if self.shape == "cylinder" and hx != hy:
            raise ValueError(
                "`half_extents` of a `shape='cylinder'` obstacle must have equal x "
                f"and y entries (the radius), got {self.half_extents}."
            )
        if self.shape == "sphere" and not hx == hy == hz:
            raise ValueError(
                "`half_extents` of a `shape='sphere'` obstacle must have three "
                f"equal entries (the radius), got {self.half_extents}."
            )
        return self


class AviaryConfig(ClassConfig):
    """The complete description of a simulation: the top of the config tree.

    Attributes:
        drones (FrozenSequence[AnyDroneConfig]): the vehicles to spawn, any mix of
            variants; spawn poses live on each vehicle config.
        physics_hz (PositiveInt): physics looprate; pybullet recommends 240.
        world_scale (PositiveFloat): size factor of the ground plane only:
            at 1.0 a flat floor 200 m x 200 m centred on the origin, top face
            at z = 0. It scales nothing else (vehicles, distances, gravity).
        render (StrictBool): whether to run the GUI client.
        wind (None | AnyWindFieldConfig): optional wind field; ``None`` is
            still air.
        obstacles (tuple[ObstacleSpec, ...]): static bodies that the
            vehicles collide with, spawned after the vehicles; empty by default.
    """

    drones: FrozenSequence[AnyDroneConfig] = Field(min_length=1)
    physics_hz: PositiveInt = 240
    world_scale: PositiveFloat = 1.0
    render: StrictBool = False
    wind: None | AnyWindFieldConfig = None
    # `tuple[T, ...]`, not `FrozenSequence[T]`: the field needs a `()` default
    obstacles: tuple[ObstacleSpec, ...] = ()

    def instantiate(self, np_random: None | np.random.Generator = None) -> Aviary:
        """Instantiates the live simulation.

        Args:
            np_random (None | np.random.Generator): the simulation's random
                generator; a fresh default generator if omitted.

        Returns:
            Aviary: the live simulation.
        """
        return Aviary(self, np_random=np_random)


class Aviary(ClassInstance):
    """A live simulation of drones, physics, and wind.

    The physics client is owned, not inherited: use ``aviary.client`` for raw
    pybullet access. The aviary satisfies
    :class:`~PyFlyt.core.components.base.SimulationHandle`, the handle that
    components and cameras act through, and forwards nothing else.
    """

    def __init__(
        self,
        config: AviaryConfig,
        np_random: None | np.random.Generator = None,
    ) -> None:
        """Builds the physics client and initializes the simulation.

        Args:
            config (AviaryConfig): the config describing this simulation.
            np_random (None | np.random.Generator): the simulation's random
                generator; a fresh default generator if omitted.
        """
        self.config = config
        self.np_random = np_random if np_random is not None else np.random.default_rng()

        # the owned physics client — 2.0 composes what 1.0 inherited
        self.client: bullet_client.BulletClient = _QuietBulletClient(
            pybullet.GUI if config.render else pybullet.DIRECT
        )

        self.physics_hz: int = config.physics_hz
        self.physics_period: float = 1.0 / config.physics_hz
        self.world_scale: float = config.world_scale
        self.render: bool = config.render

        self.client.setAdditionalSearchPath(pybullet_data.getDataPath())

        # the pybullet subset of `SimulationHandle`, bound to the owned client.
        # pybullet ships no types, so these are untyped here; the protocol holds
        # the signatures that components are checked against
        self.LINK_FRAME: int = pybullet.LINK_FRAME
        self.WORLD_FRAME: int = pybullet.WORLD_FRAME
        self.applyExternalForce: _ClientCall = self.client.applyExternalForce
        self.applyExternalTorque: _ClientCall = self.client.applyExternalTorque
        self.changeDynamics: _ClientCall = self.client.changeDynamics
        self.computeProjectionMatrixFOV: _ClientCall = (
            self.client.computeProjectionMatrixFOV
        )
        self.computeViewMatrix: _ClientCall = self.client.computeViewMatrix
        self.getBasePositionAndOrientation: _ClientCall = (
            self.client.getBasePositionAndOrientation
        )
        self.getCameraImage: _ClientCall = self.client.getCameraImage
        self.getDynamicsInfo: _ClientCall = self.client.getDynamicsInfo
        self.getEulerFromQuaternion: _ClientCall = self.client.getEulerFromQuaternion
        self.getLinkState: _ClientCall = self.client.getLinkState
        self.getLinkStates: _ClientCall = self.client.getLinkStates
        self.getMatrixFromQuaternion: _ClientCall = self.client.getMatrixFromQuaternion
        self.getNumJoints: _ClientCall = self.client.getNumJoints
        self.getQuaternionFromEuler: _ClientCall = self.client.getQuaternionFromEuler

        if self.render:
            self.rtf_debug_line = self.client.addUserDebugText(
                text="RTF here", textPosition=[0, 0, 0], textColorRGB=[1, 0, 0]
            )

        self.reset()

    def reset(self) -> None:
        """Resets the simulation: world, drones, wind, and bookkeeping."""
        self.client.resetSimulation()
        self.client.setGravity(0, 0, -9.81)
        self.physics_steps: int = 0
        self.aviary_steps: int = 0
        self.elapsed_time: float = 0.0

        # reset the camera position to a sane place
        self.client.resetDebugVisualizerCamera(
            cameraDistance=5,
            cameraYaw=30,
            cameraPitch=-30,
            cameraTargetPosition=[0, 0, 1],
        )

        # construct the world
        self.planeId = self.client.loadURDF(
            "plane.urdf", useFixedBase=True, globalScaling=self.world_scale
        )

        # initialize the wind field BEFORE drones: components read it via ctx
        self.wind_field: None | WindFunction
        if self.config.wind is None:
            self.wind_field = None
        else:
            self.wind_field = self.config.wind.instantiate(self.np_random)

        # spawn drones from their configs
        ctx = AviaryContext(
            p=self, physics_hz=self.physics_hz, np_random=self.np_random
        )
        self.drones: list[DroneInstance] = [
            drone_config.instantiate(ctx) for drone_config in self.config.drones
        ]

        # static obstacles AFTER the drones, so the drone body ids stay 1..n
        self.obstacle_ids: list[int] = [
            self._spawn_obstacle(spec) for spec in self.config.obstacles
        ]

        # constants for tracking how many times to step depending on control hz
        all_control_hz = [int(1.0 / drone.control_period) for drone in self.drones]
        self.updates_per_step = int(self.physics_hz / np.min(all_control_hz))
        self.step_period = 1.0 / np.min(all_control_hz)

        # sanity check the control looprates
        if len(all_control_hz) > 0:
            all_control_hz.sort()
            all_ratios = np.array(all_control_hz)[1:] / np.array(all_control_hz)[:-1]
            if not all(r % 1.0 == 0.0 for r in all_ratios):
                raise ValueError("Looprates must form common multiples of each other.")

        # rtf tracking parameters
        self.now = time.time()
        self._frame_elapsed = 0.0
        self._sim_elapsed = 0.0

        # arm everything
        self.register_all_new_bodies()
        self.set_armed(True)

        # reset all drones and initialize required states
        for drone in self.drones:
            drone.reset()
        for drone in self.drones:
            drone.update_state()
        for drone in self.drones:
            drone.update_last(0)

    def _spawn_obstacle(self, spec: ObstacleSpec) -> int:
        """Spawns one static obstacle as a massless (fixed) multibody.

        Args:
            spec (ObstacleSpec): the obstacle to spawn.

        Returns:
            int: the PyBullet body id of the obstacle.
        """
        hx, _, hz = spec.half_extents
        if spec.shape == "box":
            collision = self.client.createCollisionShape(
                pybullet.GEOM_BOX, halfExtents=spec.half_extents
            )
            visual = self.client.createVisualShape(
                pybullet.GEOM_BOX, halfExtents=spec.half_extents, rgbaColor=spec.rgba
            )
        elif spec.shape == "cylinder":
            # pybullet names the cylinder height `height` for collision shapes
            # and `length` for visual shapes
            collision = self.client.createCollisionShape(
                pybullet.GEOM_CYLINDER, radius=hx, height=2.0 * hz
            )
            visual = self.client.createVisualShape(
                pybullet.GEOM_CYLINDER, radius=hx, length=2.0 * hz, rgbaColor=spec.rgba
            )
        else:
            collision = self.client.createCollisionShape(
                pybullet.GEOM_SPHERE, radius=hx
            )
            visual = self.client.createVisualShape(
                pybullet.GEOM_SPHERE, radius=hx, rgbaColor=spec.rgba
            )
        return self.client.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=spec.position,
            baseOrientation=self.client.getQuaternionFromEuler(spec.orientation),
        )

    def register_all_new_bodies(self) -> None:
        """Registers all bodies in the environment for collision tracking.

        Call this when there is an update in the number of bodies.
        """
        num_bodies = (
            np.max(
                [
                    self.client.getBodyUniqueId(i)
                    for i in range(self.client.getNumBodies())
                ]
            )
            + 1
        )
        self.contact_array: BoolArray = np.zeros((num_bodies, num_bodies), dtype=bool)

    def register_wind_field_function(self, wind_field: WindFunction) -> None:
        """Registers an ad-hoc callable as the wind field model.

        This is an escape hatch outside the config tree: the callable is not
        serialized and is not part of ``AviaryConfig.hash``, and ``reset()``
        replaces it with the configured wind (none by default). For a
        reproducible, hashable wind, set ``AviaryConfig.wind`` instead.

        Args:
            wind_field (WindFunction): given a time float and an (n, 3) array
                of positions, must return an (n, 3) array of local wind
                velocities.

        Raises:
            TypeError: if ``wind_field`` is not callable, or does not return a
                floating point array.
            ValueError: if ``wind_field`` returns an array that is not (n, 3).
        """
        if not callable(wind_field):
            raise TypeError("`wind_field` function must be callable.")
        validate_wind_function(wind_field)
        self.wind_field = wind_field

    def state(self, index: DroneIndex) -> FloatArray:
        """Returns the (4, 3) state for the indexed drone.

        Args:
            index (DroneIndex): index.

        Returns:
            FloatArray: [ang_vel, ang_pos, lin_vel, lin_pos] state.
        """
        return self.drones[index].state

    def aux_state(self, index: DroneIndex) -> FloatArray:
        """Returns the auxiliary state for the indexed drone.

        Args:
            index (DroneIndex): index.

        Returns:
            FloatArray: auxiliary state.
        """
        return self.drones[index].aux_state

    @property
    def all_states(self) -> list[FloatArray]:
        """Returns the states of all drones.

        Returns:
            list[FloatArray]: one (4, 3) state per drone.
        """
        return [drone.state for drone in self.drones]

    @property
    def all_aux_states(self) -> list[FloatArray]:
        """Returns the auxiliary states of all drones.

        Returns:
            list[FloatArray]: one auxiliary state per drone.
        """
        return [drone.aux_state for drone in self.drones]

    def print_all_bodies(self) -> None:
        """Debugging function printing all bodies and their IDs."""
        bodies: dict[int, str] = {}
        for i in range(self.client.getNumBodies()):
            bodies[i] = self.client.getBodyInfo(i)[-1].decode("UTF-8")

        pprint(bodies)

    def _per_drone(self, name: str, values: object) -> list[object]:
        """Splits a per-drone argument into one value per drone.

        Args:
            name (str): the argument's name, for the error message.
            values (object): a scalar applied to every drone, or a sequence
                (list, tuple or 1-D array) with one value per drone.

        Returns:
            list[object]: one value per drone.

        Raises:
            TypeError: if ``values`` is a string or a multi-dimensional array.
            ValueError: if the sequence does not hold one value per drone.
        """
        if isinstance(values, (str, bytes)):
            raise TypeError(
                f"`{name}` must be a scalar or a sequence with one value per "
                f"drone, got {values!r}."
            )
        if isinstance(values, np.ndarray):
            if values.ndim == 0:
                return [values.item()] * len(self.drones)
            if values.ndim != 1:
                raise TypeError(
                    f"`{name}` must be a scalar or a 1-D sequence with one value "
                    f"per drone, got an array of shape {values.shape}."
                )
            per_drone: list[object] = list(values.tolist())
        elif isinstance(values, Sequence):
            per_drone = list(values)
        else:
            return [values] * len(self.drones)
        if len(per_drone) != len(self.drones):
            raise ValueError(
                f"`{name}` must hold one value per drone ({len(self.drones)}), "
                f"got {len(per_drone)}."
            )
        return per_drone

    def set_armed(
        self, settings: bool | int | Sequence[bool] | Sequence[int] | BoolArray
    ) -> None:
        """Sets the arming state of each drone; unarmed drones ragdoll.

        The whole call is checked before any drone changes.

        Args:
            settings (bool | int | Sequence[bool] | Sequence[int] | BoolArray): one arm
                setting for all drones, or one per drone (list, tuple or 1-D
                array).

        Raises:
            TypeError: if a setting is not a bool or an int.
            ValueError: if a sequence does not hold one setting per drone.
        """
        arms = self._per_drone("settings", settings)
        for i, arm in enumerate(arms):
            if not isinstance(arm, (bool, int, np.bool_, np.integer)):
                raise TypeError(
                    f"`settings` for drone {i} must be a bool or an int, got {arm!r}."
                )
        self.armed_drones = [drone for drone, arm in zip(self.drones, arms) if arm]

    def set_mode(self, flight_modes: int | Sequence[int] | IntArray) -> None:
        """Sets the flight mode of each drone.

        The whole call is checked before any drone changes, so a bad mode
        leaves every drone in its current mode.

        Args:
            flight_modes (int | Sequence[int] | IntArray): one mode for all drones, or
                one mode per drone (list, tuple or 1-D array).

        Raises:
            TypeError: if a mode is not an int.
            ValueError: if a sequence does not hold one mode per drone, or a
                mode is not valid for its drone.
        """
        modes: list[int] = []
        for i, (drone, mode) in enumerate(
            zip(self.drones, self._per_drone("flight_modes", flight_modes))
        ):
            if isinstance(mode, bool) or not isinstance(mode, (int, np.integer)):
                raise TypeError(
                    f"`flight_modes` for drone {i} must be an int, got {mode!r}."
                )
            valid = set(drone.config.builtin_modes()) | set(drone.mode_controllers)
            if mode not in valid:
                raise ValueError(
                    f"`flight_modes` for drone {i} must be one of {sorted(valid)} "
                    f"(built-in modes and configured `mode_controllers`), got "
                    f"{mode}."
                )
            modes.append(int(mode))
        for drone, mode in zip(self.drones, modes):
            drone.set_mode(mode)

    def _checked_setpoint(self, index: int, setpoint: object) -> FloatArray:
        """Checks one drone's setpoint against the shape its current mode takes.

        A float array of the right shape is returned as is; any other numeric
        sequence is converted to a float64 array. In a built-in mode the
        setpoint must have the shape of the one the mode presets; in a mode
        added by a mode controller, which defines its own setpoint, it must be
        1-D.

        Args:
            index (int): the drone's index.
            setpoint (object): the setpoint given for it.

        Returns:
            FloatArray: the setpoint to store.

        Raises:
            TypeError: if ``setpoint`` is not a numeric sequence.
            ValueError: if ``setpoint`` has the wrong shape for the mode.
        """
        drone = self.drones[index]
        if isinstance(setpoint, np.ndarray) and setpoint.dtype.kind == "f":
            array: FloatArray = setpoint
        elif isinstance(setpoint, (np.ndarray, Sequence)) and not isinstance(
            setpoint, (str, bytes)
        ):
            try:
                array = np.asarray(setpoint, dtype=np.float64)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"The setpoint for drone {index} must be a numeric sequence, "
                    f"got {setpoint!r}."
                ) from error
        else:
            raise TypeError(
                f"The setpoint for drone {index} must be a numeric sequence "
                f"(array, list or tuple), got {setpoint!r}."
            )
        if drone.mode in drone.mode_controllers:
            if array.ndim != 1:
                raise ValueError(
                    f"The setpoint for drone {index} (mode {drone.mode}, a mode "
                    f"controller) must be 1-D, got shape {array.shape}."
                )
        elif array.shape != drone.setpoint.shape:
            raise ValueError(
                f"The setpoint for drone {index} in mode {drone.mode} must have "
                f"shape {drone.setpoint.shape}, got shape {array.shape}."
            )
        return array

    def set_setpoint(
        self, index: DroneIndex, setpoint: FloatArray | Sequence[float]
    ) -> None:
        """Sets the setpoint of one drone.

        Args:
            index (DroneIndex): index.
            setpoint (FloatArray | Sequence[float]): the setpoint, shaped as
                the drone's current mode takes it.

        Raises:
            IndexError: if there is no drone ``index``.
            TypeError: if ``setpoint`` is not a numeric sequence.
            ValueError: if ``setpoint`` has the wrong shape for the mode.
        """
        if not -len(self.drones) <= index < len(self.drones):
            raise IndexError(
                f"Drone index {index} is out of range for {len(self.drones)} drones."
            )
        self.drones[index].setpoint = self._checked_setpoint(index, setpoint)

    def set_all_setpoints(
        self, setpoints: FloatArray | Sequence[FloatArray | Sequence[float]]
    ) -> None:
        """Sets the setpoints of all drones.

        Every setpoint is checked before any drone changes.

        Args:
            setpoints (FloatArray | Sequence[FloatArray | Sequence[float]]): a
                (num_drones, setpoint_dim) array, or one setpoint per drone.

        Raises:
            TypeError: if a setpoint is not a numeric sequence.
            ValueError: if ``setpoints`` does not hold one setpoint per drone,
                or a setpoint has the wrong shape for its drone's mode.
        """
        if isinstance(setpoints, (str, bytes)) or not isinstance(
            setpoints, (np.ndarray, Sequence)
        ):
            raise TypeError(
                "`setpoints` must be an array or a sequence with one setpoint per "
                f"drone, got {setpoints!r}."
            )
        if len(setpoints) != len(self.drones):
            raise ValueError(
                f"`setpoints` must hold one setpoint per drone ({len(self.drones)}), "
                f"got {len(setpoints)}."
            )
        checked = [self._checked_setpoint(i, sp) for i, sp in enumerate(setpoints)]
        for drone, setpoint in zip(self.drones, checked):
            drone.setpoint = setpoint

    def step(self) -> None:
        """Steps the environment one control loop of the slowest controller."""
        # compute rtf if we're rendering
        if self.render:
            elapsed = time.time() - self.now
            self.now = time.time()

            self._sim_elapsed += self.step_period
            self._frame_elapsed += elapsed

            time.sleep(max(self._sim_elapsed - self._frame_elapsed, 0.0))

            # print RTF every 0.5 seconds, this actually adds considerable overhead
            if self._frame_elapsed >= 0.5:
                # calculate real time factor based on realtime/simtime
                RTF = self._sim_elapsed / (self._frame_elapsed + 1e-6)
                self._sim_elapsed = 0.0
                self._frame_elapsed = 0.0

                self.rtf_debug_line = self.client.addUserDebugText(
                    text=f"RTF: {RTF:.3f}",
                    textPosition=[0, 0, 0],
                    textColorRGB=[1, 0, 0],
                    replaceItemUniqueId=self.rtf_debug_line,
                )

        # reset collisions
        self.contact_array &= False

        # step the environment enough times for one control loop of the slowest controller
        for _ in range(self.updates_per_step):
            # update control and physics
            for drone in self.armed_drones:
                drone.update_control(self.physics_steps)
            for drone in self.armed_drones:
                drone.update_physics()

            # advance pybullet
            self.client.stepSimulation()

            # update states and camera
            for drone in self.armed_drones:
                drone.update_state()
            for drone in self.armed_drones:
                drone.update_last(self.physics_steps)

            # splice out collisions
            for collision in self.client.getContactPoints():
                self.contact_array[collision[1], collision[2]] = True
                self.contact_array[collision[2], collision[1]] = True

            # increment the number of physics steps
            self.physics_steps += 1
            self.elapsed_time = self.physics_steps / self.physics_hz

        self.aviary_steps += 1

    def disconnect(self) -> None:
        """Disconnects the physics client."""
        self.client.disconnect()
