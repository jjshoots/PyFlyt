"""The 2.0 Aviary: a config-driven simulation owning (not being) its client.

``AviaryConfig`` is the top of the config tree — drones, wind, physics rates —
so one hashable object describes an entire simulation. ``Aviary`` *composes* a
``BulletClient`` (1.0 subclassed it, leaking the whole pybullet API into the
public surface). ``aviary.client`` is the explicit escape hatch for raw
pybullet; unknown attribute access transparently delegates there so component
physics code and 1.0-era snippets keep working during the migration.

The step/reset loop, collision tracking, and looprate handling are ported
verbatim from the 1.0 Aviary.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pybullet
import pybullet_data
from pybullet_utils import bullet_client
from pydantic import Field

from PyFlyt.base import (
    AnyVariant,
    ClassConfig,
    PositiveFloat,
    PositiveInt,
    StrictBool,
)
from PyFlyt.core.abstractions.base_wind_field import WindFieldClass
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance
from PyFlyt.core.wind.base import WindField, WindFieldConfig

if TYPE_CHECKING:
    AnyDroneConfig = DroneConfig
    AnyWindFieldConfig = WindFieldConfig
else:
    AnyDroneConfig = AnyVariant(DroneConfig)
    AnyWindFieldConfig = AnyVariant(WindFieldConfig)

DroneIndex = int


class AviaryConfig(ClassConfig):
    """The complete description of a simulation: the top of the config tree.

    Attributes:
        drones (list[AnyDroneConfig]): the vehicles to spawn, any mix of
            variants; spawn poses live on each drone config.
        physics_hz (PositiveInt): physics looprate; pybullet recommends 240.
        world_scale (PositiveFloat): scaling factor for the ground plane.
        render (StrictBool): whether to run the GUI client.
        wind (None | AnyWindFieldConfig): optional wind field.
    """

    drones: list[AnyDroneConfig] = Field(min_length=1)
    physics_hz: PositiveInt = 240
    world_scale: PositiveFloat = 1.0
    render: StrictBool = False
    wind: None | AnyWindFieldConfig = None

    def instantiate(self, np_random: None | np.random.Generator = None) -> Aviary:
        """Instantiates the live simulation.

        Args:
            np_random (None | np.random.Generator): the simulation's random
                generator; a fresh default generator if omitted.

        Returns:
            Aviary: the live simulation.
        """
        return Aviary(self, np_random=np_random)


class Aviary:
    """A live simulation of drones, physics, and wind.

    The physics client is owned, not inherited: use ``aviary.client`` for raw
    pybullet access. Unknown attributes delegate to the client so migrating
    code keeps working; new code should prefer the explicit handle.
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
        self.client = bullet_client.BulletClient(
            connection_mode=pybullet.GUI if config.render else pybullet.DIRECT
        )

        self.physics_hz: int = config.physics_hz
        self.physics_period: float = 1.0 / config.physics_hz
        self.world_scale: float = config.world_scale
        self.render: bool = config.render

        self.client.setAdditionalSearchPath(pybullet_data.getDataPath())

        if self.render:
            self.rtf_debug_line = self.client.addUserDebugText(
                text="RTF here", textPosition=[0, 0, 0], textColorRGB=[1, 0, 0]
            )

        self.reset()

    def __getattr__(self, name: str):
        """Delegates unknown attribute access to the owned physics client.

        Args:
            name (str): the attribute name.

        Returns:
            Any: the client's attribute.
        """
        try:
            client = object.__getattribute__(self, "client")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(client, name)

    def reset(self) -> None:
        """Resets the simulation: world, drones, wind, and bookkeeping."""
        self.client.resetSimulation()
        self.client.setGravity(0, 0, -9.81)
        self.physics_steps: int = 0
        self.aviary_steps: int = 0
        self.elapsed_time: float = 0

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
        self.wind_field: None | WindField | WindFieldClass | Callable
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
        [drone.reset() for drone in self.drones]
        [drone.update_state() for drone in self.drones]
        [drone.update_last(0) for drone in self.drones]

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
        self.contact_array = np.zeros((num_bodies, num_bodies), dtype=bool)

    def register_wind_field_function(self, wind_field: Callable) -> None:
        """Registers an ad-hoc callable as the wind field model.

        Args:
            wind_field (Callable): given a time float and an (n, 3) array of
                positions, must return an (n, 3) array of local wind
                velocities.
        """
        assert callable(wind_field), "`wind_field` function must be callable."
        WindFieldClass._check_wind_field_validity(wind_field)
        self.wind_field = wind_field

    def state(self, index: DroneIndex) -> np.ndarray:
        """Returns the (4, 3) state for the indexed drone.

        Args:
            index (DroneIndex): index.

        Returns:
            np.ndarray: [ang_vel, ang_pos, lin_vel, lin_pos] state.
        """
        return self.drones[index].state

    def aux_state(self, index: DroneIndex) -> np.ndarray:
        """Returns the auxiliary state for the indexed drone.

        Args:
            index (DroneIndex): index.

        Returns:
            np.ndarray: auxiliary state.
        """
        return self.drones[index].aux_state

    @property
    def all_states(self) -> list[np.ndarray]:
        """Returns the states of all drones.

        Returns:
            list[np.ndarray]: one (4, 3) state per drone.
        """
        return [drone.state for drone in self.drones]

    @property
    def all_aux_states(self) -> list[np.ndarray]:
        """Returns the auxiliary states of all drones.

        Returns:
            list[np.ndarray]: one auxiliary state per drone.
        """
        return [drone.aux_state for drone in self.drones]

    def print_all_bodies(self) -> None:
        """Debugging function printing all bodies and their IDs."""
        bodies = dict()
        for i in range(self.client.getNumBodies()):
            bodies[i] = self.client.getBodyInfo(i)[-1].decode("UTF-8")

        from pprint import pprint

        pprint(bodies)

    def set_armed(self, settings: int | bool | list[int] | list[bool]) -> None:
        """Sets the arming state of each drone; unarmed drones ragdoll.

        Args:
            settings (int | bool | list[int] | list[bool]): arm settings.
        """
        if isinstance(settings, list):
            if len(settings) != len(self.drones):
                raise ValueError(
                    f"Expected {len(self.drones)} settings, got {len(settings)}."
                )
            self.armed_drones = [
                drone for (drone, arm) in zip(self.drones, settings) if arm
            ]
        else:
            self.armed_drones = [drone for drone in self.drones] if settings else []

    def set_mode(self, flight_modes: int | list[int]) -> None:
        """Sets the flight mode of each drone.

        Args:
            flight_modes (int | list[int]): one mode for all drones, or one
                mode per drone.
        """
        if isinstance(flight_modes, list):
            if len(flight_modes) != len(self.drones):
                raise ValueError(
                    f"Expected {len(self.drones)} flight_modes, got "
                    f"{len(flight_modes)}."
                )
            for drone, mode in zip(self.drones, flight_modes):
                drone.set_mode(mode)
        else:
            for drone in self.drones:
                drone.set_mode(flight_modes)

    def set_setpoint(self, index: DroneIndex, setpoint: np.ndarray) -> None:
        """Sets the setpoint of one drone.

        Args:
            index (DroneIndex): index.
            setpoint (np.ndarray): the setpoint.
        """
        self.drones[index].setpoint = setpoint

    def set_all_setpoints(self, setpoints: np.ndarray) -> None:
        """Sets the setpoints of all drones.

        Args:
            setpoints (np.ndarray): (num_drones, setpoint_dim) setpoints.
        """
        for i, drone in enumerate(self.drones):
            drone.setpoint = setpoints[i]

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
            [drone.update_control(self.physics_steps) for drone in self.armed_drones]
            [drone.update_physics() for drone in self.armed_drones]

            # advance pybullet
            self.client.stepSimulation()

            # update states and camera
            [drone.update_state() for drone in self.armed_drones]
            [drone.update_last(self.physics_steps) for drone in self.armed_drones]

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
