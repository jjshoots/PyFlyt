"""The generic multirotor: any number of rotors, config-defined, one vehicle class.

This replaces 1.0's ``QuadX``. A quadrotor-X is just one configuration
(``PyFlyt.core.vehicles.presets.QUADX_CF2X``); hexas, octos, tris, and coaxes
are the same class with different ``RotorSpec`` lists and mixers.

Mixers form their own small variant family:

- :class:`SignMixerConfig` — an explicit command-to-pwm matrix, exactly 1.0's
  hand-written ``motor_map`` (used for legacy equivalence).
- :class:`GeometryMixerConfig` — the allocation matrix is *derived* from rotor
  link positions (read from the URDF at instantiation) and rotor coefficients,
  pseudo-inverted and normalized. Controllability is a rank check.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from PyFlyt.base import (
    AnyVariant,
    ClassConfig,
    ClassInstance,
    NonNegativeFloat,
    PositiveFloat,
)
from PyFlyt.core.components.base import DroneContext
from PyFlyt.core.components.boring_bodies import BoringBodiesConfig
from PyFlyt.core.components.motors import BatterySpec, Motors, RotorsConfig, RotorSpec
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance
from PyFlyt.core.vehicles.controllers.base import FlightControllerConfig

if TYPE_CHECKING:
    AnyFlightControllerConfig = FlightControllerConfig
else:
    AnyFlightControllerConfig = AnyVariant(FlightControllerConfig)


class MixerConfig(ClassConfig):
    """Family root for multirotor mixer configs."""

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.vehicles._registry"

    @abstractmethod
    def instantiate(self, ctx: DroneContext, rotors: list[RotorSpec]) -> Mixer:
        """Instantiates the live mixer.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.
            rotors (list[RotorSpec]): the rotors being mixed over.

        Returns:
            Mixer: the live mixer.
        """
        raise NotImplementedError


class Mixer(ClassInstance):
    """A live mixer mapping a normalized command vector to per-rotor pwm."""

    def __init__(self, config: MixerConfig, matrix: np.ndarray) -> None:
        """Stores the mixing matrix.

        Args:
            config (MixerConfig): the config describing this mixer.
            matrix (np.ndarray): (num_rotors, 4) command-to-pwm matrix.
        """
        self.config = config
        self.matrix = matrix

    def mix(self, cmd: np.ndarray) -> np.ndarray:
        """Mixes a normalized [roll, pitch, yaw, thrust] command into pwm.

        Args:
            cmd (np.ndarray): (4,) normalized command vector.

        Returns:
            np.ndarray: (num_rotors,) pwm values (pre-saturation).
        """
        return np.matmul(self.matrix, cmd)


class SignMixerConfig(MixerConfig):
    """An explicit, hand-written command-to-pwm matrix (1.0's ``motor_map``).

    Attributes:
        matrix (tuple[tuple[float, float, float, float], ...]): one
            (roll, pitch, yaw, thrust) row per rotor.
    """

    matrix: tuple[tuple[float, float, float, float], ...]

    def instantiate(self, ctx: DroneContext, rotors: list[RotorSpec]) -> Mixer:
        """Instantiates the mixer, checking row count against the rotor count.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.
            rotors (list[RotorSpec]): the rotors being mixed over.

        Returns:
            Mixer: the live mixer.
        """
        if len(self.matrix) != len(rotors):
            raise ValueError(
                f"Mixer matrix has {len(self.matrix)} rows but the vehicle "
                f"has {len(rotors)} rotors."
            )
        return Mixer(self, np.array(self.matrix))


class GeometryMixerConfig(MixerConfig):
    """A mixer derived from rotor geometry — the config *is* the vehicle.

    At instantiation, each rotor's position (relative to the base, in the base
    frame) is read from the loaded URDF. The (4, n) allocation matrix maps
    per-rotor normalized thrust to normalized [roll, pitch, yaw, thrust]:
    roll/pitch from ``r x u`` moment arms weighted by ``thrust_coef``, yaw
    from ``torque_coef`` (sign = spin direction), collective thrust from the
    vertical thrust component. The mixing matrix is its pseudo-inverse, with
    each command-axis column normalized independently so a unit command on any
    axis drives its most-affected rotor to full authority — the generalization
    of the hand-written sign mixer's ``+/-1`` columns to arbitrary geometry.
    (A single global normalization would scale the small-moment-arm roll/pitch
    columns and the collective column by the same factor, starving thrust.)

    Controllability is a hard requirement: if the allocation matrix has rank
    < 4, the vehicle cannot track all four command axes and instantiation
    raises ``ValueError``.
    """

    def instantiate(self, ctx: DroneContext, rotors: list[RotorSpec]) -> Mixer:
        """Derives the mixing matrix from the loaded URDF's rotor geometry.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.
            rotors (list[RotorSpec]): the rotors being mixed over.

        Returns:
            Mixer: the live mixer.
        """
        base_pos, base_orn = ctx.p.getBasePositionAndOrientation(ctx.uav_id)
        rot = np.array(ctx.p.getMatrixFromQuaternion(base_orn)).reshape(3, 3)

        # moments must be taken about the *whole-body* center of mass, not the
        # URDF root: for a vehicle whose mass is offset from its root (e.g. a
        # quadplane's wing and fuselage) the two differ, and mixing about the
        # root makes pure collective look like a roll/pitch command. For a
        # symmetric multirotor (mass at the root) the CoM is the root, so this
        # leaves those vehicles unchanged.
        com = self._center_of_mass(ctx, base_pos, base_orn)

        # rotor positions relative to the CoM, expressed in the base frame
        positions = []
        for r in rotors:
            link_state = ctx.p.getLinkState(ctx.uav_id, r.link_id)
            positions.append(rot.T @ (np.array(link_state[0]) - com))

        # allocation matrix: per-unit-thrust contribution to [roll, pitch, yaw, T]
        allocation = np.zeros((4, len(rotors)))
        for i, (r, pos) in enumerate(zip(rotors, positions)):
            unit = np.array(r.thrust_unit)
            # normalized per-rotor max thrust and torque
            thrust = r.thrust_coef * r.max_rpm**2
            torque = r.torque_coef * r.max_rpm**2
            moment = np.cross(pos, unit * thrust) + unit * torque
            allocation[0, i] = moment[0]  # roll
            allocation[1, i] = moment[1]  # pitch
            allocation[2, i] = moment[2]  # yaw
            allocation[3, i] = unit[2] * thrust  # collective

        if np.linalg.matrix_rank(allocation, tol=1e-9) < 4:
            raise ValueError(
                "Rotor geometry cannot span [roll, pitch, yaw, thrust]: the "
                f"allocation matrix has rank "
                f"{np.linalg.matrix_rank(allocation, tol=1e-9)} < 4. "
                "The vehicle is not controllable with this rotor layout."
            )

        matrix = np.linalg.pinv(allocation)
        # normalize each command axis (column) independently, matching the sign
        # mixer's per-axis unit authority; rank 4 guarantees no zero column, but
        # guard the division anyway
        col_max = np.abs(matrix).max(axis=0)
        col_max = np.where(col_max > 0.0, col_max, 1.0)
        matrix = matrix / col_max
        return Mixer(self, matrix)

    @staticmethod
    def _center_of_mass(ctx: DroneContext, base_pos: tuple, base_orn: tuple) -> np.ndarray:
        """Whole-body center of mass in the world frame.

        ``getBasePositionAndOrientation`` already reports the base link's own
        center of mass; each child link adds its mass at its world CoM
        (``getLinkState(...)[0]``). Massless marker links (rotors, drag bodies)
        contribute nothing.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.
            base_pos (tuple): the base link's world center-of-mass position.
            base_orn (tuple): the base link's world orientation quaternion.

        Returns:
            np.ndarray: the (3,) whole-body center of mass, world frame.
        """
        total_mass = ctx.p.getDynamicsInfo(ctx.uav_id, -1)[0]
        weighted = total_mass * np.array(base_pos, dtype=float)
        for i in range(ctx.p.getNumJoints(ctx.uav_id)):
            mass = ctx.p.getDynamicsInfo(ctx.uav_id, i)[0]
            if mass == 0.0:
                continue
            weighted += mass * np.array(ctx.p.getLinkState(ctx.uav_id, i)[0])
            total_mass += mass
        return weighted / total_mass


if TYPE_CHECKING:
    AnyMixerConfig = MixerConfig
else:
    AnyMixerConfig = AnyVariant(MixerConfig)


class MultirotorConfig(DroneConfig):
    """A generic multirotor described entirely by data.

    Attributes:
        rotors (list[RotorSpec]): the rotors; order defines pwm ordering.
        mixer (AnyMixerConfig): how commands map to rotors.
        controller (None | AnyFlightControllerConfig): the flight controller
            implementing this vehicle's built-in modes; ``None`` restricts the
            vehicle to mode -1 (raw pwm).
        body (None | BoringBodiesConfig): optional drag bodies.
        rotational_drag_coef (NonNegativeFloat): pseudo drag coefficient for
            body-frame rotational damping.
        pwm_floor (NonNegativeFloat): lower pwm saturation bound (idle
            throttle) applied after mixing in controlled modes.
        ground_effect (bool): enable Cheeseman-Bennett rotor ground effect;
            requires every rotor to set ``radius``.
        ground_effect_cap (PositiveFloat): upper clamp on the ground-effect
            thrust multiplier.
        rotor_drag_coef (NonNegativeFloat): Faessler linear rotor-drag
            coefficient; ``0`` disables it.
        battery (None | BatterySpec): optional battery bus modeling voltage sag.
    """

    rotors: list[RotorSpec]
    mixer: AnyMixerConfig
    controller: None | AnyFlightControllerConfig = None
    body: None | BoringBodiesConfig = None
    rotational_drag_coef: NonNegativeFloat = 0.0
    pwm_floor: NonNegativeFloat = 0.05
    # opt-in higher-fidelity rotor effects, threaded into the internal RotorsConfig
    ground_effect: bool = False
    ground_effect_cap: PositiveFloat = 2.0
    rotor_drag_coef: NonNegativeFloat = 0.0
    battery: None | BatterySpec = None

    def instantiate(self, ctx: AviaryContext) -> Multirotor:
        """Instantiates the live multirotor.

        Args:
            ctx (AviaryContext): runtime handles from the aviary.

        Returns:
            Multirotor: the live vehicle.
        """
        return Multirotor(self, ctx)


class Multirotor(DroneInstance):
    """A live multirotor with any rotor count and layout."""

    def __init__(self, config: MultirotorConfig, ctx: AviaryContext) -> None:
        """Instantiates rotors, mixer, controller, and optional drag bodies.

        Args:
            config (MultirotorConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        super().__init__(config, ctx)
        self.config: MultirotorConfig = config

        self.body = (
            config.body.instantiate(self.drone_ctx) if config.body is not None else None
        )
        self.motors: Motors = RotorsConfig(
            rotors=config.rotors,
            ground_effect=config.ground_effect,
            ground_effect_cap=config.ground_effect_cap,
            rotor_drag_coef=config.rotor_drag_coef,
            battery=config.battery,
        ).instantiate(self.drone_ctx)
        self.mixer = config.mixer.instantiate(self.drone_ctx, config.rotors)
        self.controller = (
            config.controller.instantiate(self.control_period)
            if config.controller is not None
            else None
        )

        # aux-state order: body first (contributes nothing), then motors
        if self.body is not None:
            self.components.append(self.body)
        self.components.append(self.motors)

        self.pwm = np.zeros(len(config.rotors))

    def _reset_hook(self) -> None:
        """Sets mode 0 (or -1 when uncontrolled) and zeros commands."""
        self.set_mode(0 if self.controller is not None else -1)
        self.pwm = np.zeros(len(self.config.rotors))

    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        Mode -1 is raw per-rotor pwm; all other modes are defined by the
        configured flight controller (see its docstring).

        Args:
            mode (int): flight mode.
        """
        valid = {-1} | (
            set(self.controller.valid_modes) if self.controller is not None else set()
        )
        if mode not in valid and mode not in self.registered_controllers:
            raise ValueError(
                f"`mode` must be one of {sorted(valid)} or be registered in "
                f"{self.registered_controllers.keys()=}, got {mode}."
            )

        self.mode = mode

        # custom controllers wrap a base mode
        if mode in self.registered_controllers:
            self.instanced_controllers[mode] = self.registered_controllers[mode]()
            mode = self.registered_base_modes[mode]

        # mode -1 takes raw commands: nothing to preset or reset
        if mode == -1:
            self.setpoint = np.zeros(len(self.config.rotors))
            return

        assert self.controller is not None
        state = getattr(self, "state", np.zeros((4, 3)))
        self.setpoint = self.controller.default_setpoint(mode, state)
        self.controller.reset(mode)

    def update_control(self, physics_step: int) -> None:
        """Runs through the controllers.

        Args:
            physics_step (int): the current physics step.
        """
        # skip control if we don't have enough physics steps
        if physics_step % self.physics_control_ratio != 0:
            return

        setpoint = self.setpoint
        mode = self.mode

        # custom controllers run first if any
        if mode in self.registered_controllers:
            setpoint = self.instanced_controllers[mode].step(self.state, setpoint)
            mode = self.registered_base_modes[mode]
            expected = (len(self.config.rotors),) if mode == -1 else (4,)
            assert setpoint.shape == expected, (
                f"custom controller outputting wrong shape, expected {expected} "
                f"but got {setpoint.shape}."
            )

        # mode -1 means raw pwm commands, no mixing, no saturation handling
        if mode == -1:
            self.pwm = np.asarray(setpoint, dtype=float)
            return

        assert self.controller is not None
        cmd = self.controller.step(mode, self.state, setpoint)
        self.pwm = self.mixer.mix(cmd)

        # deal with motor saturations
        # we want to maintain the output low and output high if possible
        high, low = np.max(self.pwm), np.min(self.pwm)
        if high != low:
            pwm_max, pwm_min = min(high, 1.0), max(low, self.config.pwm_floor)
            add = (pwm_min - low) / (pwm_max - low) * (pwm_max - self.pwm)
            sub = (high - pwm_max) / (high - pwm_min) * (self.pwm - pwm_min)
            self.pwm += add - sub
        self.pwm = np.clip(self.pwm, self.config.pwm_floor, 1.0)

    def update_physics(self) -> None:
        """Updates the physics of the vehicle."""
        if self.body is not None:
            self.body.physics_update()
        self.motors.physics_update(self.pwm)

        # simulate rotational damping
        drag_pqr = (
            -np.sign(self.state[0])
            * self.config.rotational_drag_coef
            * (np.array(self.state[0]) ** 2)
        )

        # warning, the physics is funky for bounces
        if len(self.p.getContactPoints()) == 0:
            self.p.applyExternalTorque(self.Id, -1, drag_pqr, self.p.LINK_FRAME)

    def _component_state_update(self, rotation: np.ndarray) -> None:
        """Updates the drag bodies with the current rotation.

        Args:
            rotation (np.ndarray): (3, 3) world-to-local rotation matrix.
        """
        if self.body is not None:
            self.body.state_update(rotation)
