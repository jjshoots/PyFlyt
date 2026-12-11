"""The generic multirotor: any number of rotors, config-defined, one vehicle class.

This replaces 1.0's ``QuadX``. A quadrotor-X is just one configuration
(``PyFlyt.core.vehicles.presets.QUADX_CF2X``); hexas, octos, tris, and coaxes
are the same class with different ``RotorsConfig`` arrays and mixers.

Mixers form their own small variant family:

- :class:`SignMixerConfig` — an explicit command-to-pwm matrix, exactly 1.0's
  hand-written ``motor_map`` (used for legacy equivalence).
- :class:`GeometryMixerConfig` — the allocation matrix is *derived* from rotor
  link positions (read from the URDF at instantiation) and rotor coefficients,
  pseudo-inverted and normalized. Controllability is a rank check.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import model_validator

from PyFlyt.base import AnyVariant, ClassConfig, ClassInstance
from PyFlyt.base.types import FloatArray, FrozenSequence, NonNegativeFloat, Vec3, Vec4
from PyFlyt.core.components.base import DroneContext
from PyFlyt.core.components.boring_bodies import BoringBodies, BoringBodiesConfig
from PyFlyt.core.components.motors import Motors, RotorsConfig, RotorSpec
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance
from PyFlyt.core.vehicles.controllers.base import AnyFlightControllerConfig


class MixerConfig(ClassConfig):
    """Family root for multirotor mixer configs."""

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.vehicles._registry"

    def check_rotors(self, rotors: Sequence[RotorSpec]) -> None:
        """Checks that this mixer can mix over ``rotors``, from config data alone.

        The owning vehicle config calls this from its own ``_check_*``
        validator, so a mixer that cannot serve the vehicle's rotors is rejected
        when the vehicle config is constructed. The default accepts any rotors.

        Args:
            rotors (Sequence[RotorSpec]): the rotors being mixed over.

        Raises:
            ValueError: if the mixer cannot mix over ``rotors``.
        """

    @abstractmethod
    def instantiate(self, ctx: DroneContext, rotors: Sequence[RotorSpec]) -> Mixer:
        """Instantiates the live mixer.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.
            rotors (Sequence[RotorSpec]): the rotors being mixed over.

        Returns:
            Mixer: the live mixer.
        """
        raise NotImplementedError


class Mixer(ClassInstance):
    """A live mixer mapping a normalized command vector to per-rotor pwm."""

    def __init__(self, config: MixerConfig, matrix: FloatArray) -> None:
        """Stores the mixing matrix.

        Args:
            config (MixerConfig): the config describing this mixer.
            matrix (FloatArray): (num_rotors, 4) command-to-pwm matrix.
        """
        self.config = config
        self.matrix = matrix

    def mix(self, cmd: FloatArray) -> FloatArray:
        """Mixes a normalized [roll, pitch, yaw, thrust] command into pwm.

        Args:
            cmd (FloatArray): (4,) normalized command vector.

        Returns:
            FloatArray: (num_rotors,) pwm values (pre-saturation).
        """
        return np.matmul(self.matrix, cmd)


class SignMixerConfig(MixerConfig):
    """An explicit, hand-written command-to-pwm matrix (1.0's ``motor_map``).

    Attributes:
        matrix (FrozenSequence[tuple[float, float, float, float]]): one
            (roll, pitch, yaw, thrust) row per rotor.
    """

    matrix: FrozenSequence[tuple[float, float, float, float]]

    def check_rotors(self, rotors: Sequence[RotorSpec]) -> None:
        """Requires one matrix row per rotor.

        Args:
            rotors (Sequence[RotorSpec]): the rotors being mixed over.

        Raises:
            ValueError: if the row count of ``matrix`` differs from the rotor
                count.
        """
        if len(self.matrix) != len(rotors):
            raise ValueError(
                f"`matrix` has {len(self.matrix)} rows but the vehicle has "
                f"{len(rotors)} rotors; it needs one row per rotor."
            )

    def instantiate(self, ctx: DroneContext, rotors: Sequence[RotorSpec]) -> Mixer:
        """Instantiates the mixer from its explicit matrix.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.
            rotors (Sequence[RotorSpec]): the rotors being mixed over.

        Returns:
            Mixer: the live mixer.
        """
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
    raises ``ValueError``. This check cannot be a config validator: the rotor
    positions exist only in the loaded URDF.
    """

    def instantiate(self, ctx: DroneContext, rotors: Sequence[RotorSpec]) -> Mixer:
        """Derives the mixing matrix from the loaded URDF's rotor geometry.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.
            rotors (Sequence[RotorSpec]): the rotors being mixed over.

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

        # checked here, not on the config: the rank depends on rotor positions
        # that are only known once the URDF is loaded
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
    def _center_of_mass(
        ctx: DroneContext, base_pos: Vec3, base_orn: Vec4
    ) -> FloatArray:
        """Whole-body center of mass in the world frame.

        ``getBasePositionAndOrientation`` already reports the base link's own
        center of mass; each child link adds its mass at its world CoM
        (``getLinkState(...)[0]``). Massless marker links (rotors, drag bodies)
        contribute nothing.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.
            base_pos (Vec3): the base link's world center-of-mass position.
            base_orn (Vec4): the base link's world orientation quaternion.

        Returns:
            FloatArray: the (3,) whole-body center of mass, world frame.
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


def hover_thrust(mixer: Mixer, motors: Motors, weight: float) -> float:
    """The collective thrust command that holds ``weight`` at level hover.

    A collective command ``T`` with zero roll, pitch and yaw mixes to the pwm
    ``c_i * T`` on rotor ``i``, where ``c_i`` is the thrust column of the
    mixing matrix. The rotor then thrusts ``k_i * (c_i * T * max_rpm_i)^2``
    along its ``thrust_unit``, so the vertical thrust of the level vehicle is
    ``T^2 * sum_i k_i * (c_i * max_rpm_i)^2 * sign(c_i) * u_i``, with ``u_i``
    the vertical part of the thrust unit. Setting it equal to ``weight``
    gives ``T``. The rotor constants are those of the live ``motors``, so a
    randomized vehicle gets the value of its own sampled rotors.

    It leaves out tilt, battery sag, ground effect, rotor faults, rotor drag,
    and the pwm saturation of the mixer; the height loops correct for them.

    Args:
        mixer (Mixer): the live mixer of the rotors.
        motors (Motors): the live rotors.
        weight (float): the weight to hold up, N.

    Returns:
        float: the collective thrust command, on the pwm scale; ``0.0`` if a
            collective command gives no upward thrust.
    """
    column = mixer.matrix[:, 3]
    vertical = motors.thrust_unit[:, 2, 0]
    lift = float(
        np.sum(
            motors.thrust_coef[:, 0]
            * (column * motors.max_rpm) ** 2
            * np.sign(column)
            * vertical
        )
    )
    if lift <= 0.0:
        return 0.0
    return math.sqrt(weight / lift)


class MultirotorConfig(DroneConfig):
    """A generic multirotor described entirely by data.

    Attributes:
        rotors (RotorsConfig): the rotor array; the order of its ``rotors``
            list defines pwm ordering. The opt-in rotor fidelity effects
            (ground effect, rotor drag, battery sag) are fields of this config.
        mixer (AnyMixerConfig): how commands map to rotors.
        controller (None | AnyFlightControllerConfig): the flight controller
            implementing this vehicle's built-in modes; ``None`` restricts the
            vehicle to mode -1 (raw pwm).
        body (None | BoringBodiesConfig): optional drag bodies.
        rotational_drag_coef (NonNegativeFloat): pseudo drag coefficient for
            body-frame rotational damping.
        pwm_floor (NonNegativeFloat): lower pwm saturation bound (idle
            throttle) applied after mixing in controlled modes.
    """

    rotors: RotorsConfig
    mixer: AnyMixerConfig
    controller: None | AnyFlightControllerConfig = None
    body: None | BoringBodiesConfig = None
    rotational_drag_coef: NonNegativeFloat = 0.0
    pwm_floor: NonNegativeFloat = 0.05

    @model_validator(mode="after")
    def _check_mixer_rotors(self) -> MultirotorConfig:
        """Requires the mixer to be able to mix over this vehicle's rotors.

        Returns:
            MultirotorConfig: the validated config.

        Raises:
            ValueError: if ``mixer`` rejects ``rotors`` (for example a sign
                mixer whose row count differs from the rotor count).
        """
        self.mixer.check_rotors(self.rotors.rotors)
        return self

    def builtin_modes(self) -> Sequence[int]:
        """The flight modes this vehicle implements itself.

        Returns:
            Sequence[int]: mode -1 (raw per-rotor pwm), then the modes of the
                configured flight controller, if any.
        """
        if self.controller is None:
            return (-1,)
        return (-1, *self.controller.valid_modes())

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

        self.body: None | BoringBodies = (
            config.body.instantiate(self.drone_ctx) if config.body is not None else None
        )
        self.motors: Motors = config.rotors.instantiate(self.drone_ctx)
        self.mixer = config.mixer.instantiate(self.drone_ctx, config.rotors.rotors)
        self.controller = (
            config.controller.instantiate(
                self.control_period,
                hover_thrust(self.mixer, self.motors, self.weight()),
            )
            if config.controller is not None
            else None
        )

        # aux-state order: body first (contributes nothing), then motors
        if self.body is not None:
            self.components.append(self.body)
        self.components.append(self.motors)

        self.num_rotors = len(config.rotors.rotors)
        self.pwm = np.zeros(self.num_rotors)

    def _reset_hook(self) -> None:
        """Sets mode 0 (or -1 when uncontrolled) and zeros commands."""
        self.set_mode(0 if self.controller is not None else -1)
        self.pwm = np.zeros(self.num_rotors)

    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        Mode -1 is raw per-rotor pwm; the other built-in modes are defined by
        the configured flight controller (see its docstring). A mode added by a
        mode controller cascades into one of those.

        Args:
            mode (int): flight mode.

        Raises:
            ValueError: if ``mode`` is neither a built-in mode nor the mode of
                a configured mode controller.
        """
        mode = self._select_mode(mode)

        # mode -1 takes raw commands: nothing to preset or reset
        if mode == -1:
            self.setpoint = np.zeros(self.num_rotors)
            return

        assert self.controller is not None
        self.setpoint = self.controller.default_setpoint(mode, self.state)
        self.controller.reset(mode)

    def update_control(self, physics_step: int) -> None:
        """Runs through the controllers.

        Args:
            physics_step (int): the current physics step.
        """
        # skip control if we don't have enough physics steps
        if physics_step % self.physics_control_ratio != 0:
            return

        # a mode controller, if the mode has one, runs ahead of its base mode
        mode, setpoint = self._cascade_mode_controller()
        if self.mode in self.mode_controllers:
            expected = (self.num_rotors,) if mode == -1 else (4,)
            assert setpoint.shape == expected, (
                f"mode controller outputting wrong shape, expected {expected} "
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
        if len(self.p.client.getContactPoints()) == 0:
            self.p.applyExternalTorque(self.Id, -1, drag_pqr, self.p.LINK_FRAME)

    def _component_state_update(self, rotation: FloatArray) -> None:
        """Updates the drag bodies with the current rotation.

        Args:
            rotation (FloatArray): (3, 3) world-to-local rotation matrix.
        """
        if self.body is not None:
            self.body.state_update(rotation)
