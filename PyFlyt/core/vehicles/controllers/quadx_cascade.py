"""The QuadX cascaded PID flight controller, ported from PyFlyt 1.0.

This is a port of the flight-control cascade that lived inside 1.0's
``QuadX.set_mode`` / ``QuadX.update_control``, re-expressed as a
:class:`~PyFlyt.core.vehicles.controllers.base.FlightController`. All gains are
config data (:class:`~PyFlyt.core.vehicles.controllers.pid.PIDConfig`); the
controller owns nothing physical and knows nothing about mixing — it turns a
setpoint into a normalized ``[roll, pitch, yaw, thrust]`` command vector, and
the owning :class:`~PyFlyt.core.vehicles.multirotor.Multirotor` mixes and
saturates that into per-rotor pwm.

Flight modes (identical to 1.0):

- 0: vp, vq, vr, T          (angular velocities, thrust)
- 1: p, q, r, vz            (angular positions, ground z-velocity)
- 2: vp, vq, vr, z          (angular velocities, height)
- 3: p, q, r, z             (angular positions, height)
- 4: u, v, vr, z            (local xy-velocity, yaw-rate, height)
- 5: u, v, vr, vz           (local xy-velocity, yaw-rate, z-velocity)
- 6: vx, vy, vr, vz         (ground xy-velocity, yaw-rate, z-velocity)
- 7: x, y, r, z             (position, yaw, height)

Here ``p, q, r`` are the roll, pitch and yaw angles (rad) and ``vp, vq, vr``
their rates (rad/s). ``T`` is the collective thrust command, clipped to
``[0, 1]``: it is on the pwm scale, where a rotor's pwm is its throttle as a
fraction of its ``max_rpm`` (thrust goes as rpm squared).

Mode ``-1`` (raw per-rotor pwm) is a drone-level convention handled entirely by
the :class:`~PyFlyt.core.vehicles.multirotor.Multirotor`; it never reaches this
controller, which is why :meth:`QuadXCascadeConfig.valid_modes` excludes it.

One change from 1.0: in modes 1 to 7 the thrust command is the hover thrust
(the collective command that holds the vehicle's weight at level hover, which
the vehicle computes from the simulated body) plus the output of the z loops.
The z-velocity integrator thus carries only the residual (tilt, drag, battery
sag, model error), and a vehicle commanded to hold a height does not first
sag below it while the integrator winds up.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from PyFlyt.base.types import FloatArray
from PyFlyt.core.vehicles.controllers.base import (
    FlightController,
    FlightControllerConfig,
)
from PyFlyt.core.vehicles.controllers.pid import PID, PIDConfig


class QuadXCascadeConfig(FlightControllerConfig):
    """Config for the QuadX cascaded PID controller (variant ``quad_x_cascade``).

    Each field holds the gains for one loop of the cascade. The three attitude
    loops (``ang_vel``, ``ang_pos``) are three-dimensional; the horizontal
    linear loops (``lin_vel``, ``lin_pos``) are two-dimensional; the height
    loops (``z_pos``, ``z_vel``) are one-dimensional.

    Attributes:
        ang_vel (PIDConfig): angular-velocity loop; outputs normalized body
            torque. Three-dimensional.
        ang_pos (PIDConfig): angular-position loop; outputs an angular-velocity
            command. Three-dimensional.
        lin_vel (PIDConfig): horizontal linear-velocity loop; outputs an
            angular-position command. Two-dimensional.
        lin_pos (PIDConfig): horizontal linear-position loop; outputs a
            linear-velocity command. Two-dimensional.
        z_pos (PIDConfig): height-position loop; outputs a z-velocity command.
            One-dimensional.
        z_vel (PIDConfig): z-velocity loop; outputs a normalized thrust command.
            One-dimensional.
    """

    ang_vel: PIDConfig
    ang_pos: PIDConfig
    lin_vel: PIDConfig
    lin_pos: PIDConfig
    z_pos: PIDConfig
    z_vel: PIDConfig

    def valid_modes(self) -> Sequence[int]:
        """The built-in flight modes this controller implements.

        Returns:
            Sequence[int]: ``range(0, 8)`` — modes 0 through 7. Mode -1 is a
                drone-level convention and is deliberately excluded.
        """
        return range(0, 8)

    def instantiate(self, control_period: float, hover_thrust: float) -> QuadXCascade:
        """Instantiates the live QuadX cascade controller.

        Args:
            control_period (float): seconds per control step.
            hover_thrust (float): the collective thrust command, on the pwm
                scale, that holds the vehicle's weight at level hover; the
                feedforward of the height loops.

        Returns:
            QuadXCascade: the live controller.
        """
        return QuadXCascade(self, control_period, hover_thrust)


class QuadXCascade(FlightController):
    """The live QuadX cascaded PID controller implementing modes 0..7.

    The cascade mirrors 1.0: on a mode change, only the PID loops that mode
    uses are (re)instantiated and reset; each control step runs the setpoint
    down through those loops to a ``[roll, pitch, yaw, thrust]`` command. In
    modes 1 to 7 the thrust adds ``hover_thrust``, which 1.0 did not.

    Attributes:
        hover_thrust (float): the collective thrust command, on the pwm scale,
            that holds the vehicle's weight at level hover.
    """

    def __init__(
        self, config: QuadXCascadeConfig, control_period: float, hover_thrust: float
    ) -> None:
        """Prepares empty PID slots; loops are built per-mode in :meth:`reset`.

        Args:
            config (QuadXCascadeConfig): the config describing this controller.
            control_period (float): seconds per control step.
            hover_thrust (float): the collective thrust command, on the pwm
                scale, that holds the vehicle's weight at level hover.
        """
        super().__init__(config, control_period, hover_thrust)
        self.config: QuadXCascadeConfig = config
        self.PIDs: list[PID] = []
        self.z_PIDs: list[PID] = []

    def default_setpoint(self, mode: int, state: FloatArray) -> FloatArray:
        """The setpoint preset applied when switching into ``mode``.

        Verbatim port of 1.0 ``QuadX.set_mode``'s preset block.

        Args:
            mode (int): the mode being switched into.
            state (FloatArray): the vehicle's current (4, 3) state.

        Returns:
            FloatArray: the preset setpoint.
        """
        if mode == 0:
            # racing mode, thrust to 0
            return np.array([0.0, 0.0, 0.0, -1.0])
        elif mode in [1, 5, 6]:
            # anything with a vz component, set to 0 vz
            return np.array([0.0, 0.0, 0.0, 0.0])
        elif mode == 7:
            # position mode just hold position
            return np.array([*state[-1, :2], state[1, -1], state[-1, -1]])
        else:
            # everything else set to 0 except z component maintain
            setpoint = np.array([0.0, 0.0, 0.0, 0.0])
            setpoint[-1] = state[-1, -1]
            return setpoint

    def reset(self, mode: int) -> None:
        """(Re)builds and resets the PID loops used by ``mode``.

        Verbatim port of 1.0 ``QuadX.set_mode``'s PID-instantiation block. The
        two height loops are always rebuilt (1.0 held them for the object's
        lifetime); the attitude/linear loops are rebuilt only for the modes that
        use them. In the horizontal linear-velocity modes 4/5/6 only the
        roll/pitch axes of the angular-position loop run (``dims=2``),
        mirroring 1.0's ``self.Kp_ang_pos[:2]`` slicing.

        Args:
            mode (int): the mode being switched into.
        """
        period = self.control_period

        # height controllers: [z_vel, z_pos] (built once per mode change)
        self.z_PIDs = [
            self.config.z_vel.instantiate(period),
            self.config.z_pos.instantiate(period),
        ]

        # attitude / linear controllers, per mode
        self.PIDs = []
        if mode in [0, 2]:
            self.PIDs = [self.config.ang_vel.instantiate(period)]
        elif mode in [1, 3]:
            self.PIDs = [
                self.config.ang_vel.instantiate(period),
                self.config.ang_pos.instantiate(period),
            ]
        elif mode in [4, 5, 6]:
            self.PIDs = [
                self.config.ang_vel.instantiate(period),
                self.config.ang_pos.instantiate(period, dims=2),
                self.config.lin_vel.instantiate(period),
            ]
        elif mode == 7:
            self.PIDs = [
                self.config.ang_vel.instantiate(period),
                self.config.ang_pos.instantiate(period),
                self.config.lin_vel.instantiate(period),
                self.config.lin_pos.instantiate(period),
            ]

        for controller in self.PIDs:
            controller.reset()
        for controller in self.z_PIDs:
            controller.reset()

    def step(self, mode: int, state: FloatArray, setpoint: FloatArray) -> FloatArray:
        """Runs one control step, cascading the setpoint down to a command.

        Port of 1.0 ``QuadX.update_control``'s cascade, up to (but not
        including) the motor-map mixing: the returned 4-vector is 1.0's ``cmd``
        that fed ``np.matmul(self.motor_map, cmd)``, except that in modes 1 to
        7 its thrust adds the hover-thrust feedforward. Mixing and pwm
        saturation now live in the owning
        :class:`~PyFlyt.core.vehicles.multirotor.Multirotor`.

        Args:
            mode (int): the active flight mode (0..7).
            state (FloatArray): the vehicle's current (4, 3) state.
            setpoint (FloatArray): the current setpoint.

        Returns:
            FloatArray: the normalized ``[roll, pitch, yaw, thrust]`` command.
        """
        setpoint = np.asarray(setpoint)

        # this is the thing we cascade down controllers
        a_output = setpoint[:3].copy()
        z_output = setpoint[-1].copy()

        # base level controllers
        if mode in [0, 2]:
            a_output = self.PIDs[0].step(state[0], a_output)
        elif mode in [1, 3]:
            a_output = self.PIDs[1].step(state[1], a_output)
            a_output = self.PIDs[0].step(state[0], a_output)
        elif mode in [4, 5]:
            a_output[:2] = self.PIDs[2].step(state[2][:2], a_output[:2])
            a_output[:2] = np.array([-a_output[1], a_output[0]])
            a_output[:2] = self.PIDs[1].step(state[1][:2], a_output[:2])
            a_output = self.PIDs[0].step(state[0], a_output)
        elif mode == 6:
            c = math.cos(state[1, -1])
            s = math.sin(state[1, -1])
            rot_mat = np.array([[c, -s], [s, c]]).T
            a_output[:2] = np.matmul(rot_mat, a_output[:2])

            a_output[:2] = self.PIDs[2].step(state[2][:2], a_output[:2])
            a_output[:2] = np.array([-a_output[1], a_output[0]])
            a_output[:2] = self.PIDs[1].step(state[1][:2], a_output[:2])
            a_output = self.PIDs[0].step(state[0], a_output)
        elif mode == 7:
            a_output[:2] = self.PIDs[3].step(state[3][:2], a_output[:2])

            c = math.cos(state[1, -1])
            s = math.sin(state[1, -1])
            rot_mat = np.array([[c, -s], [s, c]]).T
            a_output[:2] = np.matmul(rot_mat, a_output[:2])

            a_output[:2] = self.PIDs[2].step(state[2][:2], a_output[:2])
            a_output = np.array([-a_output[1], a_output[0], a_output[2]])
            a_output = self.PIDs[1].step(state[1], a_output)
            a_output = self.PIDs[0].step(state[0], a_output)

        # height controllers; the closed loops add the hover-thrust feedforward,
        # so the z-velocity integrator carries only the residual
        if mode == 0:
            z_output = np.clip(z_output, 0.0, 1.0).flatten()
        elif mode in [1, 5, 6]:
            z_output = self.z_PIDs[0].step(state[2][-1].flatten(), z_output)
            z_output = np.clip(self.hover_thrust + z_output, 0, 1)
        elif mode in [2, 3, 4, 7]:
            z_output = self.z_PIDs[1].step(state[3][-1].flatten(), z_output)
            z_output = self.z_PIDs[0].step(state[2][-1].flatten(), z_output)
            z_output = np.clip(self.hover_thrust + z_output, 0, 1)

        # the 4-vector command (1.0's `cmd`); mixing happens in the Multirotor
        return np.array([*a_output, *z_output])
