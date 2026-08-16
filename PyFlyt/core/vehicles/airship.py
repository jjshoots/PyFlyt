"""The config-driven airship: a lighter-than-air, thrust-vectored blimp.

An airship is the honest composition of one new physics primitive and three
reused ones:

- a :class:`~PyFlyt.core.components.buoyancy.Buoyancy` envelope (the only new
  component) — a constant world-vertical lift equal to the weight of displaced
  air, applied high above the gondola so the craft is passively pendulum-stable;
- aerodynamic :class:`~PyFlyt.core.components.boring_bodies.BoringBodies` drag on
  the envelope (its large broadside area is what makes an airship slow);
- a pair of :class:`~PyFlyt.core.components.motors.Motors` thrusters, each
  vectored by a :class:`~PyFlyt.core.components.gimbals.Gimbals` gimbal (a
  *modulator*, exactly as the rocket vectors its booster).

Common thrust cruises, differential thrust yaws, and tilting both thrusters
redirects thrust upward to climb — an underactuated but fully controllable
vehicle, all from one config tree.

:data:`~PyFlyt.core.vehicles.presets.AIRSHIP_DEFAULT` bakes the bundled
``models/vehicles/airship/airship.urdf`` (emitted by
``tools/generate_airship.py``) into a near-neutrally-buoyant blimp.
"""

from __future__ import annotations

import numpy as np
from pydantic import model_validator

from PyFlyt.core.components.boring_bodies import BoringBodies, BoringBodiesConfig
from PyFlyt.core.components.buoyancy import Buoyancy, BuoyancyConfig
from PyFlyt.core.components.gimbals import Gimbals, GimbalsConfig
from PyFlyt.core.components.motors import Motors, RotorsConfig
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance


class AirshipConfig(DroneConfig):
    """A lighter-than-air, thrust-vectored airship described entirely by data.

    Attributes:
        envelope (BuoyancyConfig): the buoyant envelope(s) providing static lift.
        bodies (BoringBodiesConfig): the envelope/gondola aerodynamic drag.
        thrusters (RotorsConfig): the propelling thrusters; their list order is
            the pwm actuation order.
        gimbal (GimbalsConfig): one gimbal per thruster, vectoring its thrust;
            must have exactly as many gimbals as there are thrusters.
    """

    envelope: BuoyancyConfig
    bodies: BoringBodiesConfig
    thrusters: RotorsConfig
    gimbal: GimbalsConfig

    @model_validator(mode="after")
    def _check_gimbal_count(self) -> AirshipConfig:
        """Requires one gimbal per thruster (each thruster is vectored).

        Returns:
            AirshipConfig: the validated config.

        Raises:
            ValueError: if the gimbal count does not equal the thruster count.
        """
        n_thrusters = len(self.thrusters.rotors)
        n_gimbals = len(self.gimbal.gimbals)
        if n_gimbals != n_thrusters:
            raise ValueError(
                f"`gimbal` must have one gimbal per thruster: got {n_gimbals} "
                f"gimbals for {n_thrusters} thrusters."
            )
        return self

    def instantiate(self, ctx: AviaryContext) -> Airship:
        """Instantiates the live airship.

        Args:
            ctx (AviaryContext): runtime handles from the aviary.

        Returns:
            Airship: the live vehicle.
        """
        return Airship(self, ctx)


class Airship(DroneInstance):
    """A live thrust-vectored airship with any thruster layout.

    The actuator command ``cmd`` has ``2 * n`` entries for ``n`` thrusters:
    the ``n`` thruster pwms first, then the ``n`` per-thruster gimbal tilts
    (each tilt drives its gimbal's first axis; the second axis is unused).

    Flight modes:

    - ``-1``: raw per-actuator commands ``[pwm_0..pwm_{n-1}, tilt_0..tilt_{n-1}]``,
      each in ``[-1, 1]``.
    - ``0``: the compact ``[forward, yaw, climb]`` command (available only for
      the standard two-thruster airship): ``forward`` is common thrust,
      ``yaw`` is differential thrust (port minus starboard), and ``climb``
      tilts both thrusters to vector thrust upward.
    - any registered custom controller id, cascading into a base mode exactly as
      the other vehicles do.
    """

    def __init__(self, config: AirshipConfig, ctx: AviaryContext) -> None:
        """Instantiates the envelope, drag bodies, thrusters, and gimbals.

        Args:
            config (AirshipConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        super().__init__(config, ctx)
        self.config: AirshipConfig = config

        self.buoyancy: Buoyancy = config.envelope.instantiate(self.drone_ctx)
        self.bodies: BoringBodies = config.bodies.instantiate(self.drone_ctx)
        self.motors: Motors = config.thrusters.instantiate(self.drone_ctx)
        self.gimbal: Gimbals = config.gimbal.instantiate(self.drone_ctx)

        # aux-state order: the buoyancy and drag bodies carry no actuation state
        # (empty), so they lead; the thrusters and gimbals follow.
        self.components.append(self.buoyancy)
        self.components.append(self.bodies)
        self.components.append(self.motors)
        self.components.append(self.gimbal)

        self.num_thrusters = len(config.thrusters.rotors)
        self.num_actuators = 2 * self.num_thrusters
        self.cmd = np.zeros(self.num_actuators)

    def _reset_hook(self) -> None:
        """Sets mode 0 and zeros the setpoint/command."""
        self.set_mode(0)
        self.cmd = np.zeros(self.num_actuators)

    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        Mode -1 takes raw per-actuator commands; mode 0 takes the compact
        ``[forward, yaw, climb]`` command and is only defined for the standard
        two-thruster airship. Registered custom controllers wrap a base mode.

        Args:
            mode (int): flight mode.

        Raises:
            ValueError: if ``mode`` is neither -1, 0, nor a registered
                controller id, or if mode 0 is selected on an airship that does
                not have exactly two thrusters.
        """
        if mode not in (-1, 0) and mode not in self.registered_controllers:
            raise ValueError(
                f"`mode` must be -1 or 0 or be registered in "
                f"{self.registered_controllers.keys()=}, got {mode}."
            )

        self.mode = mode

        # custom controllers wrap a base mode
        base_mode = mode
        if mode in self.registered_controllers:
            self.instanced_controllers[mode] = self.registered_controllers[mode]()
            base_mode = self.registered_base_modes[mode]

        if base_mode == 0 and self.num_thrusters != 2:
            raise ValueError(
                "mode 0 (the [forward, yaw, climb] mixer) is only defined for a "
                f"two-thruster airship, but this one has {self.num_thrusters}; "
                "use mode -1 (raw per-actuator commands) instead."
            )

        # preset the setpoint to the base mode's shape
        if base_mode == -1:
            self.setpoint = np.zeros(self.num_actuators)
        else:
            self.setpoint = np.zeros(3)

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
            expected = (self.num_actuators,) if mode == -1 else (3,)
            assert setpoint.shape == expected, (
                f"custom controller outputting wrong shape, expected {expected} "
                f"but got {setpoint.shape}."
            )

        # mode -1 means raw per-actuator commands
        if mode == -1:
            self.cmd = np.asarray(setpoint, dtype=float)
            return

        # mode 0: [forward, yaw, climb] -> two pwms + two tilts. Differential
        # thrust (port minus starboard) yaws; a shared tilt vectors thrust up.
        forward, yaw, climb = setpoint
        pwm_port = np.clip(forward - yaw, -1.0, 1.0)
        pwm_starboard = np.clip(forward + yaw, -1.0, 1.0)
        tilt = np.clip(climb, -1.0, 1.0)
        self.cmd = np.array([pwm_port, pwm_starboard, tilt, tilt])

    def update_physics(self) -> None:
        """Applies buoyancy, drag, and the vectored thruster forces."""
        pwm = self.cmd[: self.num_thrusters]
        tilt = self.cmd[self.num_thrusters :]

        # static lift and aerodynamic drag
        self.buoyancy.physics_update()
        self.bodies.physics_update()

        # each thruster is vectored by its gimbal's first axis; the gimbal is a
        # modulator (produces rotations, applies no force), so its output feeds
        # the motors' thrust update. The unused second axis is held at zero.
        gimbal_cmd = np.stack([tilt, np.zeros(self.num_thrusters)], axis=1)
        rotation = self.gimbal.compute_rotation(gimbal_cmd)
        self.motors.physics_update(pwm, rotation=rotation)

    def _component_state_update(self, rotation: np.ndarray) -> None:
        """Feeds the current rotation to the drag bodies.

        Only the drag bodies need the simulation's rotation (for their local
        velocities); buoyancy, thrusters, and gimbals do not.

        Args:
            rotation (np.ndarray): (3, 3) world-to-local rotation matrix.
        """
        self.bodies.state_update(rotation)
