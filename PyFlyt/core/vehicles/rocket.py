"""The thrust-vectored rocket: a 1:10 scale SpaceX-style booster, config-driven.

This is the 2.0 port of 1.0's ``Rocket``. A rocket is a fuselage drag body,
four controllable grid-fin lifting surfaces (the *finlets*), a single
throttleable, reignitable :class:`~PyFlyt.core.components.boosters.Boosters`
unit, and a two-axis :class:`~PyFlyt.core.components.gimbals.Gimbals` that
thrust-vectors the booster.

The gimbal is a *modulator*: it applies no forces of its own. Each physics
step the drone asks it for a rotation matrix via ``compute_rotation`` and feeds
that into ``Boosters.physics_update`` so the thrust axis is vectored.

:data:`ROCKET_DEFAULT` bakes ``models/vehicles/rocket/rocket.yaml`` verbatim,
reproducing 1.0's ``drone_type="rocket"``.
"""

from __future__ import annotations

import numpy as np

from PyFlyt.base import NonNegativeFloat
from PyFlyt.core.components.boosters import Boosters, BoostersConfig, BoosterSpec
from PyFlyt.core.components.boring_bodies import (
    BoringBodies,
    BoringBodiesConfig,
    BoringBodySpec,
)
from PyFlyt.core.components.gimbals import Gimbals, GimbalsConfig, GimbalSpec
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfaces,
    LiftingSurfacesConfig,
    LiftingSurfaceSpec,
)
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance


class RocketConfig(DroneConfig):
    """A thrust-vectored rocket described entirely by data.

    Mirrors the structure of 1.0's ``Rocket``: a fuselage drag body, four
    grid-fin lifting surfaces mixed by a fixed command matrix, one throttleable
    booster, and a two-axis booster gimbal.

    Attributes:
        bodies (BoringBodiesConfig): the fuselage drag body.
        finlets (list[LiftingSurfaceSpec]): the four controllable finlets, in
            the order the finlet mixing matrix's rows address them.
        finlet_map (tuple[tuple[float, float, float], ...]): 1.0's ``finlet_map``
            — one ``(force_x, force_y, yaw)`` mixing row per finlet, mapping the
            three finlet setpoint channels to per-finlet actuation.
        boosters (BoostersConfig): the throttleable, reignitable booster.
        gimbal (GimbalsConfig): the two-axis booster gimbal (a modulator).
        starting_fuel_ratio (NonNegativeFloat): fraction of full fuel the
            booster is reset to; 1.0's default is ``0.05``.
    """

    bodies: BoringBodiesConfig
    finlets: list[LiftingSurfaceSpec]
    finlet_map: tuple[tuple[float, float, float], ...]
    boosters: BoostersConfig
    gimbal: GimbalsConfig
    starting_fuel_ratio: NonNegativeFloat = 0.05

    def instantiate(self, ctx: AviaryContext) -> Rocket:
        """Instantiates the live rocket.

        Args:
            ctx (AviaryContext): runtime handles from the aviary.

        Returns:
            Rocket: the live vehicle.
        """
        return Rocket(self, ctx)


class Rocket(DroneInstance):
    """A live thrust-vectored rocket with throttleable boosters and finlets.

    The setpoint for mode 0 has 7 channels:

    - ``[0]`` finlet x deflection (a ``force_x`` demand on the finlets)
    - ``[1]`` finlet y deflection (a ``force_y`` demand on the finlets)
    - ``[2]`` finlet yaw (a yaw demand on the finlets)
    - ``[3]`` booster ignition, in ``[0, 1]``
    - ``[4]`` booster throttle, in ``[0, 1]``
    - ``[5]`` booster gimbal axis 1, in ``[-1, 1]``
    - ``[6]`` booster gimbal axis 2, in ``[-1, 1]``

    Channels ``[0:3]`` are mixed through ``finlet_map`` into four per-finlet
    actuations; the remaining channels pass straight through. The resulting
    8-element actuator command ``cmd`` is
    ``[finlet0, finlet1, finlet2, finlet3, ignition, throttle, gimbal1, gimbal2]``.
    """

    def __init__(self, config: RocketConfig, ctx: AviaryContext) -> None:
        """Instantiates the fuselage, finlets, booster, and gimbal.

        Args:
            config (RocketConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        super().__init__(config, ctx)
        self.config: RocketConfig = config

        self.bodies: BoringBodies = config.bodies.instantiate(self.drone_ctx)
        self.finlets: LiftingSurfaces = LiftingSurfacesConfig(
            surfaces=config.finlets
        ).instantiate(self.drone_ctx)
        self.finlet_map = np.array(config.finlet_map)
        self.boosters: Boosters = config.boosters.instantiate(self.drone_ctx)
        self.gimbal: Gimbals = config.gimbal.instantiate(self.drone_ctx)

        # aux-state order matches 1.0's update_state concatenation: finlets,
        # then boosters, then gimbal. The fuselage drag body contributes no
        # aux state (empty), so it leads the list, mirroring the multirotor.
        self.components.append(self.bodies)
        self.components.append(self.finlets)
        self.components.append(self.boosters)
        self.components.append(self.gimbal)

        self.setpoint = np.zeros(7)
        self.cmd = np.zeros(8)

    def _reset_hook(self) -> None:
        """Sets mode 0, zeros setpoint/command, and refuels the booster.

        The base ``reset`` already reset every component uniformly (refuelling
        the booster to full); this re-resets the booster to the configured
        ``starting_fuel_ratio``, exactly as 1.0's ``Rocket.reset`` did.
        """
        self.set_mode(0)
        self.setpoint = np.zeros(7)
        self.cmd = np.zeros(8)
        self.boosters.reset(starting_fuel_ratio=self.config.starting_fuel_ratio)

    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        The rocket has exactly one built-in mode, 0 (see the class docstring
        for its 7-channel setpoint); any other mode must be a registered
        custom controller.

        Args:
            mode (int): flight mode.
        """
        if mode != 0 and mode not in self.registered_controllers:
            raise ValueError(
                f"`mode` must be 0 or a registered controller id in "
                f"{sorted(self.registered_controllers)}, got {mode}."
            )

        self.mode = mode

        # custom controllers are instanced fresh on selection
        if mode in self.registered_controllers:
            self.instanced_controllers[mode] = self.registered_controllers[mode]()

    def update_control(self, physics_step: int) -> None:
        """Runs through the controllers.

        In mode 0 the first three setpoint channels are mixed through
        ``finlet_map`` (clamped to ``[-1, 1]``) and prepended to the pass-through
        booster channels to form the 8-element ``cmd``. Any other (registered)
        mode delegates to its custom controller, whose output *is* the 8-element
        ``cmd`` directly (finlet mixing is bypassed, exactly as in 1.0).

        Args:
            physics_step (int): the current physics step.
        """
        # skip control if we don't have enough physics steps
        if physics_step % self.physics_control_ratio != 0:
            return

        # the default mode
        if self.mode == 0:
            # finlet mapping: (num_finlets, 3) @ (3, 1) -> (num_finlets, 1)
            finlet_cmd = self.finlet_map @ self.setpoint[:3][..., None]
            finlet_cmd = np.clip(finlet_cmd, -1.0, 1.0)

            # prepend the finlet mapping to the remaining pass-through commands
            self.cmd = np.concatenate((finlet_cmd.flatten(), self.setpoint[3:]))
            return

        # otherwise, check that we have a custom controller
        if self.mode not in self.registered_controllers:
            raise ValueError(
                f"Don't have other modes aside from 0, received {self.mode}."
            )

        # custom controllers run if any; their output is the raw 8-element cmd
        cmd = self.instanced_controllers[self.mode].step(self.state, self.setpoint)
        assert cmd.shape == (8,), (
            f"custom controller outputting wrong shape, expected (8,) but got "
            f"{cmd.shape}."
        )
        self.cmd = cmd

    def update_physics(self) -> None:
        """Updates the physics of the vehicle.

        Applies the fuselage drag, actuates the finlets, computes the gimbal
        rotation, and feeds that rotation into the booster's thrust update.
        """
        # update the forces on the main body
        self.bodies.physics_update()

        # actuate lifting surfaces
        self.finlets.physics_update(self.cmd[:4])

        # move the booster gimbal (a modulator: produces a rotation, no forces)
        rotation = self.gimbal.compute_rotation(np.array([self.cmd[6], self.cmd[7]]))

        # update booster, vectoring its thrust axis by the gimbal rotation
        self.boosters.physics_update(
            ignition=self.cmd[[4]],
            pwm=self.cmd[[5]],
            rotation=rotation,
        )

    def _component_state_update(self, rotation: np.ndarray) -> None:
        """Feeds the current rotation to the drag body and finlets.

        Mirrors 1.0's ``update_state``: only the fuselage and the finlets need
        the simulation's rotation; the booster and gimbal do not.

        Args:
            rotation (np.ndarray): (3, 3) world-to-local rotation matrix.
        """
        self.bodies.state_update(rotation)
        self.finlets.state_update(rotation)


# motor/aero constants baked from models/vehicles/rocket/rocket.yaml
_FINLET_PARAMS: dict[str, float] = {
    "Cl_alpha_2D": 6.283,
    "chord": 0.5,
    "span": 0.5,
    "flap_to_chord": 1.0,
    "eta": 0.65,
    "alpha_0_base": 0.0,
    "alpha_stall_P_base": 20.0,
    "alpha_stall_N_base": -20.0,
    "Cd_0": 0.01,
    "deflection_limit": 45.0,
    "tau": 0.05,
}

ROCKET_DEFAULT: RocketConfig = RocketConfig(
    urdf_path="vehicles/rocket/rocket.urdf",
    control_hz=120,
    # fuselage drag body on link 0 (body_params)
    bodies=BoringBodiesConfig(
        bodies=[
            BoringBodySpec(
                link_id=0,
                drag_coefs=(1.16, 1.16, 2.0),
                normal_areas=(1.7649, 1.7649, 0.1075),
            )
        ]
    ),
    # four grid-fin finlets: links 0,1 are the x-axis fins (lift along +y),
    # links 2,3 are the y-axis fins (lift along +x); all point "forward" -z.
    finlets=[
        LiftingSurfaceSpec(
            link_id=0,
            lifting_unit=(0.0, 1.0, 0.0),
            forward_unit=(0.0, 0.0, -1.0),
            **_FINLET_PARAMS,
        ),
        LiftingSurfaceSpec(
            link_id=1,
            lifting_unit=(0.0, 1.0, 0.0),
            forward_unit=(0.0, 0.0, -1.0),
            **_FINLET_PARAMS,
        ),
        LiftingSurfaceSpec(
            link_id=2,
            lifting_unit=(1.0, 0.0, 0.0),
            forward_unit=(0.0, 0.0, -1.0),
            **_FINLET_PARAMS,
        ),
        LiftingSurfaceSpec(
            link_id=3,
            lifting_unit=(1.0, 0.0, 0.0),
            forward_unit=(0.0, 0.0, -1.0),
            **_FINLET_PARAMS,
        ),
    ],
    # 1.0's finlet_map, one (force_x, force_y, yaw) mixing row per finlet
    finlet_map=(
        (+0.0, +1.0, +1.0),  # pos_x fin
        (+0.0, +1.0, -1.0),  # neg_x fin
        (+1.0, +0.0, -1.0),  # pos_y fin
        (+1.0, +0.0, +1.0),  # neg_y fin
    ),
    # single throttleable, reignitable booster on link 1, tank on link 0
    boosters=BoostersConfig(
        boosters=[
            BoosterSpec(
                link_id=1,
                fueltank_id=0,
                tau=0.01,
                total_fuel_mass=410.9,
                max_fuel_rate=1.451,
                max_inertia=(1678.0, 1678.0, 7.01),
                min_thrust=2966.7,
                max_thrust=7607.0,
                thrust_unit=(0.0, 0.0, 1.0),
                reignitable=True,
                noise_ratio=0.01,
            )
        ]
    ),
    # two-axis booster gimbal, +-5 degrees on each orthogonal axis
    gimbal=GimbalsConfig(
        gimbals=[
            GimbalSpec(
                gimbal_unit_1=(1.0, 0.0, 0.0),
                gimbal_unit_2=(0.0, 1.0, 0.0),
                gimbal_tau=0.01,
                gimbal_range_degrees=(5.0, 5.0),
            )
        ]
    ),
    starting_fuel_ratio=0.05,
)
"""The 1:10 scale SpaceX rocket — 2.0 twin of 1.0's ``rocket``."""
