"""A brand-new vehicle defined entirely in the PyFlyt 2.0 config-instance style.

This is the 2.0 port of ``rocket_brick.py`` (a ``DroneClass`` subclass wired up
by hand and registered through the 1.0 ``Aviary``'s ``drone_type_mappings``).
The whole point of this example is to show that a *user* can define a completely
new vehicle type without touching PyFlyt's internals and without any central
registration: defining :class:`RocketBrickConfig` is enough for the config to
auto-register its ``"rocket_brick"`` variant (via ``__init_subclass__``) and to
drop straight into an :class:`~PyFlyt.core.simulation.AviaryConfig`'s ``drones``
list.

The vehicle itself is a UK brick with a single booster bolted to it. With enough
thrust, you can make a brick fly. It composes two off-the-shelf 2.0 components:

- a :class:`~PyFlyt.core.components.boring_bodies.BoringBodies` for the brick,
  which only ever feels aerodynamic drag; and
- a single :class:`~PyFlyt.core.components.boosters.Boosters` unit whose thrust
  points along the brick's local ``+y`` axis (verbatim from the 1.0 brick).

Only mode 0 exists: the setpoint is ``[ignition, throttle]`` and passes straight
through to the actuator command. :data:`ROCKET_BRICK` bakes the old
``rocket_brick/rocket_brick.yaml`` verbatim, and points ``urdf_path`` at the
*absolute* path of the existing ``rocket_brick/rocket_brick.urdf`` — which is how
an out-of-tree custom UAV supplies its own model, since
:meth:`~PyFlyt.core.vehicles.base.DroneConfig.resolved_urdf_path` returns
absolute paths unchanged.
"""

from __future__ import annotations

import os

import numpy as np

from PyFlyt.core.components.boosters import Boosters, BoostersConfig, BoosterSpec
from PyFlyt.core.components.boring_bodies import (
    BoringBodies,
    BoringBodiesConfig,
    BoringBodySpec,
)
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance


class RocketBrickConfig(DroneConfig):
    """A flying brick described entirely by data.

    Subclassing :class:`~PyFlyt.core.vehicles.base.DroneConfig` is all it takes
    to define a new vehicle family member: the variant string ``"rocket_brick"``
    is auto-derived from the class name and registered in
    ``DroneConfig.__registry__`` on import, so no central edit or
    ``drone_type_mappings`` is ever needed.

    Attributes:
        body (BoringBodiesConfig): the brick itself, a plain drag body.
        booster (BoostersConfig): the single booster strapped to the brick.
        starting_fuel_ratio (float): fraction of full fuel the booster is reset
            to; the 1.0 brick reset its booster to full, so the default is 1.0.
    """

    body: BoringBodiesConfig
    booster: BoostersConfig
    starting_fuel_ratio: float = 1.0

    def instantiate(self, ctx: AviaryContext) -> RocketBrick:
        """Instantiates the live flying brick.

        Args:
            ctx (AviaryContext): runtime handles from the aviary.

        Returns:
            RocketBrick: the live vehicle.
        """
        return RocketBrick(self, ctx)


class RocketBrick(DroneInstance):
    """A live flying brick: a drag body with one throttleable booster.

    The vehicle has exactly one flight mode, 0, whose setpoint has 2 channels:

    - ``[0]`` booster ignition, in ``[0, 1]``
    - ``[1]`` booster throttle, in ``[0, 1]``

    In mode 0 the setpoint passes straight through to the actuator command
    ``cmd = [ignition, throttle]``, exactly as in the 1.0 brick. The base class
    handles URDF loading, state estimation, uniform component reset, aux-state
    assembly, and the custom-controller escape hatch; all this subclass supplies
    is how the two components are wired together.
    """

    def __init__(self, config: RocketBrickConfig, ctx: AviaryContext) -> None:
        """Instantiates the brick body and the booster.

        Args:
            config (RocketBrickConfig): the config describing this vehicle.
            ctx (AviaryContext): runtime handles from the aviary.
        """
        super().__init__(config, ctx)
        self.config: RocketBrickConfig = config

        self.body: BoringBodies = config.body.instantiate(self.drone_ctx)
        self.booster: Boosters = config.booster.instantiate(self.drone_ctx)

        # aux-state order matches 1.0's update_state: the brick contributes no
        # aux state (an empty array), so it leads, followed by the booster.
        self.components.append(self.body)
        self.components.append(self.booster)

        self.setpoint = np.zeros(2)
        self.cmd = np.zeros(2)

    def _reset_hook(self) -> None:
        """Sets mode 0, zeros the setpoint/command, and refuels the booster.

        The base ``reset`` already reset every component uniformly (refuelling
        the booster to full); this re-resets the booster to the configured
        ``starting_fuel_ratio``, mirroring 1.0's ``RocketBrick.reset``.
        """
        self.set_mode(0)
        self.setpoint = np.zeros(2)
        self.cmd = np.zeros(2)
        self.booster.reset(starting_fuel_ratio=self.config.starting_fuel_ratio)

    def set_mode(self, mode: int) -> None:
        """Sets the current flight mode of the vehicle.

        The brick has exactly one built-in mode, 0 (see the class docstring for
        its 2-channel setpoint); any other mode must be a registered custom
        controller.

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

        In mode 0 the 2-element setpoint passes straight through to ``cmd``. Any
        other (registered) mode delegates to its custom controller, whose (2,)
        output *is* the ``cmd`` directly, mirroring 1.0.

        Args:
            physics_step (int): the current physics step.
        """
        # skip control if we don't have enough physics steps
        if physics_step % self.physics_control_ratio != 0:
            return

        # the default mode: the setpoint is the command
        if self.mode == 0:
            self.cmd = self.setpoint
            return

        # otherwise, check that we have a custom controller
        if self.mode not in self.registered_controllers:
            raise ValueError(
                f"Don't have other modes aside from 0, received {self.mode}."
            )

        # custom controllers run if any; their output is the raw (2,) cmd
        cmd = self.instanced_controllers[self.mode].step(self.state, self.setpoint)
        assert cmd.shape == (2,), (
            f"custom controller outputting wrong shape, expected (2,) but got "
            f"{cmd.shape}."
        )
        self.cmd = cmd

    def update_physics(self) -> None:
        """Updates the physics of the vehicle.

        Applies the brick's drag, then feeds ``cmd = [ignition, throttle]`` to
        the booster's thrust update.
        """
        self.body.physics_update()
        self.booster.physics_update(self.cmd[[0]], self.cmd[[1]])

    def _component_state_update(self, rotation: np.ndarray) -> None:
        """Feeds the current rotation to the brick drag body.

        Mirrors 1.0's ``update_state``: only the brick needs the simulation's
        rotation to express its velocity in the local frame; the booster does
        not.

        Args:
            rotation (np.ndarray): (3, 3) world-to-local rotation matrix.
        """
        self.body.state_update(rotation)


# the URDF lives next to this file, in rocket_brick/rocket_brick.urdf; because a
# custom UAV lives out of PyFlyt's bundled models/ tree, we hand DroneConfig an
# ABSOLUTE path — resolved_urdf_path() returns absolute paths unchanged.
_URDF_PATH: str = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "rocket_brick",
    "rocket_brick.urdf",
)

ROCKET_BRICK: RocketBrickConfig = RocketBrickConfig(
    urdf_path=_URDF_PATH,
    control_hz=120,
    # the brick body on link 0 (brick_params from rocket_brick.yaml)
    body=BoringBodiesConfig(
        bodies=[
            BoringBodySpec(
                link_id=0,
                drag_coefs=(2.0, 2.0, 2.0),
                normal_areas=(1.0, 1.0, 1.0),
            )
        ]
    ),
    # the single non-reignitable booster on link 1, tank on link 0, thrusting
    # along the brick's local +y axis (booster_params from rocket_brick.yaml)
    booster=BoostersConfig(
        boosters=[
            BoosterSpec(
                link_id=1,
                fueltank_id=0,
                tau=0.01,
                total_fuel_mass=1.0,
                max_fuel_rate=1.0,
                max_inertia=(0.01, 0.01, 0.01),
                min_thrust=100.0,
                max_thrust=100.0,
                thrust_unit=(0.0, 1.0, 0.0),
                reignitable=False,
                noise_ratio=0.01,
            )
        ]
    ),
    starting_fuel_ratio=1.0,
)
"""The flying brick — 2.0 twin of the 1.0 ``rocket_brick`` custom UAV."""
