"""The thrust-vectored rocket: a Falcon 9 first stage at 1:10 length, config-driven.

This is the 2.0 port of 1.0's ``Rocket``. A rocket is a fuselage drag body,
four controllable grid-fin lifting surfaces (the *finlets*), a single
throttleable, reignitable :class:`~PyFlyt.core.components.boosters.Boosters`
unit, and a two-axis :class:`~PyFlyt.core.components.gimbals.Gimbals` that
thrust-vectors the booster.

The gimbal is a *modulator*: it applies no forces of its own. Each physics
step the drone asks it for a rotation matrix via ``compute_rotation`` and feeds
that into ``Boosters.physics_update`` so the thrust axis is vectored.

:data:`~PyFlyt.core.vehicles.presets.ROCKET_DEFAULT` reproduces 1.0's
``drone_type="rocket"``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import model_validator

from PyFlyt.base.types import FloatArray, FrozenSequence, NonNegativeFloat
from PyFlyt.core.components.boosters import Boosters, BoostersConfig
from PyFlyt.core.components.boring_bodies import BoringBodies, BoringBodiesConfig
from PyFlyt.core.components.gimbals import Gimbals, GimbalsConfig
from PyFlyt.core.components.lifting_surfaces import (
    LiftingSurfaces,
    LiftingSurfacesConfig,
)
from PyFlyt.core.vehicles.base import AviaryContext, DroneConfig, DroneInstance


class RocketConfig(DroneConfig):
    """A thrust-vectored rocket described entirely by data.

    Mirrors the structure of 1.0's ``Rocket``: a fuselage drag body, four
    grid-fin lifting surfaces mixed by a fixed command matrix, one throttleable
    booster, and a two-axis booster gimbal.

    Attributes:
        bodies (BoringBodiesConfig): the fuselage drag body.
        finlets (LiftingSurfacesConfig): the four controllable finlets, in
            the order the finlet mixing matrix's rows address them.
        finlet_map (FrozenSequence[tuple[float, float, float]]): 1.0's ``finlet_map``
            — one ``(force_x, force_y, yaw)`` mixing row per finlet, mapping the
            three finlet setpoint channels to per-finlet actuation.
        boosters (BoostersConfig): the throttleable, reignitable booster.
        gimbal (GimbalsConfig): the two-axis booster gimbal (a modulator).
        starting_fuel_ratio (NonNegativeFloat): fraction of full fuel the
            booster is reset to; 1.0's default is ``0.05``.
    """

    bodies: BoringBodiesConfig
    finlets: LiftingSurfacesConfig
    finlet_map: FrozenSequence[tuple[float, float, float]]
    boosters: BoostersConfig
    gimbal: GimbalsConfig
    starting_fuel_ratio: NonNegativeFloat = 0.05

    @model_validator(mode="after")
    def _check_actuator_counts(self) -> RocketConfig:
        """Requires the fixed actuator layout the 8-element command assumes.

        The command vector is ``[finlet0..3, ignition, throttle, gimbal1,
        gimbal2]``: four finlets (one ``finlet_map`` row each), one booster and
        one gimbal.

        Returns:
            RocketConfig: the validated config.

        Raises:
            ValueError: if there are not exactly four finlets, the
                ``finlet_map`` does not have one row per finlet, or there is not
                exactly one booster and one gimbal.
        """
        n_finlets = len(self.finlets.surfaces)
        if n_finlets != 4:
            raise ValueError(f"`finlets` must hold exactly 4 finlets, got {n_finlets}.")
        if len(self.finlet_map) != n_finlets:
            raise ValueError(
                f"`finlet_map` must have one row per finlet ({n_finlets}), got "
                f"{len(self.finlet_map)}."
            )
        if len(self.boosters.boosters) != 1:
            raise ValueError(
                "`boosters` must hold exactly 1 booster, got "
                f"{len(self.boosters.boosters)}."
            )
        if len(self.gimbal.gimbals) != 1:
            raise ValueError(
                f"`gimbal` must hold exactly 1 gimbal, got {len(self.gimbal.gimbals)}."
            )
        return self

    def builtin_modes(self) -> Sequence[int]:
        """The flight modes this vehicle implements itself.

        Returns:
            Sequence[int]: mode 0 only.
        """
        return (0,)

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
        self.finlets: LiftingSurfaces = config.finlets.instantiate(self.drone_ctx)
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
        for its 7-channel setpoint); any other mode must be the mode
        of a configured mode controller.

        Args:
            mode (int): flight mode.
        """
        self._select_mode(mode)

    def update_control(self, physics_step: int) -> None:
        """Runs through the controllers.

        In mode 0 the first three setpoint channels are mixed through
        ``finlet_map`` (clamped to ``[-1, 1]``) and prepended to the pass-through
        booster channels to form the 8-element ``cmd``. Any other mode
        delegates to its mode controller, whose output *is* the 8-element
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

        # any other mode belongs to a mode controller, whose output is the
        # raw (8,) cmd
        _, cmd = self._cascade_mode_controller()
        assert cmd.shape == (8,), (
            f"mode controller outputting wrong shape, expected (8,) but got "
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

    def _component_state_update(self, rotation: FloatArray) -> None:
        """Feeds the current rotation to the drag body and finlets.

        Mirrors 1.0's ``update_state``: only the fuselage and the finlets need
        the simulation's rotation; the booster and gimbal do not.

        Args:
            rotation (FloatArray): (3, 3) world-to-local rotation matrix.
        """
        self.bodies.state_update(rotation)
        self.finlets.state_update(rotation)
