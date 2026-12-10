"""An array of fueled boosters attached to arbitrary drone links."""

from __future__ import annotations

import numpy as np
from pydantic import Field, model_validator

from PyFlyt.base import FrozenModel
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    NonNegativeFloat,
    PositiveFloat,
    StrictBool,
    StrictInt,
    UnitVec3,
    Vec3,
)
from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
)


class BoosterSpec(FrozenModel):
    """Physical description of a single fueled booster.

    A fueled booster is a propulsion unit that produces no meaningful torque
    around its thrust axis and has limited throttleability. It depends on a
    fuel source that depletes with usage, changing the mass and inertia
    properties of the drone. Some boosters, typically of the solid-fuel
    variety, cannot be extinguished and reignited, a property called
    reignitability.

    Attributes:
        link_id (StrictInt): URDF link ID where this booster's thrust is applied.
        fueltank_id (None | StrictInt): URDF link ID of the fuel tank whose mass and
            inertia deplete with usage; ``None`` for a booster with no tank.
        tau (PositiveFloat): first-order ramp time constant, seconds; must be
            nonzero (``tau = physics_period`` is equivalent to instantaneous).
        total_fuel_mass (float): fuel mass of the tank at maximum fuel load.
        max_fuel_rate (float): maximum fuel burn rate at full throttle.
        max_inertia (Vec3): diagonal elements of the fuel tank's moment of
            inertia matrix at full fuel load.
        min_thrust (float): thrust output at the minimum duty cycle that is
            NOT off; must not exceed ``max_thrust``.
        max_thrust (float): maximum thrust output at full throttle.
        thrust_unit (UnitVec3): unit vector along which thrust acts, in the
            booster link frame.
        reignitable (StrictBool): whether the booster can be extinguished and
            then reignited.
        noise_ratio (NonNegativeFloat): ratio of noise fluctuation in throttle.
    """

    link_id: StrictInt
    fueltank_id: None | StrictInt
    tau: PositiveFloat
    total_fuel_mass: float
    max_fuel_rate: float
    max_inertia: Vec3
    min_thrust: float
    max_thrust: float
    thrust_unit: UnitVec3 = (0.0, 0.0, 1.0)
    reignitable: StrictBool
    noise_ratio: NonNegativeFloat = 0.0

    @model_validator(mode="after")
    def _check_thrusts_and_masses(self) -> BoosterSpec:
        """Enforces thrust ordering and nonnegative physical quantities.

        PyFlyt 1.0 assumed these invariants implicitly; 2.0 makes them explicit
        construction-time errors.

        Returns:
            BoosterSpec: the validated spec.

        Raises:
            ValueError: if ``min_thrust > max_thrust`` or any physical quantity
                that must be nonnegative is negative.
        """
        if self.min_thrust > self.max_thrust:
            raise ValueError(
                f"`min_thrust` ({self.min_thrust}) must not exceed "
                f"`max_thrust` ({self.max_thrust})."
            )
        for name, value in (
            ("total_fuel_mass", self.total_fuel_mass),
            ("max_fuel_rate", self.max_fuel_rate),
            ("min_thrust", self.min_thrust),
            ("max_thrust", self.max_thrust),
        ):
            if value < 0.0:
                raise ValueError(f"`{name}` must be nonnegative, got {value}.")
        if any(inertia < 0.0 for inertia in self.max_inertia):
            raise ValueError(
                f"`max_inertia` entries must be nonnegative, got {self.max_inertia}."
            )
        return self


class BoostersConfig(ComponentConfig):
    """Config for an array of fueled boosters.

    Attributes:
        boosters (FrozenSequence[BoosterSpec]): one spec per booster; order defines the
            command (ignition, pwm) ordering.
    """

    boosters: FrozenSequence[BoosterSpec] = Field(min_length=1)

    def instantiate(self, ctx: DroneContext) -> Boosters:
        """Instantiates the vectorized booster array.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            Boosters: the live component.
        """
        return Boosters(self, ctx)


class Boosters(ComponentInstance):
    """Simulates a vectorized array of fueled boosters.

    Each booster ramps its throttle through a first-order ODE with time
    constant ``tau``, optionally perturbed by multiplicative noise. Throttle is
    bounded below by a minimum duty cycle when ignited and gated on remaining
    fuel; fuel depletion linearly scales the attached tank's mass and inertia.
    """

    def __init__(self, config: BoostersConfig, ctx: DroneContext) -> None:
        """Stacks the booster specs into vectorized arrays.

        Args:
            config (BoostersConfig): the config describing this booster array.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        super().__init__(config, ctx)
        boosters = config.boosters

        # store IDs
        self.num_boosters = len(boosters)
        self.booster_ids = [b.link_id for b in boosters]
        self.fueltank_ids = [b.fueltank_id for b in boosters]

        # constants, stacked once
        self.tau = np.array([b.tau for b in boosters])
        self.total_fuel_mass = np.array([b.total_fuel_mass for b in boosters])
        self.max_fuel_rate = np.array([b.max_fuel_rate for b in boosters])
        self.max_inertia = np.array([b.max_inertia for b in boosters])
        self.max_thrust = np.array([b.max_thrust for b in boosters])
        # trailing axis eases broadcasting against `(n, 3, 3)` rotations
        self.thrust_unit = np.array([b.thrust_unit for b in boosters])[..., None]
        self.reignitable = np.array([b.reignitable for b in boosters], dtype=bool)
        self.min_thrust = np.array([b.min_thrust for b in boosters])
        self.ratio_min_throttle = self.min_thrust / self.max_thrust
        self.ratio_throttleable = 1.0 - self.ratio_min_throttle
        self.ratio_fuel_rate = self.max_fuel_rate / self.total_fuel_mass
        self.noise_ratio = np.array([b.noise_ratio for b in boosters])

    def reset(self, starting_fuel_ratio: float | FloatArray = 1.0) -> None:
        """Reset the boosters.

        Args:
            starting_fuel_ratio (float | FloatArray): ratio amount of fuel that
                the booster is reset to.
        """
        # deal with everything in percents
        self.ratio_fuel_remaining = (
            np.ones((self.num_boosters,), dtype=np.float64) * starting_fuel_ratio
        )
        self.throttle = np.zeros((self.num_boosters,), dtype=np.float64)
        self.ignition_state = np.zeros((self.num_boosters,), dtype=bool)

    def get_states(self) -> FloatArray:
        """Gets the current state of the components.

        Returns a (a0, a1, ..., an, b0, b1, ... bn, c0, c1, ... cn) array where:
        - (a0, a1, ..., an) represent the ignition state
        - (b0, b1, ..., bn) represent the remaining fuel ratio
        - (c0, c1, ..., cn) represent the current throttle state

        Returns:
            FloatArray: A (3 * num_boosters, ) array
        """
        return np.concatenate(
            [
                self.ignition_state.astype(np.float64).flatten(),  # [n]
                self.ratio_fuel_remaining.flatten(),  # [n]
                self.throttle.flatten(),  # [n]
            ]
        )

    def physics_update(
        self, ignition: FloatArray, pwm: FloatArray, rotation: None | FloatArray = None
    ) -> None:
        """Converts booster settings into forces and fuel-tank inertia changes.

        Args:
            ignition (FloatArray): (num_boosters,) array of booleans for engine
                on or off.
            pwm (FloatArray): (num_boosters,) array of floats between [0, 1] for
                min or max thrust.
            rotation (FloatArray): (num_boosters, 3, 3) rotation matrices to
                rotate each booster's thrust axis around, this is readily
                obtained from the `gimbals` component.
        """
        assert np.all(ignition >= 0.0) and np.all(ignition <= 1.0), (
            f"{ignition=} has values out of bounds of 0.0 and 1.0."
        )
        assert np.all(pwm >= 0.0) and np.all(pwm <= 1.0), (
            f"{pwm=} has values out of bounds of 0.0 and 1.0."
        )
        if rotation is not None:
            assert rotation.shape == (
                self.num_boosters,
                3,
                3,
            ), (
                f"`rotation` should be of shape (num_boosters, 3, 3), got {rotation.shape}"
            )

        # compute thrust mass inertia
        (thrust, mass, inertia) = self._compute_thrust_mass_inertia(ignition, pwm)

        # handle rotation
        thrust_unit = (
            self.thrust_unit if rotation is None else rotation @ self.thrust_unit
        )

        # final thrust vector is unit vector * scalar, per booster
        thrust_vector = (thrust_unit * thrust[:, None, None]).reshape((-1, 3))

        # apply the forces and fueltanks
        for i in range(self.num_boosters):
            self.ctx.p.applyExternalForce(
                self.ctx.uav_id,
                self.booster_ids[i],
                thrust_vector[i],
                [0.0, 0.0, 0.0],
                self.ctx.p.LINK_FRAME,
            )

            # no need to update inertia if no fueltank
            fueltank_id = self.fueltank_ids[i]
            if fueltank_id is None:
                continue

            self.ctx.p.changeDynamics(
                self.ctx.uav_id,
                fueltank_id,
                mass=mass[i],
                localInertiaDiagonal=inertia[i],
            )

    def _compute_thrust_mass_inertia(
        self, ignition: FloatArray, pwm: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Advances the ignition/throttle/fuel state and derives physical outputs.

        Args:
            ignition (FloatArray): (num_boosters,) array of booleans for engine
                on or off.
            pwm (FloatArray): (num_boosters,) array of floats between [0, 1] for
                min or max thrust.

        Returns:
            tuple[FloatArray, FloatArray, FloatArray]: the thrust magnitudes,
                fuel-tank masses, and fuel-tank inertia diagonals.
        """
        # if not reignitable, logical or ignition_state with ignition
        # otherwise, just follow ignition
        self.ignition_state = (~self.reignitable & self.ignition_state) | (
            ignition > 0.5
        )

        # target throttle depends on ignition status and pwm
        target_throttle = self.ignition_state * (
            pwm * self.ratio_throttleable + self.ratio_min_throttle
        )

        # model the booster using first order ODE, y' = T/tau * (setpoint - y)
        self.throttle += (self.ctx.physics_period / self.tau) * (
            target_throttle - self.throttle
        )

        # noise in the booster: per-element zero-mean Gaussian, scaled by throttle
        self.throttle += (
            self.ctx.np_random.normal(size=self.throttle.shape)
            * self.throttle
            * self.noise_ratio
        )

        # if no fuel, hard cutoff
        self.throttle *= self.ratio_fuel_remaining > 0.0

        # compute fuel remaining, clip if less than 0
        self.ratio_fuel_remaining -= (
            self.throttle * self.ratio_fuel_rate * self.ctx.physics_period
        )
        self.ratio_fuel_remaining = np.clip(self.ratio_fuel_remaining, 0.0, 1.0)

        # compute mass properties based on remaining fuel
        mass = self.ratio_fuel_remaining * self.total_fuel_mass
        inertia = self.ratio_fuel_remaining[:, None] * self.max_inertia

        # compute thrust
        thrust = self.throttle * self.max_thrust

        return thrust, mass, inertia
