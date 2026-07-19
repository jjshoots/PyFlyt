"""An array of servo-actuated gimbals for thrust vectoring."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field, PositiveFloat, model_validator

from PyFlyt.base import UnitVec3, Vec2
from PyFlyt.core.components.base import (
    ComponentConfig,
    ComponentInstance,
    DroneContext,
)
from PyFlyt.core.utils.compile_helpers import jitter


class GimbalSpec(BaseModel):
    """Physical description of a single servo-actuated gimbal.

    Each gimbal rotates about two axes. Unlike PyFlyt 1.0, which only *warned*
    when the two axes were not orthogonal, 2.0 requires orthogonality and
    raises at construction time (see :meth:`_validate_orthogonal`).

    Attributes:
        gimbal_unit_1 (UnitVec3): first unit vector the gimbal rotates around.
        gimbal_unit_2 (UnitVec3): second unit vector the gimbal rotates around;
            must be orthogonal to ``gimbal_unit_1``.
        gimbal_tau (PositiveFloat): gimbal actuation time constant, seconds;
            must be nonzero.
        gimbal_range_degrees (Vec2): actuation range in degrees for each axis;
            both entries must be nonnegative.
    """

    gimbal_unit_1: UnitVec3
    gimbal_unit_2: UnitVec3
    gimbal_tau: PositiveFloat
    gimbal_range_degrees: Vec2

    @model_validator(mode="after")
    def _validate_orthogonal(self) -> GimbalSpec:
        """Enforces axis orthogonality and a nonnegative actuation range.

        PyFlyt 1.0 only emitted a warning for non-orthogonal axes; 2.0 tightens
        this to a hard error, evaluated after :data:`UnitVec3` normalization.

        Returns:
            GimbalSpec: the validated spec.

        Raises:
            ValueError: if the gimbal axes are not orthogonal or if either
                actuation range entry is negative.
        """
        dot = (
            self.gimbal_unit_1[0] * self.gimbal_unit_2[0]
            + self.gimbal_unit_1[1] * self.gimbal_unit_2[1]
            + self.gimbal_unit_1[2] * self.gimbal_unit_2[2]
        )
        if abs(dot) > 1e-6:
            raise ValueError(
                f"`gimbal_unit_1` ({self.gimbal_unit_1}) and `gimbal_unit_2` "
                f"({self.gimbal_unit_2}) must be orthogonal, got dot product {dot}."
            )
        if any(angle < 0.0 for angle in self.gimbal_range_degrees):
            raise ValueError(
                "`gimbal_range_degrees` entries must be nonnegative, got "
                f"{self.gimbal_range_degrees}."
            )
        return self


class GimbalsConfig(ComponentConfig):
    """Config for an array of servo-actuated gimbals.

    Attributes:
        gimbals (list[GimbalSpec]): one spec per gimbal; order defines the
            command ordering.
    """

    gimbals: list[GimbalSpec] = Field(min_length=1)

    def instantiate(self, ctx: DroneContext) -> Gimbals:
        """Instantiates the vectorized gimbal array.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            Gimbals: the live component.
        """
        return Gimbals(self, ctx)


class Gimbals(ComponentInstance):
    """Simulates a vectorized array of servo-actuated gimbals.

    Each gimbal ramps its two-axis state through a first-order ODE with time
    constant ``gimbal_tau`` and produces a rotation matrix composed of two
    axis-angle rotations, suitable for rotating a booster or motor thrust axis.
    """

    def __init__(self, config: GimbalsConfig, ctx: DroneContext) -> None:
        """Stacks the gimbal specs and precomputes rotation generators.

        Args:
            config (GimbalsConfig): the config describing this gimbal array.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        super().__init__(config, ctx)
        gimbals = config.gimbals

        self.num_gimbals = len(gimbals)
        gimbal_unit_1 = np.array([g.gimbal_unit_1 for g in gimbals])
        gimbal_unit_2 = np.array([g.gimbal_unit_2 for g in gimbals])

        # constants
        self.gimbal_tau = np.array([g.gimbal_tau for g in gimbals])
        self.gimbal_range_radians = np.deg2rad(
            np.array([g.gimbal_range_degrees for g in gimbals])
        )

        # runtime variables
        # rotation matrices using
        # https://math.stackexchange.com/questions/142821/matrix-for-rotation-around-a-vector
        self.w1 = np.zeros((self.num_gimbals, 3, 3))
        self.w1[:, 2, 1] = gimbal_unit_1[:, 0]
        self.w1[:, 1, 2] = -gimbal_unit_1[:, 0]
        self.w1[:, 0, 2] = gimbal_unit_1[:, 1]
        self.w1[:, 2, 0] = -gimbal_unit_1[:, 1]
        self.w1[:, 1, 0] = gimbal_unit_1[:, 2]
        self.w1[:, 0, 1] = -gimbal_unit_1[:, 2]
        self.w1_squared = self.w1 @ self.w1

        self.w2 = np.zeros((self.num_gimbals, 3, 3))
        self.w2[:, 2, 1] = gimbal_unit_2[:, 0]
        self.w2[:, 1, 2] = -gimbal_unit_2[:, 0]
        self.w2[:, 0, 2] = gimbal_unit_2[:, 1]
        self.w2[:, 2, 0] = -gimbal_unit_2[:, 1]
        self.w2[:, 1, 0] = gimbal_unit_2[:, 2]
        self.w2[:, 0, 1] = -gimbal_unit_2[:, 2]
        self.w2_squared = self.w2 @ self.w2

    def reset(self) -> None:
        """Reset the gimbals."""
        self.gimbal_state = np.zeros((self.num_gimbals, 2), dtype=np.float64)
        self.rotation1 = np.array([np.eye(3)] * self.num_gimbals, dtype=np.float64)
        self.rotation2 = np.array([np.eye(3)] * self.num_gimbals, dtype=np.float64)

    def get_states(self) -> np.ndarray:
        """Gets the current state of the components.

        Returns:
            np.ndarray: a (2 * num_gimbals, ) array where every pair of values
                represents the current state of the gimbal.
        """
        return np.concatenate(
            [
                self.gimbal_state.flatten(),  # [n, 2]
            ]
        )

    def physics_update(self) -> None:
        """Gimbals are modulators and apply no forces themselves.

        A gimbal's output is the rotation matrices from
        :meth:`compute_rotation`, which the owning drone feeds into the
        consuming component's ``physics_update`` (e.g. boosters or motors).

        Raises:
            NotImplementedError: always; call :meth:`compute_rotation` and
                pass its result to the consuming component instead.
        """
        raise NotImplementedError(
            "Gimbals is a modulator: it applies no forces. Call "
            "`compute_rotation` and pass the result to the consuming "
            "component's `physics_update` (e.g. Boosters or Motors)."
        )

    def compute_rotation(self, gimbal_command: np.ndarray) -> np.ndarray:
        """Returns a rotation vector after the gimbal rotation.

        Args:
            gimbal_command (np.ndarray): (num_gimbals, 2) array of floats
                between [-1, 1].

        Returns:
            np.ndarray: (num_gimbals, 3, 3) rotation matrices for all gimbals.
        """
        assert np.all(gimbal_command >= -1.0) and np.all(gimbal_command <= 1.0), (
            f"`{gimbal_command=} has values out of bounds of -1.0 and 1.0.`"
        )

        # model the gimbal using first order ODE, y' = T/tau * (setpoint - y)
        self.gimbal_state += (self.ctx.physics_period / self.gimbal_tau) * (
            gimbal_command - self.gimbal_state
        )

        # compute gimbal euler angles
        gimbal_angles = self.gimbal_state * self.gimbal_range_radians
        gimbal_angles = gimbal_angles.reshape(*gimbal_angles.shape, 1, 1)

        # compute gimbal rotation matrix
        (rotation1, rotation2) = self._jitted_compute_rotation(
            gimbal_angles,
            self.w1,
            self.w2,
            self.w1_squared,
            self.w2_squared,
        )
        return rotation1 @ rotation2

    @staticmethod
    @jitter
    def _jitted_compute_rotation(
        gimbal_angles: np.ndarray,
        w1: np.ndarray,
        w2: np.ndarray,
        w1_squared: np.ndarray,
        w2_squared: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the rotation matrix given the gimbal action values.

        Args:
            gimbal_angles (np.ndarray): gimbal_angles
            w1 (np.ndarray): w1 from self
            w2 (np.ndarray): w2 from self
            w1_squared (np.ndarray): w1_squared from self
            w2_squared (np.ndarray): w2_squared from self

        Returns:
            tuple[np.ndarray, np.ndarray]: the two per-axis rotation matrices.
        """
        # precompute some things
        sin_angles = np.sin(gimbal_angles)
        sin_half_angles = np.sin(gimbal_angles / 2.0)

        # start calculating rotation matrices
        # https://math.stackexchange.com/questions/142821/matrix-for-rotation-around-a-vector
        rotation1 = (
            np.eye(3)
            + sin_angles[:, 0, ...] * w1
            + 2 * (sin_half_angles[:, 0, ...] ** 2) * w1_squared
        )
        rotation2 = (
            np.eye(3)
            + sin_angles[:, 1, ...] * w2
            + 2 * (sin_half_angles[:, 1, ...] ** 2) * w2_squared
        )

        return rotation1, rotation2
