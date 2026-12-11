"""Base PyFlyt Environment for the Rocket model using the Gymnasium API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeVar

import numpy as np
from gymnasium import spaces
from pydantic import Field

from PyFlyt.base import Randomizer
from PyFlyt.base.types import (
    FloatArray,
    FrozenSequence,
    PositiveFloat,
    StrictBool,
    Vec3,
)
from PyFlyt.core.vehicles import RocketConfig
from PyFlyt.core.vehicles.presets import ROCKET_DEFAULT
from PyFlyt.env_base.env_config import EnvConfig, RenderMode
from PyFlyt.env_base.env_payloads import EnvInfo, ResetOptions, parse_reset_options
from PyFlyt.gymnasium_envs.base_env import ObsT, PyFlytBaseEnv


class RocketEnvConfig(EnvConfig[RocketConfig]):
    """What every Rocket env is built from.

    Attributes:
        vehicle_pool (FrozenSequence[RocketConfig | Randomizer[RocketConfig]]):
            the vehicles to fly, one per episode; defaults to the rocket
            (`ROCKET_DEFAULT`, a Falcon 9 first stage at 1:10 length) alone.
        start_pos (Vec3): spawn position of the vehicle.
        ceiling (PositiveFloat): the absolute ceiling of the flying area.
        max_displacement (PositiveFloat): the maximum horizontal distance the
            rocket can go.
        max_duration_seconds (PositiveFloat): maximum simulation time of the
            environment.
    """

    vehicle_pool: FrozenSequence[RocketConfig | Randomizer[RocketConfig]] = Field(
        default=(ROCKET_DEFAULT,), min_length=1, validate_default=True
    )
    start_pos: Vec3 = (0.0, 0.0, 10.0)
    ceiling: PositiveFloat = np.inf
    max_displacement: PositiveFloat = np.inf
    max_duration_seconds: PositiveFloat = 60.0


class RocketEnvInfo(EnvInfo):
    """Info of the Rocket envs.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): the task was completed.
        fatal_collision (StrictBool): the vehicle hit something it must not
            touch, or touched down too hard.
    """

    fatal_collision: StrictBool = False


class RocketResetOptions(ResetOptions):
    """The options a Rocket env's ``reset`` accepts.

    Attributes:
        randomize_drop (StrictBool): spawn at a random position near the
            ceiling with a random tilt, instead of at the configured pose.
        accelerate_drop (StrictBool): start with a downward velocity of
            100 m/s, instead of at rest.
    """

    randomize_drop: StrictBool = False
    accelerate_drop: StrictBool = False


RocketConfigT = TypeVar("RocketConfigT", bound=RocketEnvConfig)
RocketInfoT = TypeVar("RocketInfoT", bound=RocketEnvInfo)


class RocketBaseEnv(PyFlytBaseEnv[ObsT, RocketConfigT, RocketInfoT]):
    """Base PyFlyt Environment for the Rocket model using the Gymnasium API."""

    step_reward = 0.0

    default_reset_options = RocketResetOptions()
    """The options of a ``reset`` that is given none (``options=None``)."""

    def __init__(
        self,
        config: RocketConfigT,
        render_mode: None | RenderMode,
        info_type: type[RocketInfoT],
    ) -> None:
        """Builds the Rocket action space.

        Args:
            config (RocketConfigT): the config describing this env.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
            info_type (type[RocketInfoT]): the info model this env reports.
        """
        # force_x, force_y, roll, ignition, throttle, booster_gimbal_1, booster_gimbal_2
        high = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        low = np.array([-1.0, -1.0, -1.0, 0.0, 0.0, -1.0, -1.0])

        super().__init__(
            config=config,
            render_mode=render_mode,
            info_type=info_type,
            action_space=spaces.Box(low=low, high=high, dtype=np.float64),
            auxiliary_dim=9,
            flight_mode=0,
        )

        # per-episode state, created in `reset`
        self.reset_options: RocketResetOptions = self.default_reset_options
        self.throttle_state: float = 0.0
        self.ignition_state: float = 0.0
        self.previous_throttle_state: float = 0.0
        self.previous_ignition_state: float = 0.0

        # for rendering
        self.previous_render_ignition_state: float = 0.0
        self.ignition_color: FloatArray = np.array([1.0, 0.3, 0.3, 0.8])

    def parse_reset_options(self, options: None | Mapping[str, object]) -> None:
        """Parses the options given to ``reset`` and resets the tracked values.

        Args:
            options (None | Mapping[str, object]): `randomize_drop` and
                `accelerate_drop`, see :class:`RocketResetOptions`; ``None``
                selects the env's `default_reset_options`.
        """
        parsed = parse_reset_options(RocketResetOptions, options)
        self.reset_options = (
            parsed if parsed is not None else self.default_reset_options
        )

        # some tracking variables
        self.throttle_state = 0.0
        self.ignition_state = 0.0
        self.previous_throttle_state = 0.0
        self.previous_ignition_state = 0.0
        self.previous_render_ignition_state = 0.0

    def spawn_pose(self) -> tuple[Vec3, Vec3]:
        """Where the vehicle spawns this episode.

        Returns:
            tuple[Vec3, Vec3]: the configured pose, or with `randomize_drop`
                a random position near the ceiling and a random tilt that is
                kind of upright.
        """
        if not self.reset_options.randomize_drop:
            return super().spawn_pose()

        spawn_range = self.config.max_displacement * 0.1
        start_xy = self.np_random.uniform(-spawn_range, spawn_range, size=(2,))
        start_z = self.np_random.uniform(
            self.config.ceiling * 0.8, self.config.ceiling * 0.9
        )
        start_orn = self.np_random.uniform(-0.3, 0.3, size=(3,))
        return (
            (float(start_xy[0]), float(start_xy[1]), float(start_z)),
            (float(start_orn[0]), float(start_orn[1]), float(start_orn[2])),
        )

    def post_spawn(self) -> None:
        """Gives the vehicle its starting velocity."""
        start_ang_vel = np.array([0.0, 0.0, 0.0])
        start_lin_vel = np.array([0.0, 0.0, 0.0])

        # speed up the drop if required
        if self.reset_options.accelerate_drop:
            start_lin_vel += np.array([0.0, 0.0, -100.0])

        self.aviary.client.resetBaseVelocity(
            self.aviary.drones[0].Id, start_lin_vel, start_ang_vel
        )

    def compute_auxiliary(self) -> FloatArray:
        """Returns the auxiliary state of the vehicle, and tracks its booster.

        Returns:
            FloatArray: the auxiliary state.
        """
        # rollover tracked values
        self.previous_throttle_state = self.throttle_state
        self.previous_ignition_state = self.ignition_state

        # get auxiliary info
        aux = self.aviary.aux_state(0)

        # update tracked values
        self.throttle_state = aux[-3]
        self.ignition_state = aux[-5]

        return aux

    def compute_base_term_trunc_reward(
        self, collision_ignore_mask: Sequence[int] = ()
    ) -> None:
        """Applies the termination rules that every Rocket task shares.

        Args:
            collision_ignore_mask (Sequence[int]): body ids; a contact between
                two consecutive ids of this sequence is not fatal.
        """
        # exceed step count
        self.compute_step_limit()

        # mask collisions if any
        collision_array = self.aviary.contact_array.copy()
        for i, j in zip(collision_ignore_mask[1:], collision_ignore_mask[:-1]):
            collision_array[i, j] = False
            collision_array[j, i] = False

        # fatal collision or below ground
        if np.any(collision_array) or self.aviary.state(0)[-1, -1] < 0.0:
            self.info.fatal_collision = True
            self.mark_failure()

        # exceed flight dome
        if (
            np.linalg.norm(self.aviary.state(0)[-1, :2]) > self.config.max_displacement
            or self.aviary.state(0)[-1, 2] > self.config.ceiling
        ):
            self.info.out_of_bounds = True
            self.mark_failure()

    def post_step(self) -> None:
        """Colours the booster's flame when the ignition state has changed."""
        if self.render_mode and (
            self.ignition_state != self.previous_render_ignition_state
        ):
            self.previous_render_ignition_state = self.ignition_state
            self.aviary.client.changeVisualShape(
                self.aviary.drones[0].Id,
                9,
                rgbaColor=self.ignition_color,
            )
