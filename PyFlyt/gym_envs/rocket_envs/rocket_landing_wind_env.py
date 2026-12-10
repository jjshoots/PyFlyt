"""Rocket landing in a wind that the env draws again for each episode."""

from __future__ import annotations

from PyFlyt.base.randomize import Randomizer, UniformConfig
from PyFlyt.core.simulation import AnyWindFieldConfig
from PyFlyt.core.wind.models import PowerLawWindConfig
from PyFlyt.gym_envs.env_config import RenderMode, checked_env_config
from PyFlyt.gym_envs.rocket_envs.rocket_landing_env import (
    RocketLandingEnv,
    RocketLandingEnvConfig,
)


class RocketLandingWindEnvConfig(RocketLandingEnvConfig):
    """Config of the Rocket landing task in wind.

    The task and its defaults are those of `RocketLandingEnvConfig`, except
    `wind_randomizer`: every episode flies in a new power-law shear wind.

    Attributes:
        wind_randomizer (None | Randomizer[AnyWindFieldConfig]): the
            distribution of the wind of each episode. The default is a
            power-law shear (reference height 10 m, exponent 1/7) whose
            x and y velocity at 10 m are each uniform in [-3, 3] m/s. That
            is at most 4.24 m/s at 10 m and at most 7.3 m/s at 450 m.
            ``None`` with `wind` unset is still air.
    """

    wind_randomizer: None | Randomizer[AnyWindFieldConfig] = Randomizer[
        AnyWindFieldConfig
    ](
        base=PowerLawWindConfig(
            reference_velocity=(0.0, 0.0, 0.0),
            reference_height=10.0,
            exponent=1.0 / 7.0,
        ),
        rules={
            "reference_velocity.0": UniformConfig(low=-3.0, high=3.0),
            "reference_velocity.1": UniformConfig(low=-3.0, high=3.0),
        },
    )

    def instantiate(
        self, render_mode: None | RenderMode = None
    ) -> RocketLandingWindEnv:
        """Instantiates the env.

        Args:
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.

        Returns:
            RocketLandingWindEnv: the env.
        """
        return RocketLandingWindEnv(self, render_mode)


class RocketLandingWindEnv(RocketLandingEnv):
    """Rocket landing in wind: `RocketLandingEnv` with a new wind each episode.

    Observation, action, reward, termination, info and reset options are those
    of `RocketLandingEnv`. The wind is not observed. The wind of the current
    episode is `env.aviary.config.wind`.
    """

    def __init__(
        self,
        config: None | RocketLandingWindEnvConfig = None,
        render_mode: None | RenderMode = None,
    ) -> None:
        """Builds the env from its config.

        Args:
            config (None | RocketLandingWindEnvConfig): the config describing
                this env; ``None`` is the default config.
            render_mode (None | RenderMode): how to render, or ``None`` to
                not render.
        """
        super().__init__(
            config=checked_env_config(config, RocketLandingWindEnvConfig),
            render_mode=render_mode,
        )
