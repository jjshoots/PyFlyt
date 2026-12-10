"""Typed step payloads: the info an env reports and the options a reset takes.

Gymnasium and PettingZoo exchange plain dicts: ``reset(options=...)`` receives
one and ``reset`` / ``step`` return one as ``info``. Inside PyFlyt both are
models. An env updates its info through attributes and dumps it once, at the
API boundary (:meth:`EnvInfo.to_info`); reset options are parsed once, at the
same boundary (:func:`parse_reset_options`), and unknown keys are rejected.

This module imports neither Gymnasium nor PettingZoo, so both env layers can
build on it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeVar

from pydantic import BaseModel, ConfigDict

from PyFlyt.base import FrozenModel
from PyFlyt.base.types import StrictBool

InfoValue = bool | int | float
"""The type of every value in a dumped info dict."""


class EnvInfo(BaseModel):
    """The per-step facts an env reports beside the reward and the end flags.

    This is live episode state, not config data, so it is mutable where every
    config is frozen: the env creates one per episode and sets its fields as
    events occur. Assignments are validated and unknown fields are rejected.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): the task was completed.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    out_of_bounds: StrictBool = False
    env_complete: StrictBool = False

    def to_info(self) -> dict[str, InfoValue]:
        """Dumps the info to the dict that the env API returns.

        Returns:
            dict[str, InfoValue]: a new dict with one entry per field.
        """
        return self.model_dump()


class AircraftEnvInfo(EnvInfo):
    """Info of the envs in which touching anything ends the episode.

    Attributes:
        out_of_bounds (StrictBool): the vehicle left the allowed flying area.
        env_complete (StrictBool): the task was completed.
        collision (StrictBool): the vehicle, or something attached to it,
            collided.
    """

    collision: StrictBool = False


class ResetOptions(FrozenModel):
    """The options an env's ``reset`` accepts; by default, none.

    An env family that takes reset options subclasses this with one field per
    option. Unknown keys are rejected, so a misspelled option raises instead
    of being ignored.
    """


OptionsT = TypeVar("OptionsT", bound=ResetOptions)


def parse_reset_options(
    model: type[OptionsT], options: None | Mapping[str, object]
) -> None | OptionsT:
    """Parses the ``options`` dict of a ``reset`` call into its typed model.

    Args:
        model (type[OptionsT]): the options model of the env.
        options (None | Mapping[str, object]): the dict the caller passed to
            ``reset``, or ``None`` when it passed none.

    Returns:
        None | OptionsT: the validated options, or ``None`` when the caller
            passed none, so that an env can tell "no options" from "the
            defaults".

    Raises:
        pydantic.ValidationError: if `options` holds a key that the model does
            not declare, or a value of the wrong type.
    """
    if options is None:
        return None
    return model.model_validate(dict(options))
