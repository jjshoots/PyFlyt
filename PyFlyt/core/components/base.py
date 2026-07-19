"""Domain bases for drone components: configs, instances, and runtime context.

A *component* is a physics element attached to a drone (rotors, lifting
surfaces, boosters, ...). Components follow the config instance pattern:

- a per-item **Spec** (plain pydantic model) describes one physical element —
  one rotor, one lifting surface;
- a **Config** (member of the :class:`ComponentConfig` variant family) holds a
  list of specs and instantiates the component;
- an **Instance** (:class:`ComponentInstance`) is the live, vectorized
  simulation object — specs are stacked into ``(n, ...)`` numpy arrays exactly
  once at construction.

Instances are constructed with a :class:`DroneContext` carrying the runtime
handles (physics client, body id, ...) that must never appear in a config.

Most components are *appliers*: their ``physics_update`` pushes forces into
the simulation. A few are *modulators*: they produce values consumed by other
components instead (e.g. ``Gimbals`` computes rotation matrices that the
owning drone feeds into ``Boosters.physics_update``). Modulators participate
in the reset/state protocol like any component, but their ``physics_update``
raises — the drone's ``update_physics`` wires their output explicitly.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from PyFlyt.base import ClassConfig, ClassInstance

if TYPE_CHECKING:
    pass


class DroneContext(NamedTuple):
    """Runtime handles a component needs to act on the simulation.

    This is runtime-only state — it is never serialized and never part of a
    config's hash.

    Attributes:
        p (Any): the PyBullet physics client, or an object delegating to one
            (the 2.0 ``Aviary``) that additionally exposes ``wind_field`` and
            ``elapsed_time``.
        uav_id (int): PyBullet body ID of the drone the component belongs to.
        physics_period (float): seconds per physics step.
        np_random (np.random.Generator): the simulation's random generator.
    """

    p: Any
    uav_id: int
    physics_period: float
    np_random: np.random.Generator


class ComponentConfig(ClassConfig):
    """Family root for all drone component configs."""

    __variant_family__ = True
    __registry_module__ = "PyFlyt.core.components._registry"

    @abstractmethod
    def instantiate(self, ctx: DroneContext) -> ComponentInstance:
        """Instantiates the live component this config describes.

        Args:
            ctx (DroneContext): runtime handles for the owning drone.

        Returns:
            ComponentInstance: the live component.
        """
        raise NotImplementedError


class ComponentInstance(ClassInstance):
    """A live, vectorized drone component.

    The drone loop drives every component through the same four-method
    protocol; ``state_update`` is a no-op by default so drones can call it
    uniformly on all components.
    """

    def __init__(self, config: ComponentConfig, ctx: DroneContext) -> None:
        """Stores the config and context; subclasses stack spec arrays here.

        Args:
            config (ComponentConfig): the config describing this component.
            ctx (DroneContext): runtime handles for the owning drone.
        """
        self.config = config
        self.ctx = ctx

    @abstractmethod
    def reset(self) -> None:
        """Resets the component to its initial state."""
        raise NotImplementedError

    @abstractmethod
    def get_states(self) -> np.ndarray:
        """Gets the component's state vector.

        Returns:
            np.ndarray: flattened state contribution of this component.
        """
        raise NotImplementedError

    def state_update(self, *args: Any, **kwargs: Any) -> None:
        """Updates cached views of the simulation state; no-op by default.

        Components that need simulation state (e.g. the drone's rotation
        matrix) override this with their specific required arguments.

        Args:
            *args (Any): component-specific state inputs.
            **kwargs (Any): component-specific state inputs.
        """

    @abstractmethod
    def physics_update(self, *args: Any, **kwargs: Any) -> None:
        """Applies one physics step's worth of forces to the simulation.

        Args:
            *args (Any): component-specific commands.
            **kwargs (Any): component-specific commands.
        """
        raise NotImplementedError
