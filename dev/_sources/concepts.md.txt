# Concepts

These pages explain how PyFlyt works and why.
PyFlyt 2.0 has one idea: a Config describes an object, and an Instance is the live object.

```{toctree}
:hidden:
concepts/config_instance
concepts/variant_families
concepts/serialization
concepts/aviary
concepts/vehicles
concepts/components
concepts/controllers
concepts/wind
concepts/axes
concepts/env_configs
concepts/domain_randomization
```

## The pattern

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Config, instantiate, Instance
:link: concepts/config_instance
:link-type: doc

The pattern behind each object. Frozen Configs, `replace`, the hash and the field types.
:::

:::{grid-item-card} Variant families
:link: concepts/variant_families
:link-type: doc

How one field accepts many Config classes and still loads from JSON.
:::

:::{grid-item-card} Serialization
:link: concepts/serialization
:link-type: doc

What a config tree keeps when you save it, and what it does not keep.
:::

::::

## The simulation

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} The Aviary
:link: concepts/aviary
:link-type: doc

The root of the config tree, the simulation loop and its three rates.
:::

:::{grid-item-card} Vehicles
:link: concepts/vehicles
:link-type: doc

How a vehicle Config contains components, a mixer and controllers.
:::

:::{grid-item-card} Components
:link: concepts/components
:link-type: doc

Spec, Config and vectorized Instance. The life cycle of a component. What PyFlyt does not model.
:::

:::{grid-item-card} Controllers
:link: concepts/controllers
:link-type: doc

Flight controllers and mode controllers as Configs.
:::

:::{grid-item-card} Wind
:link: concepts/wind
:link-type: doc

Wind fields as Configs, and how components use the wind.
:::

:::{grid-item-card} Axis conventions
:link: concepts/axes
:link-type: doc

The ground frame and the body frame.
:::

::::

## Environments and randomization

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Environment Configs and info models
:link: concepts/env_configs
:link-type: doc

The layers of the Gymnasium and PettingZoo environments.
:::

:::{grid-item-card} Domain randomization
:link: concepts/domain_randomization
:link-type: doc

How a Randomizer samples new Configs from a base Config and rules.
:::

::::
