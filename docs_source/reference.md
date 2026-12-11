# Reference

The reference pages list facts.
The build generates the API pages from the docstrings and from the live pydantic models.

```{toctree}
:hidden:
reference/presets
reference/flight_modes
reference/glossary
reference/performance
reference/base
reference/simulation
reference/components
reference/vehicles
reference/controllers
reference/wind
reference/env_base
reference/gymnasium_envs
reference/pettingzoo_envs
```

## Presets, flight modes, terms and speed

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Presets
:link: reference/presets
:link-type: doc

Each vehicle preset, its class and its built-in flight modes.
:::

:::{grid-item-card} Flight modes and state
:link: reference/flight_modes
:link-type: doc

The setpoint of each flight mode. The layout of the state and of the auxiliary state.
:::

:::{grid-item-card} Glossary
:link: reference/glossary
:link-type: doc

The definition of each term that the documentation uses.
:::

:::{grid-item-card} Performance
:link: reference/performance
:link-type: doc

The steps per second of a simulation and of an environment.
:::

::::

## API

A Config class shows a table of its fields.
The constructor of a Config class accepts those fields as keyword arguments.

| Page | Package | Content |
| --- | --- | --- |
| [Kernel](reference/base) | `PyFlyt.base` | `FrozenModel`, `ClassConfig`, variant families, the hash, field types, `Randomizer` |
| [Simulation](reference/simulation) | `PyFlyt.core` | `AviaryConfig`, `Aviary`, functions that load OBJ files |
| [Components](reference/components) | `PyFlyt.core.components` | Rotors, lifting surfaces, drag bodies, boosters, gimbals, buoyancy |
| [Vehicles](reference/vehicles) | `PyFlyt.core.vehicles` | `DroneConfig`, each vehicle class, the camera, the presets |
| [Controllers](reference/controllers) | `PyFlyt.core.vehicles.controllers` | Flight controllers, mode controllers, PID |
| [Wind](reference/wind) | `PyFlyt.core.wind` | `WindFieldConfig` and the wind fields |
| [Shared environment parts](reference/env_base) | `PyFlyt.env_base` | Root environment Configs, info models, reset options, action bounds, task handlers |
| [Gymnasium environment API](reference/gymnasium_envs) | `PyFlyt.gymnasium_envs` | Base classes, registration, each environment |
| [PettingZoo environment API](reference/pettingzoo_envs) | `PyFlyt.pettingzoo_envs` | The multi-agent base classes and environments |
