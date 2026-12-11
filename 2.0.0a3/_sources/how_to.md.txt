# How-to guides

Each guide is a recipe for one task.
The snippets of one page run in order as one script, with no display.
If you are new to PyFlyt, do the [tutorials](tutorials) first.

```{toctree}
:hidden:
how_to/install_platforms
how_to/custom_vehicle
how_to/custom_mode_controller
how_to/custom_wind
how_to/randomize
how_to/save_load_config
how_to/raw_pybullet
how_to/cameras
how_to/custom_environment
how_to/multi_agent
```

## Vehicles and control

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Write a new vehicle class
:link: how_to/custom_vehicle
:link-type: doc

Write a Config class and an Instance class for a new type of vehicle.
:::

:::{grid-item-card} Add a mode controller
:link: how_to/custom_mode_controller
:link-type: doc

Add one custom flight mode on top of a built-in flight mode.
:::

:::{grid-item-card} Add a wind field
:link: how_to/custom_wind
:link-type: doc

Write a wind field Config and its Instance.
:::

::::

## Simulation

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Randomize a Config
:link: how_to/randomize
:link-type: doc

Sample vehicles and simulations for domain randomization.
:::

:::{grid-item-card} Save and load a Config
:link: how_to/save_load_config
:link-type: doc

Write a config tree to JSON and load it again.
:::

:::{grid-item-card} Use raw PyBullet calls
:link: how_to/raw_pybullet
:link-type: doc

Add bodies to the simulation and read collisions.
:::

:::{grid-item-card} Use cameras and render headless
:link: how_to/cameras
:link-type: doc

Read images from a vehicle and get frames with no display.
:::

::::

## Environments

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Write a custom environment
:link: how_to/custom_environment
:link-type: doc

Define a new Gymnasium task on the QuadX base class.
:::

:::{grid-item-card} Run a multi-agent environment
:link: how_to/multi_agent
:link-type: doc

Run and configure the PettingZoo environments.
:::

::::

## Installation

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Install on macOS, on Windows or from source
:link: how_to/install_platforms
:link-type: doc

Correct the PyBullet build on your platform.
:::

::::
