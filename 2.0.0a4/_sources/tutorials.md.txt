# Tutorials

The tutorials teach PyFlyt step by step. Each tutorial takes 5 to 10 minutes, and each snippet runs with no display.
Choose one of 2 routes:

- **Use the environments:** do tutorial 1, then tutorial 3.
- **Build simulations and vehicles:** do tutorials 1, 2, 3 and 4 in order.

```{toctree}
:hidden:
tutorials/installation
tutorials/first_simulation
tutorials/first_environment
tutorials/first_vehicle
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} 1. Install PyFlyt
:link: tutorials/installation
:link-type: doc

Install the package and make sure that it works.
:::

:::{grid-item-card} 2. Fly your first simulation
:link: tutorials/first_simulation
:link-type: doc

Make an Aviary, the live simulation, with one quadrotor. Give it a setpoint and read its state.
:::

:::{grid-item-card} 3. Run your first environment
:link: tutorials/first_environment
:link-type: doc

Make a Gymnasium environment from its Config and run one episode.
:::

:::{grid-item-card} 4. Build your first vehicle
:link: tutorials/first_vehicle
:link-type: doc

Describe a new vehicle as a Config, then fly it.
:::

::::

When you know the basics, use the [how-to guides](how_to) for specific tasks.
