# Install PyFlyt

This tutorial installs PyFlyt 2.0 and makes sure that the installation works.
PyFlyt needs Python 3.10 or newer.

## Install the package

Use the installer that your project uses.
The version `>=2.0.0a1` selects the newest PyFlyt 2.0 pre-release. `2.0.0a1` is the lowest version that it accepts, not the version that it installs.

PyFlyt has 2 APIs, PyFlyt 1.0 and PyFlyt 2.0. These pages describe PyFlyt 2.0.
PyFlyt 1.0 is the earlier API. PyPI has its releases under the version numbers 0.x, for example `0.29.0`.
No release has the version number 1.0.
With no version, the installer gets the newest 0.x release, that is PyFlyt 1.0.
The two APIs are not compatible.
The [documentation of PyFlyt 1.0](https://taijunjet.com/PyFlyt/stable/) describes PyFlyt 1.0.

::::{tab-set}

:::{tab-item} uv
Run this command in the directory of your project:

```sh
uv add "pyflyt>=2.0.0a1"
```

To get the newest development version, use the `v2` branch:

```sh
uv add "pyflyt @ git+https://github.com/jjshoots/PyFlyt@v2"
```
:::

:::{tab-item} pip
1. Install `wheel` and `numpy` first. The PyBullet build needs them.

   ```sh
   pip3 install wheel numpy
   ```

2. Install PyFlyt.

   ```sh
   pip3 install "pyflyt>=2.0.0a1"
   ```

   To get the newest development version, install from the `v2` branch.

   ```sh
   pip3 install "pyflyt @ git+https://github.com/jjshoots/PyFlyt@v2"
   ```
:::

::::

The installer compiles PyBullet on most platforms.
The compilation can take some minutes.
If the installation fails, read [Install on macOS, on Windows or from source](../how_to/install_platforms).

## Check the installation

1. Save this script as `check.py`.

   ```python
   import pybullet

   import PyFlyt

   print(PyFlyt.__version__)
   print(pybullet.isNumpyEnabled())
   ```

2. Run the script with the Python of your project.
3. Make sure that line 1 of the output starts with `2.0`. It is the version that you installed.
4. Make sure that line 2 of the output is `1`.

PyBullet prints the line `pybullet build time: ...` when Python imports it. This line is not an error: you can ignore it.

If line 2 is `0`, PyBullet has no numpy support and cameras are slow.
The page [Install on macOS, on Windows or from source](../how_to/install_platforms) gives the repair.

## Result

PyFlyt 2.0 is in your Python environment, and PyBullet has numpy support.

## Next

Choose one of 2 routes:

- If you only use the environments, do [Run your first environment](first_environment).
- If you also build simulations and vehicles, do [Fly your first simulation](first_simulation), then the other tutorials in order.
