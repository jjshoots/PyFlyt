# Install PyFlyt

This tutorial installs PyFlyt 2.0 and makes sure that the installation works.
PyFlyt needs Python 3.10 or newer.

## Install the package

Use the installer that your project uses. These pages describe PyFlyt 2.0, and its API is not compatible with PyFlyt 1.0.

| You want | Requirement | PyPI versions |
| --- | --- | --- |
| PyFlyt 2.0 | `"pyflyt>=2.0.0a1"` | The newest `2.0` pre-release |
| PyFlyt 1.0 ([its documentation](https://taijunjet.com/PyFlyt/stable/)) | `pyflyt`, with no version | `0.x`, for example `0.29.0` |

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

Follow your [route](../tutorials): [Run your first environment](first_environment) to use the environments, or [Fly your first simulation](first_simulation) to build simulations and vehicles.
