# Install PyFlyt

This tutorial installs PyFlyt 2.0 and makes sure that the installation works.
PyFlyt needs Python 3.10 or newer.

```{note}
PyFlyt 2.0 is an alpha (a pre-release).
The API can change between alphas.
The twelve environments marked "Unverified" have no trained policy.
The command `pip install pyflyt` without a version installs the stable PyFlyt 1.0, and these pages do not describe PyFlyt 1.0.
Install PyFlyt 2.0 with the version `>=2.0.0a1`, as this page shows.
```

## Install the package

Use the installer that your project uses.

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
3. Make sure that line 1 of the output starts with `2.0`.
4. Make sure that line 2 of the output is `1`.

If line 2 is `0`, PyBullet has no numpy support and cameras are slow.
The page [Install on macOS, on Windows or from source](../how_to/install_platforms) gives the repair.

## Result

PyFlyt 2.0 is in your Python environment, and PyBullet has numpy support.

## Next

[Fly your first simulation](first_simulation).
