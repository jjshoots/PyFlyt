# Install on macOS, on Windows or from source

This guide gives the installation steps that are specific to one platform.
The usual steps are in the tutorial [Install PyFlyt](../tutorials/installation).

## Install on macOS

On recent macOS toolchains, the PyBullet build fails in its copy of zlib.
The error message contains the name `fdopen`.

1. Put `CFLAGS="-Dfdopen=fdopen"` before the installation command.

   ```sh
   CFLAGS="-Dfdopen=fdopen" uv add "pyflyt>=2.0.0a1"
   ```

2. Use the same prefix with `uv sync` and with `pip3 install`.

## Install on Linux

PyBullet 3.2.7 has no wheel for recent Linux toolchains, so the installer builds it from source.
With GCC 14, the build fails with an `incompatible-pointer-types` error.

1. Put `CFLAGS="-Wno-error=incompatible-pointer-types"` before the installation command.

   ```sh
   CFLAGS="-Wno-error=incompatible-pointer-types" uv add "pyflyt>=2.0.0a1"
   ```

2. Use the same prefix with `uv sync` and with `pip3 install`.

## Install on Windows

The installer compiles PyBullet from source.
The compilation needs the Microsoft C++ build tools.

1. Open the [Visual Studio downloads page](https://visualstudio.microsoft.com/downloads/).
2. Download **Build Tools for Visual Studio**. The download is below **Tools for Visual Studio**.
3. Run the installer and select **Desktop development with C++**.
4. Install PyFlyt as the tutorial [Install PyFlyt](../tutorials/installation) shows.

## Install from source

1. Clone the `v2` branch.

   ```sh
   git clone -b v2 https://github.com/jjshoots/PyFlyt && cd PyFlyt
   ```

2. Install the package and the development dependencies. This command runs `uv sync`.

   ```sh
   make install
   ```

   On macOS, run `CFLAGS="-Dfdopen=fdopen" make install`.
   On Linux with GCC 14, run `CFLAGS="-Wno-error=incompatible-pointer-types" make install`.

3. Run the fast tests. The tests are headless.

   ```sh
   make test-fast
   ```

The [contribution guide](https://github.com/jjshoots/PyFlyt/blob/v2/CONTRIBUTING.md) describes the development procedure.

## Repair a PyBullet build without numpy

The PyBullet build looks for `numpy`.
If the build finds `numpy`, PyBullet returns camera images as arrays, which is fast.
If the build does not find `numpy`, cameras and image observations are slow.

1. Run this script.

   ```python
   import pybullet

   print(pybullet.isNumpyEnabled())
   ```

2. If the output is `1`, stop. PyBullet has numpy support.
3. If the output is `0`, remove PyBullet.

   ```sh
   pip3 uninstall pybullet
   ```

4. Install `numpy` and `wheel`.

   ```sh
   pip3 install wheel numpy
   ```

5. Install PyBullet again without the cache.

   ```sh
   pip3 install pybullet --no-cache-dir
   ```

6. Run the script of step 1 again and make sure that the output is `1`.

In a clone of PyFlyt, `make install` does not need this repair.
The project file of PyFlyt tells uv to supply `numpy` to the PyBullet build.
