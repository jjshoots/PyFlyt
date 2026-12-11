"""PyFlyt - Multi UAV simulation environment for reinforcement learning research.

The package root is import-light: it exposes only ``__version__``. Import the
simulator from :mod:`PyFlyt.core`, and the environments from
:mod:`PyFlyt.gymnasium_envs` and :mod:`PyFlyt.pettingzoo_envs`.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("PyFlyt")
except PackageNotFoundError:  # a source tree that was never installed
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
