"""Common checks."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TypeVar

import numba as nb
import pybullet as p
from gymnasium.utils import colorize
from numba.experimental.jitclass.decorators import jitclass
from typing_extensions import ParamSpec

P = ParamSpec("P")
R = TypeVar("R")
C = TypeVar("C")


def jitter(func: Callable[P, R]) -> Callable[P, R]:
    """Jits a function with numba's ``njit``, keeping its signature.

    Args:
        func (Callable[P, R]): the function to compile.

    Returns:
        Callable[P, R]: the compiled function.
    """
    return nb.njit(func)


def jitter_class(spec: Sequence[tuple[str, object]]) -> Callable[[type[C]], type[C]]:
    """Jits a class with numba's ``jitclass``, keeping its type.

    Numba's decorator is untyped and would erase the class it decorates; this
    wrapper is the one place that states what it returns: the same class.

    Args:
        spec (Sequence[tuple[str, object]]): ``(field name, numba type)``
            pairs, one for every attribute the class assigns.

    Returns:
        Callable[[type[C]], type[C]]: the class decorator.
    """
    # numba ships no usable types for `jitclass`: pyright infers a union of
    # its three call forms, none of which names the decorated class
    return jitclass(spec=spec)  # pyright: ignore[reportReturnType]


def check_numpy() -> None:
    """Warns if PyBullet was built without numpy support.

    Without it PyBullet hands camera images back as Python tuples, which is
    much slower than the numpy arrays the cameras and renderers expect.
    """
    if not p.isNumpyEnabled():
        warnings.warn(
            colorize(
                (
                    "PyBullet is not installed properly with Numpy functionality! This will "
                    "result in a significant performance hit when vision is used.\n\n"
                    "You can fix this by installing Numpy again and rebuilding PyBullet:\n"
                    "\tpip3 uninstall pybullet -y\n"
                    "\tpip3 install numpy\n"
                    "\tpip3 install pybullet --no-cache-dir"
                ),
                color="yellow",
            ),
            category=RuntimeWarning,
        )
