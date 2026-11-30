"""Shared base class and input validators for the noise package."""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from typing import Any, Sequence, Tuple, Union

import numpy as np

ArrayOrFloat = Union[float, np.ndarray]

#: Coordinates beyond this magnitude are rejected to avoid integer overflow.
MAX_COORD = float(2**31)


# --------------------------------------------------------------------------- #
# Validators (private helpers, shared with fractal.py)
# --------------------------------------------------------------------------- #
def check_integer(value: Any, name: str, minimum: int) -> int:
    """Return ``value`` as ``int`` if it is an integer >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def check_real(value: Any, name: str) -> float:
    """Return ``value`` as a finite ``float`` or raise."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def check_positive_real(value: Any, name: str) -> float:
    """Return ``value`` as a finite ``float`` > 0 or raise."""
    value = check_real(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def check_shape(shape: Any) -> Tuple[int, int]:
    """Validate a ``(height, width)`` pair of positive integers."""
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise TypeError("shape must be a (height, width) tuple of two integers")
    height = check_integer(shape[0], "shape[0]", 1)
    width = check_integer(shape[1], "shape[1]", 1)
    return height, width


def check_offset(offset: Any) -> Tuple[float, float]:
    """Validate an ``(x, y)`` offset pair of finite real numbers."""
    if not isinstance(offset, (tuple, list)) or len(offset) != 2:
        raise TypeError("offset must be an (x, y) tuple of two numbers")
    return check_real(offset[0], "offset[0]"), check_real(offset[1], "offset[1]")


def _as_coordinate_array(value: Any, name: str) -> np.ndarray:
    """Convert ``value`` to a finite float64 array within MAX_COORD."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number or an array of numbers") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(np.abs(arr) > MAX_COORD):
        raise ValueError(f"{name} must satisfy |value| <= {MAX_COORD:.0f}")
    return arr


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class BaseNoise(ABC):
    """Abstract 2D gradient-noise generator.

    A noise object is a deterministic function ``(x, y) -> [0, 1]``: the same
    seed always produces the same field. Subclasses implement ``_raw`` (the
    algorithm itself) and declare ``_RAW_BOUND``, the theoretical maximum of
    ``|raw|``. The public methods rescale the raw value to ``[0, 1]`` with this
    fixed constant, so values stay comparable between calls and regions.

    Parameters
    ----------
    seed : int, default 0
        Non-negative integer that fully determines the noise.

    Raises
    ------
    TypeError
        If ``seed`` is not an integer.
    ValueError
        If ``seed`` is negative.

    Examples
    --------
    >>> from worldgen.noise import PerlinNoise
    >>> noise = PerlinNoise(seed=1)
    >>> noise.seed
    1
    """

    _RAW_BOUND: float = 1.0

    def __init__(self, seed: int = 0) -> None:
        self._seed = check_integer(seed, "seed", 0)
        rng = np.random.default_rng(self._seed)
        base = rng.permutation(256).astype(np.int64)
        self._perm = np.concatenate((base, base))
        self._setup(rng)

    @property
    def seed(self) -> int:
        """int: The seed this generator was created with."""
        return self._seed

    def _setup(self, rng: np.random.Generator) -> None:
        """Hook for subclasses to build extra lookup tables."""

    @abstractmethod
    def _raw(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return raw noise for float64 arrays ``x`` and ``y`` (same shape)."""

    def sample(self, x: ArrayOrFloat, y: ArrayOrFloat) -> ArrayOrFloat:
        """Evaluate the noise at the given coordinates.

        Parameters
        ----------
        x, y : float or array_like
            Coordinates in lattice units (one unit = one noise cell). Scalars
            or arrays of the same shape.

        Returns
        -------
        float or numpy.ndarray
            Values in ``[0, 1]``; a ``float`` for scalar input, otherwise an
            array with the shape of the input.

        Raises
        ------
        TypeError
            If a coordinate is not numeric.
        ValueError
            If a coordinate is not finite, is too large, or ``x`` and ``y``
            have different shapes.

        Examples
        --------
        >>> from worldgen.noise import PerlinNoise
        >>> value = PerlinNoise(seed=3).sample(0.3, 0.7)
        >>> 0.0 <= value <= 1.0
        True
        """
        xa = _as_coordinate_array(x, "x")
        ya = _as_coordinate_array(y, "y")
        if xa.shape != ya.shape:
            raise ValueError(f"x and y must have the same shape, got {xa.shape} and {ya.shape}")
        shape = xa.shape
        raw = self._raw(np.atleast_1d(xa), np.atleast_1d(ya))
        out = np.clip((raw / self._RAW_BOUND + 1.0) * 0.5, 0.0, 1.0).reshape(shape)
        return float(out) if shape == () else out

    def grid(
        self,
        shape: Tuple[int, int],
        scale: float,
        offset: Sequence[float] = (0.0, 0.0),
    ) -> np.ndarray:
        """Sample the noise on a regular pixel grid.

        Parameters
        ----------
        shape : tuple of int
            ``(height, width)`` of the result in pixels.
        scale : float
            Size of one noise cell in pixels (> 0). Larger values give
            smoother, larger features.
        offset : tuple of float, default (0.0, 0.0)
            ``(x, y)`` shift in lattice units; use it to look at another
            region of the same noise field.

        Returns
        -------
        numpy.ndarray
            Array of shape ``shape`` with values in ``[0, 1]``.

        Raises
        ------
        TypeError
            If ``shape`` or ``offset`` have the wrong type.
        ValueError
            If ``shape`` has non-positive entries or ``scale`` is not
            a finite positive number.

        Examples
        --------
        >>> from worldgen.noise import SimplexNoise
        >>> SimplexNoise(seed=7).grid((4, 6), scale=3.0).shape
        (4, 6)
        """
        height, width = check_shape(shape)
        scale = check_positive_real(scale, "scale")
        off_x, off_y = check_offset(offset)
        rows, cols = np.mgrid[0:height, 0:width]
        return self.sample(cols / scale + off_x, rows / scale + off_y)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(seed={self._seed})"
