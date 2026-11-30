"""Classic 2D Perlin gradient noise (improved fade curve)."""

from __future__ import annotations

import math

import numpy as np

from ._base import BaseNoise


class PerlinNoise(BaseNoise):
    """2D Perlin noise implemented from scratch on top of NumPy.

    Each integer lattice point gets a pseudo-random unit gradient vector.
    For a sample point the dot products with the gradients of the four
    surrounding corners are blended with the quintic fade curve
    ``6t^5 - 15t^4 + 10t^3``, which makes the field smooth (C2 continuous).
    The field is exactly ``0.5`` (raw value 0) on lattice points.

    Parameters
    ----------
    seed : int, default 0
        Non-negative integer that determines the gradients.

    Raises
    ------
    TypeError
        If ``seed`` is not an integer.
    ValueError
        If ``seed`` is negative.

    Examples
    --------
    >>> from worldgen.noise import PerlinNoise
    >>> noise = PerlinNoise(seed=42)
    >>> field = noise.grid((64, 64), scale=16.0)
    >>> field.shape
    (64, 64)
    >>> bool(field.min() >= 0.0 and field.max() <= 1.0)
    True
    >>> noise.sample(2.0, 3.0)
    0.5
    """

    # With unit gradients the raw value cannot exceed sqrt(2) / 2.
    _RAW_BOUND = math.sqrt(0.5)

    def _setup(self, rng: np.random.Generator) -> None:
        """Create 256 random unit gradient vectors."""
        angles = rng.uniform(0.0, 2.0 * math.pi, size=256)
        self._grad = np.stack((np.cos(angles), np.sin(angles)), axis=1)

    @staticmethod
    def _fade(t: np.ndarray) -> np.ndarray:
        """Quintic smoothing curve 6t^5 - 15t^4 + 10t^3."""
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    def _corner(self, xi: np.ndarray, yi: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        """Dot product of the corner gradient with the offset (dx, dy)."""
        index = self._perm[self._perm[xi & 255] + (yi & 255)]
        grad = self._grad[index]
        return grad[..., 0] * dx + grad[..., 1] * dy

    def _raw(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Raw Perlin value in roughly [-sqrt(2)/2, sqrt(2)/2]."""
        x0 = np.floor(x)
        y0 = np.floor(y)
        xf = x - x0
        yf = y - y0
        xi = x0.astype(np.int64)
        yi = y0.astype(np.int64)

        n00 = self._corner(xi, yi, xf, yf)
        n10 = self._corner(xi + 1, yi, xf - 1.0, yf)
        n01 = self._corner(xi, yi + 1, xf, yf - 1.0)
        n11 = self._corner(xi + 1, yi + 1, xf - 1.0, yf - 1.0)

        u = self._fade(xf)
        v = self._fade(yf)
        top = n00 + u * (n10 - n00)
        bottom = n01 + u * (n11 - n01)
        return top + v * (bottom - top)
