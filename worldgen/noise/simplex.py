"""2D Simplex noise (Perlin's improved algorithm on a triangular lattice)."""

from __future__ import annotations

import math

import numpy as np

from ._base import BaseNoise

_F2 = 0.5 * (math.sqrt(3.0) - 1.0)  # skew factor, square -> rhombus grid
_G2 = (3.0 - math.sqrt(3.0)) / 6.0  # unskew factor

# Twelve gradient directions (Gustavson's classic set, 2D part).
_GRAD3 = np.array(
    [[1, 1], [-1, 1], [1, -1], [-1, -1], [1, 0], [-1, 0],
     [1, 0], [-1, 0], [0, 1], [0, -1], [0, 1], [0, -1]],
    dtype=np.float64,
)


class SimplexNoise(BaseNoise):
    """2D Simplex noise implemented from scratch on top of NumPy.

    The plane is skewed so that squares become pairs of equilateral
    triangles (simplices). Only the three corners of the triangle that
    contains the point contribute, each through a radial kernel
    ``(0.5 - d^2)^4``. This needs fewer operations than Perlin noise
    (3 corners instead of 4 in 2D, and the gap widens in higher dimensions)
    and has fewer visible axis-aligned artefacts.

    Parameters
    ----------
    seed : int, default 0
        Non-negative integer that determines the gradient assignment.

    Raises
    ------
    TypeError
        If ``seed`` is not an integer.
    ValueError
        If ``seed`` is negative.

    Examples
    --------
    >>> from worldgen.noise import SimplexNoise
    >>> noise = SimplexNoise(seed=5)
    >>> field = noise.grid((32, 48), scale=10.0)
    >>> field.shape
    (32, 48)
    >>> bool(field.min() >= 0.0 and field.max() <= 1.0)
    True
    """

    _RAW_BOUND = 1.0
    _AMPLITUDE = 70.0  # scales the sum of contributions to about [-1, 1]

    def _corner(self, ii: np.ndarray, jj: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        """Contribution of one simplex corner (zero outside its radius)."""
        falloff = np.maximum(0.5 - dx * dx - dy * dy, 0.0)
        index = self._perm[(ii & 255) + self._perm[jj & 255]] % 12
        grad = _GRAD3[index]
        return falloff**4 * (grad[..., 0] * dx + grad[..., 1] * dy)

    def _raw(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Raw Simplex value in roughly [-1, 1]."""
        skew = (x + y) * _F2
        i = np.floor(x + skew)
        j = np.floor(y + skew)
        unskew = (i + j) * _G2
        x0 = x - (i - unskew)
        y0 = y - (j - unskew)

        # Which of the two triangles of the rhombus are we in?
        i1 = (x0 > y0).astype(np.int64)
        j1 = 1 - i1

        x1 = x0 - i1 + _G2
        y1 = y0 - j1 + _G2
        x2 = x0 - 1.0 + 2.0 * _G2
        y2 = y0 - 1.0 + 2.0 * _G2

        ii = i.astype(np.int64)
        jj = j.astype(np.int64)
        total = (
            self._corner(ii, jj, x0, y0)
            + self._corner(ii + i1, jj + j1, x1, y1)
            + self._corner(ii + 1, jj + 1, x2, y2)
        )
        return self._AMPLITUDE * total
