"""Helpers that reshape scalar fields: normalisation and island masks."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ._checks import check_field, check_positive_real, check_shape


def normalize(field: np.ndarray) -> np.ndarray:
    """Linearly rescale a 2D array to the range ``[0, 1]``.

    Parameters
    ----------
    field : numpy.ndarray
        Non-empty 2D array of finite numbers.

    Returns
    -------
    numpy.ndarray
        Float64 array of the same shape. A constant array becomes all zeros.

    Raises
    ------
    TypeError
        If ``field`` is not a numeric ``numpy.ndarray``.
    ValueError
        If ``field`` is not 2D, is empty or contains NaN/inf.

    Examples
    --------
    >>> import numpy as np
    >>> from worldgen.terrain import normalize
    >>> normalize(np.array([[2.0, 4.0], [6.0, 10.0]])).tolist()
    [[0.0, 0.25], [0.5, 1.0]]
    """
    data = check_field(field, "field", unit_range=False)
    low, high = data.min(), data.max()
    if high == low:
        return np.zeros_like(data)
    return (data - low) / (high - low)


def island_mask(shape: Tuple[int, int], falloff: float = 2.0) -> np.ndarray:
    """Radial mask that is 1 in the centre and falls to 0 at the borders.

    The mask equals ``clip(1 - d**falloff, 0, 1)``, where ``d`` is the
    distance from the centre, scaled so that it is 1 at the middle of each
    edge. Multiplying a height map by it pushes the map edges below sea level
    and turns the terrain into an island or continent.

    Parameters
    ----------
    shape : tuple of int
        ``(height, width)`` of the mask.
    falloff : float, default 2.0
        Exponent, > 0. Larger values keep a wider plateau and make the shore
        steeper; values below 1 give a gentle slope everywhere.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape ``shape`` with values in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``shape`` or ``falloff`` have the wrong type.
    ValueError
        If ``shape`` has non-positive entries or ``falloff`` is not > 0.

    Examples
    --------
    >>> from worldgen.terrain import island_mask
    >>> mask = island_mask((5, 5))
    >>> float(mask[2, 2]), float(mask[0, 2])
    (1.0, 0.0)
    """
    height, width = check_shape(shape)
    falloff = check_positive_real(falloff, "falloff")
    # Pixel centres mapped to [-1, 1]; a single row/column sits at 0.
    ys = np.zeros(height) if height == 1 else np.linspace(-1.0, 1.0, height)
    xs = np.zeros(width) if width == 1 else np.linspace(-1.0, 1.0, width)
    distance = np.hypot(xs[None, :], ys[:, None])
    return np.clip(1.0 - distance**falloff, 0.0, 1.0)
