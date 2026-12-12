"""Height-map generation and sea-level handling."""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import numpy as np

from worldgen.noise import BaseNoise, PerlinNoise, SimplexNoise, fbm, ridged

from ._checks import (
    check_field,
    check_integer,
    check_positive_real,
    check_real,
    check_shape,
    check_unit_interval,
)
from .shaping import island_mask

#: Names accepted by the ``noise`` argument of :func:`generate_heightmap`.
NOISE_TYPES = {"perlin": PerlinNoise, "simplex": SimplexNoise}


def generate_heightmap(
    shape: Tuple[int, int],
    seed: int,
    noise: Union[str, BaseNoise] = "perlin",
    scale: float = 64.0,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    offset: Sequence[float] = (0.0, 0.0),
    mountains: float = 0.0,
    power: float = 1.0,
    island_falloff: Union[float, None] = None,
) -> np.ndarray:
    """Generate a terrain height map in ``[0, 1]`` from fractal noise.

    The base relief is :func:`worldgen.noise.fbm`. Optionally it is blended
    with ridged noise (mountain chains), reshaped with a power curve and
    multiplied by an island mask.

    Parameters
    ----------
    shape : tuple of int
        ``(height, width)`` of the map in pixels.
    seed : int
        Non-negative integer; the same seed and parameters always give the
        same map. Ignored when ``noise`` is a ``BaseNoise`` instance.
    noise : {"perlin", "simplex"} or BaseNoise, default "perlin"
        Noise algorithm, or a ready noise object.
    scale : float, default 64.0
        Size of the largest terrain features in pixels, > 0.
    octaves : int, default 5
        Number of noise layers, >= 1.
    persistence : float, default 0.5
        Amplitude multiplier per octave, in ``(0, 1]``.
    lacunarity : float, default 2.0
        Frequency multiplier per octave, >= 1.
    offset : tuple of float, default (0.0, 0.0)
        Shift of the map window over the noise field, in lattice units.
    mountains : float, default 0.0
        Share of ridged noise in the mix, in ``[0, 1]``.
    power : float, default 1.0
        Exponent applied to the heights, > 0. Values above 1 flatten
        lowlands and sharpen peaks.
    island_falloff : float or None, default None
        If given (> 0), the map is multiplied by :func:`island_mask` with
        this falloff, so the borders sink into the sea.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape ``shape`` with values in ``[0, 1]``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is out of range or ``noise`` is an unknown name.

    Examples
    --------
    >>> from worldgen.terrain import generate_heightmap
    >>> height = generate_heightmap((64, 96), seed=42, scale=32.0)
    >>> height.shape
    (64, 96)
    >>> bool(height.min() >= 0.0 and height.max() <= 1.0)
    True
    >>> import numpy as np
    >>> same = generate_heightmap((64, 96), seed=42, scale=32.0)
    >>> bool(np.array_equal(height, same))
    True
    """
    shape = check_shape(shape)
    mountains = check_unit_interval(mountains, "mountains")
    power = check_positive_real(power, "power")
    if island_falloff is not None:
        island_falloff = check_positive_real(island_falloff, "island_falloff")
    generator = _resolve_noise(noise, seed)

    params = dict(scale=scale, octaves=octaves, persistence=persistence,
                  lacunarity=lacunarity, offset=offset)
    height = fbm(generator, shape, **params)
    if mountains > 0.0:
        height = (1.0 - mountains) * height + mountains * ridged(generator, shape, **params)
    if power != 1.0:
        height = height**power
    if island_falloff is not None:
        height = height * island_mask(shape, island_falloff)
    return np.clip(height, 0.0, 1.0)


def apply_sea_level(height: np.ndarray, sea_level: float) -> Tuple[np.ndarray, np.ndarray]:
    """Split a height map into water and land relative to a sea level.

    Parameters
    ----------
    height : numpy.ndarray
        2D array with values in ``[0, 1]``.
    sea_level : float
        Water surface height in ``[0, 1]``. Cells with ``height < sea_level``
        are water.

    Returns
    -------
    water : numpy.ndarray
        Boolean mask, ``True`` where the cell is water.
    elevation : numpy.ndarray
        Elevation above sea level rescaled to ``[0, 1]``
        (``(height - sea_level) / (1 - sea_level)`` on land, ``0`` on water).

    Raises
    ------
    TypeError
        If ``height`` is not a numeric ``numpy.ndarray`` or ``sea_level`` is
        not a real number.
    ValueError
        If ``height`` is not a non-empty 2D array in ``[0, 1]`` or
        ``sea_level`` is outside ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> from worldgen.terrain import apply_sea_level
    >>> water, elevation = apply_sea_level(np.array([[0.2, 0.6], [0.8, 1.0]]), 0.5)
    >>> water.tolist()
    [[True, False], [False, False]]
    >>> elevation.round(2).tolist()
    [[0.0, 0.2], [0.6, 1.0]]
    """
    data = check_field(height, "height")
    level = check_unit_interval(sea_level, "sea_level")
    water = data < level
    if level >= 1.0:
        return water, np.zeros_like(data)
    elevation = np.where(water, 0.0, (data - level) / (1.0 - level))
    return water, np.clip(elevation, 0.0, 1.0)


def sea_level_for_land_fraction(height: np.ndarray, land_fraction: float) -> float:
    """Find the sea level that leaves a given share of the map as land.

    Parameters
    ----------
    height : numpy.ndarray
        2D array with values in ``[0, 1]``.
    land_fraction : float
        Desired share of land cells, in ``[0, 1]``.

    Returns
    -------
    float
        Sea level (a quantile of ``height``) in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``height`` is not a numeric ``numpy.ndarray`` or ``land_fraction``
        is not a real number.
    ValueError
        If ``height`` is invalid or ``land_fraction`` is outside ``[0, 1]``.

    Examples
    --------
    >>> from worldgen.terrain import generate_heightmap, sea_level_for_land_fraction
    >>> height = generate_heightmap((64, 64), seed=1)
    >>> level = sea_level_for_land_fraction(height, 0.3)
    >>> abs(float((height >= level).mean()) - 0.3) < 0.01
    True
    """
    data = check_field(height, "height")
    fraction = check_unit_interval(land_fraction, "land_fraction")
    return float(np.quantile(data, 1.0 - fraction))


def _resolve_noise(noise: Union[str, BaseNoise], seed: int) -> BaseNoise:
    """Return a noise object from a name (using ``seed``) or pass one through."""
    if isinstance(noise, BaseNoise):
        return noise
    if not isinstance(noise, str):
        raise TypeError(f"noise must be a name or a BaseNoise instance, got {type(noise).__name__}")
    key = noise.lower()
    if key not in NOISE_TYPES:
        raise ValueError(f"unknown noise {noise!r}; choose from {sorted(NOISE_TYPES)}")
    return NOISE_TYPES[key](check_integer(seed, "seed", 0))
