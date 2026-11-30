"""Fractal noise: fBm (fractional Brownian motion) and ridged noise."""

from __future__ import annotations

from typing import Iterator, Sequence, Tuple

import numpy as np

from ._base import (
    BaseNoise,
    check_integer,
    check_offset,
    check_positive_real,
    check_real,
    check_shape,
)

# Per-octave shift (in lattice units) so that octaves do not all share the
# same origin, where every gradient noise is exactly zero.
_OCTAVE_SHIFT = (37.31, 91.17)


def _validate(
    noise: BaseNoise,
    shape: Tuple[int, int],
    scale: float,
    octaves: int,
    persistence: float,
    lacunarity: float,
    offset: Sequence[float],
) -> Tuple[Tuple[int, int], float, int, float, float, Tuple[float, float]]:
    """Validate the common fractal arguments and return them normalised."""
    if not isinstance(noise, BaseNoise):
        raise TypeError(f"noise must be a BaseNoise instance, got {type(noise).__name__}")
    shape = check_shape(shape)
    scale = check_positive_real(scale, "scale")
    octaves = check_integer(octaves, "octaves", 1)
    persistence = check_real(persistence, "persistence")
    if not 0.0 < persistence <= 1.0:
        raise ValueError(f"persistence must be in (0, 1], got {persistence}")
    lacunarity = check_real(lacunarity, "lacunarity")
    if lacunarity < 1.0:
        raise ValueError(f"lacunarity must be >= 1, got {lacunarity}")
    return shape, scale, octaves, persistence, lacunarity, check_offset(offset)


def _layers(
    noise: BaseNoise,
    shape: Tuple[int, int],
    scale: float,
    octaves: int,
    persistence: float,
    lacunarity: float,
    offset: Tuple[float, float],
) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield ``(amplitude, layer)`` for every octave (inputs already valid)."""
    amplitude = 1.0
    for k in range(octaves):
        shifted = (offset[0] + k * _OCTAVE_SHIFT[0], offset[1] + k * _OCTAVE_SHIFT[1])
        yield amplitude, noise.grid(shape, scale / lacunarity**k, shifted)
        amplitude *= persistence


def octave_layers(
    noise: BaseNoise,
    shape: Tuple[int, int],
    scale: float,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    offset: Sequence[float] = (0.0, 0.0),
) -> Iterator[Tuple[float, np.ndarray]]:
    """Lazily generate the individual octaves of a fractal noise.

    Useful for visualising how octaves add up to the final terrain.

    Parameters
    ----------
    noise : BaseNoise
        Noise generator (e.g. ``PerlinNoise``) used for every octave.
    shape : tuple of int
        ``(height, width)`` in pixels.
    scale : float
        Size of the first (largest) octave's cell in pixels, > 0.
    octaves : int, default 5
        Number of layers, >= 1.
    persistence : float, default 0.5
        Amplitude multiplier between octaves, in ``(0, 1]``.
    lacunarity : float, default 2.0
        Frequency multiplier between octaves, >= 1.
    offset : tuple of float, default (0.0, 0.0)
        Shift of the whole field in lattice units.

    Yields
    ------
    tuple of (float, numpy.ndarray)
        The amplitude weight of the octave and its layer in ``[0, 1]``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is out of range. Arguments are checked immediately,
        not on the first ``next()``.

    Examples
    --------
    >>> from worldgen.noise import PerlinNoise, octave_layers
    >>> layers = octave_layers(PerlinNoise(1), (8, 8), scale=8.0, octaves=3)
    >>> [amplitude for amplitude, _ in layers]
    [1.0, 0.5, 0.25]
    """
    args = _validate(noise, shape, scale, octaves, persistence, lacunarity, offset)
    return _layers(noise, *args)


def fbm(
    noise: BaseNoise,
    shape: Tuple[int, int],
    scale: float,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    offset: Sequence[float] = (0.0, 0.0),
) -> np.ndarray:
    """Fractional Brownian motion: a weighted sum of noise octaves.

    Octave ``k`` has frequency ``lacunarity**k`` and amplitude
    ``persistence**k``. The result is divided by the sum of amplitudes, so it
    stays in ``[0, 1]`` without being stretched to min/max (which would make
    neighbouring tiles incompatible).

    Parameters
    ----------
    noise : BaseNoise
        Noise generator used for every octave.
    shape : tuple of int
        ``(height, width)`` in pixels.
    scale : float
        Cell size of the first octave in pixels, > 0.
    octaves : int, default 5
        Number of octaves, >= 1.
    persistence : float, default 0.5
        Amplitude multiplier per octave, in ``(0, 1]``. Lower is smoother.
    lacunarity : float, default 2.0
        Frequency multiplier per octave, >= 1.
    offset : tuple of float, default (0.0, 0.0)
        Shift of the field in lattice units.

    Returns
    -------
    numpy.ndarray
        Array of shape ``shape`` with values in ``[0, 1]``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is out of range.

    Notes
    -----
    Keep ``scale / lacunarity**(octaves - 1)`` at about 2 pixels or more,
    otherwise the finest octaves alias.

    Examples
    --------
    >>> from worldgen.noise import PerlinNoise, fbm
    >>> height = fbm(PerlinNoise(42), (64, 64), scale=32.0, octaves=4)
    >>> height.shape
    (64, 64)
    >>> bool(height.min() >= 0.0 and height.max() <= 1.0)
    True
    """
    return _combine(noise, shape, scale, octaves, persistence, lacunarity, offset, None)


def ridged(
    noise: BaseNoise,
    shape: Tuple[int, int],
    scale: float,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    offset: Sequence[float] = (0.0, 0.0),
    sharpness: float = 2.0,
) -> np.ndarray:
    """Ridged multifractal-style noise that forms mountain ridges.

    Every octave is folded as ``1 - |2n - 1|`` (peaks where the base noise
    crosses its middle value) and raised to ``sharpness``, then octaves are
    summed as in :func:`fbm`.

    Parameters
    ----------
    noise, shape, scale, octaves, persistence, lacunarity, offset
        Same as in :func:`fbm`.
    sharpness : float, default 2.0
        Exponent applied to each folded octave, > 0. Larger gives thinner
        ridges.

    Returns
    -------
    numpy.ndarray
        Array of shape ``shape`` with values in ``[0, 1]``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is out of range.

    Examples
    --------
    >>> from worldgen.noise import SimplexNoise, ridged
    >>> mountains = ridged(SimplexNoise(3), (32, 32), scale=16.0, octaves=3)
    >>> mountains.shape
    (32, 32)
    """
    sharpness = check_positive_real(sharpness, "sharpness")
    return _combine(noise, shape, scale, octaves, persistence, lacunarity, offset, sharpness)


def _combine(noise, shape, scale, octaves, persistence, lacunarity, offset, sharpness):
    """Sum octaves (optionally ridge-folded) and normalise to [0, 1]."""
    args = _validate(noise, shape, scale, octaves, persistence, lacunarity, offset)
    total = np.zeros(args[0], dtype=np.float64)
    weight = 0.0
    for amplitude, layer in _layers(noise, *args):
        if sharpness is not None:
            layer = (1.0 - np.abs(2.0 * layer - 1.0)) ** sharpness
        total += amplitude * layer
        weight += amplitude
    return np.clip(total / weight, 0.0, 1.0)
