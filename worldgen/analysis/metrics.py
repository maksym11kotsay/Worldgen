"""Statistical descriptors of a terrain: heights, slopes, spectrum, coastline."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ._checks import check_field, check_integer, check_mask, check_positive_real, check_unit_interval


def elevation_histogram(height: np.ndarray, bins: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Distribution of heights as fractions of cells per bin on ``[0, 1]``.

    Parameters
    ----------
    height : numpy.ndarray
        2D array with values in ``[0, 1]``.
    bins : int, default 20
        Number of equal-width bins, >= 1.

    Returns
    -------
    fractions : numpy.ndarray
        Share of cells in each bin; sums to 1.
    edges : numpy.ndarray
        Bin edges, length ``bins + 1``.

    Raises
    ------
    TypeError
        If ``height`` is not a numeric ``numpy.ndarray`` or ``bins`` is not
        an integer.
    ValueError
        If ``height`` is invalid or ``bins < 1``.

    Examples
    --------
    >>> import numpy as np
    >>> from worldgen.analysis import elevation_histogram
    >>> fractions, edges = elevation_histogram(np.array([[0.1, 0.2], [0.8, 0.9]]), bins=2)
    >>> fractions.tolist()
    [0.5, 0.5]
    """
    data = check_field(height, "height")
    bins = check_integer(bins, "bins", 1)
    counts, edges = np.histogram(data, bins=bins, range=(0.0, 1.0))
    return counts / data.size, edges


def land_fraction(height: np.ndarray, sea_level: float) -> float:
    """Share of cells at or above ``sea_level``.

    Parameters
    ----------
    height : numpy.ndarray
        2D array with values in ``[0, 1]``.
    sea_level : float
        Water level in ``[0, 1]``.

    Returns
    -------
    float
        Fraction of land cells in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``height`` is not a numeric ``numpy.ndarray`` or ``sea_level`` is
        not a real number.
    ValueError
        If ``height`` is invalid or ``sea_level`` is outside ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> from worldgen.analysis import land_fraction
    >>> land_fraction(np.array([[0.1, 0.6], [0.7, 0.9]]), 0.5)
    0.75
    """
    data = check_field(height, "height")
    level = check_unit_interval(sea_level, "sea_level")
    return float((data >= level).mean())


def slope_map(height: np.ndarray) -> np.ndarray:
    """Gradient magnitude of the height map (height units per cell).

    Parameters
    ----------
    height : numpy.ndarray
        2D array with values in ``[0, 1]`` of at least 2 x 2 cells.

    Returns
    -------
    numpy.ndarray
        Non-negative array with the same shape as ``height``.

    Raises
    ------
    TypeError
        If ``height`` is not a numeric ``numpy.ndarray``.
    ValueError
        If ``height`` is invalid or smaller than 2 x 2.

    Examples
    --------
    >>> import numpy as np
    >>> from worldgen.analysis import slope_map
    >>> ramp = np.tile(np.linspace(0.0, 1.0, 11), (11, 1))
    >>> bool(np.allclose(slope_map(ramp), 0.1))
    True
    """
    data = check_field(height, "height")
    if min(data.shape) < 2:
        raise ValueError("height must be at least 2 x 2 cells")
    grad_y, grad_x = np.gradient(data)
    return np.hypot(grad_x, grad_y)


def slope_distribution(
    height: np.ndarray, bins: int = 20, max_slope: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Histogram of slope magnitudes on ``[0, max_slope]``.

    Slopes above ``max_slope`` fall into the last bin, so histograms of
    different terrains with the same arguments are directly comparable.

    Parameters
    ----------
    height : numpy.ndarray
        2D array with values in ``[0, 1]`` of at least 2 x 2 cells.
    bins : int, default 20
        Number of bins, >= 1.
    max_slope : float, default 0.05
        Upper bound of the histogram range, > 0.

    Returns
    -------
    fractions : numpy.ndarray
        Share of cells per bin; sums to 1.
    edges : numpy.ndarray
        Bin edges, length ``bins + 1``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``height`` is invalid, ``bins < 1`` or ``max_slope <= 0``.

    Examples
    --------
    >>> import numpy as np
    >>> from worldgen.analysis import slope_distribution
    >>> ramp = np.tile(np.linspace(0.0, 1.0, 11), (11, 1))
    >>> fractions, _ = slope_distribution(ramp, bins=4, max_slope=0.4)
    >>> float(fractions.sum())
    1.0
    """
    bins = check_integer(bins, "bins", 1)
    max_slope = check_positive_real(max_slope, "max_slope")
    slopes = np.minimum(slope_map(height), max_slope)
    counts, edges = np.histogram(slopes, bins=bins, range=(0.0, max_slope))
    return counts / slopes.size, edges


def power_spectrum(height: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Radially averaged power spectrum of a height map.

    The mean is removed and a Hann window reduces edge leakage (real terrain
    is not periodic). Power is averaged over rings of equal spatial
    frequency.

    Parameters
    ----------
    height : numpy.ndarray
        2D array with values in ``[0, 1]`` of at least 8 x 8 cells.

    Returns
    -------
    frequency : numpy.ndarray
        Ring centres in cycles per cell, in ``(0, 0.5]``.
    power : numpy.ndarray
        Mean spectral power in each ring (arbitrary units).

    Raises
    ------
    TypeError
        If ``height`` is not a numeric ``numpy.ndarray``.
    ValueError
        If ``height`` is invalid or smaller than 8 x 8.

    Examples
    --------
    >>> from worldgen.analysis import power_spectrum
    >>> from worldgen.terrain import generate_heightmap
    >>> freq, power = power_spectrum(generate_heightmap((64, 64), seed=1))
    >>> freq.shape == power.shape
    True
    """
    data = check_field(height, "height")
    rows, cols = data.shape
    if min(rows, cols) < 8:
        raise ValueError("height must be at least 8 x 8 cells")
    window = np.outer(np.hanning(rows), np.hanning(cols))
    spectrum = np.abs(np.fft.fft2((data - data.mean()) * window)) ** 2 / np.sum(window**2)
    radius = np.hypot(np.fft.fftfreq(rows)[:, None], np.fft.fftfreq(cols)[None, :])

    n_bins = min(rows, cols) // 2
    edges = np.linspace(0.0, 0.5, n_bins + 1)
    index = np.digitize(radius.ravel(), edges) - 1
    keep = (index >= 0) & (index < n_bins)
    counts = np.bincount(index[keep], minlength=n_bins)
    sums = np.bincount(index[keep], weights=spectrum.ravel()[keep], minlength=n_bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    filled = counts > 0
    return centres[filled], sums[filled] / counts[filled]


def spectral_exponent(height: np.ndarray, fmin: float = 0.02, fmax: float = 0.25) -> float:
    """Slope of the power spectrum in log-log coordinates.

    Natural terrain has ``power ~ f**beta`` with ``beta`` about ``-2H - 2``
    (``H`` is the Hurst exponent), so smoother terrain gives a more negative
    value.

    Parameters
    ----------
    height : numpy.ndarray
        2D array with values in ``[0, 1]`` of at least 8 x 8 cells.
    fmin, fmax : float, default 0.02 and 0.25
        Frequency range (cycles per cell) used for the fit, ``0 < fmin < fmax``.

    Returns
    -------
    float
        The fitted exponent ``beta`` (negative for natural terrain).

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``height`` is invalid, the range is not ``0 < fmin < fmax`` or
        fewer than three spectrum rings fall inside it.

    Examples
    --------
    >>> from worldgen.analysis import spectral_exponent
    >>> from worldgen.terrain import generate_heightmap
    >>> beta = spectral_exponent(generate_heightmap((128, 128), seed=1))
    >>> beta < 0
    True
    """
    fmin = check_positive_real(fmin, "fmin")
    fmax = check_positive_real(fmax, "fmax")
    if fmin >= fmax:
        raise ValueError(f"fmin must be < fmax, got {fmin} and {fmax}")
    freq, power = power_spectrum(height)
    use = (freq >= fmin) & (freq <= fmax) & (power > 0)
    if use.sum() < 3:
        raise ValueError("fewer than 3 spectrum rings in [fmin, fmax]; widen the range or use a larger map")
    return float(np.polyfit(np.log(freq[use]), np.log(power[use]), 1)[0])


def box_counting_dimension(mask: np.ndarray) -> float:
    """Fractal (box-counting) dimension of the boundary of a binary mask.

    The boundary is the set of ``True`` cells that touch a ``False`` cell
    (map borders do not count).
    Boxes of size 2, 4, 8, ... cover it; ``N(s) ~ s**(-D)`` and ``D`` is the
    fitted slope. A smooth coast gives about 1, a very rugged one approaches 2.

    Parameters
    ----------
    mask : numpy.ndarray
        2D boolean array (e.g. land mask) of at least 32 x 32 cells.

    Returns
    -------
    float
        Estimated dimension, typically in ``[1, 2]``.

    Raises
    ------
    TypeError
        If ``mask`` is not a boolean ``numpy.ndarray``.
    ValueError
        If ``mask`` is not 2D, is smaller than 32 x 32 or has no boundary.

    Examples
    --------
    >>> import numpy as np
    >>> from worldgen.analysis import box_counting_dimension
    >>> coast = np.zeros((64, 64), dtype=bool)
    >>> coast[:, :32] = True  # a perfectly straight shoreline
    >>> round(box_counting_dimension(coast), 1)
    1.0
    """
    data = check_mask(mask)
    if min(data.shape) < 32:
        raise ValueError("mask must be at least 32 x 32 cells")
    # One-cell-thick boundary: True cells with a False 4-neighbour. Edge
    # padding keeps the map border itself from counting as a coastline.
    padded = np.pad(data, 1, mode="edge")
    inside = (
        padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
        & padded[1:-1, :-2] & padded[1:-1, 2:]
    )
    edge = data & ~inside
    if not edge.any():
        raise ValueError("mask has no boundary (all cells are equal)")

    sizes, counts = [], []
    size, limit = 2, min(data.shape) // 4
    while size <= limit:
        pad_r, pad_c = -edge.shape[0] % size, -edge.shape[1] % size
        padded = np.pad(edge, ((0, pad_r), (0, pad_c)))
        boxes = padded.reshape(padded.shape[0] // size, size, padded.shape[1] // size, size)
        sizes.append(size)
        counts.append(boxes.any(axis=(1, 3)).sum())
        size *= 2
    return float(np.polyfit(np.log(1.0 / np.array(sizes)), np.log(counts), 1)[0])
