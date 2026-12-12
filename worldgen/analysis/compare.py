"""Comparison of generated terrain with real data and parameter fitting."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from worldgen.noise import BaseNoise
from worldgen.terrain import generate_heightmap, normalize, sea_level_for_land_fraction

from ._checks import check_field, check_integer, check_real
from .metrics import (
    box_counting_dimension,
    elevation_histogram,
    slope_map,
    spectral_exponent,
)

_SCALAR_METRICS = (
    "contour_level",
    "mean_height",
    "std_height",
    "mean_slope",
    "spectral_exponent",
    "coastline_dimension",
)


def compare_terrains(
    real: np.ndarray,
    generated: np.ndarray,
    land_fraction: float = 0.5,
    bins: int = 20,
) -> pd.DataFrame:
    """Compare a real and a generated terrain with several statistics.

    Both maps are min-max normalised to ``[0, 1]`` and must have the same
    shape (use :func:`worldgen.analysis.crop_resample` for the real one). The
    coastline metric is measured on the contour that leaves ``land_fraction``
    of the map above it, so it also works for DEMs without any sea.

    Parameters
    ----------
    real, generated : numpy.ndarray
        2D arrays of finite numbers with the same shape, at least 32 x 32.
    land_fraction : float, default 0.5
        Share of the map above the contour used as "coastline", in ``(0, 1)``.
    bins : int, default 20
        Number of bins for the height histogram, >= 1.

    Returns
    -------
    pandas.DataFrame
        Index: metric names. Columns: ``real``, ``generated``, ``abs_diff``.
        The last row, ``histogram_l1``, holds the half L1 distance between the
        two height histograms (0 = identical, 1 = disjoint) in ``abs_diff``
        and NaN in the other columns.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the arrays are invalid, differ in shape, are smaller than 32 x 32
        or ``land_fraction`` is outside ``(0, 1)``.

    Examples
    --------
    >>> from worldgen.terrain import generate_heightmap
    >>> from worldgen.analysis import compare_terrains
    >>> a = generate_heightmap((64, 64), seed=1)
    >>> b = generate_heightmap((64, 64), seed=2)
    >>> table = compare_terrains(a, b)
    >>> list(table.columns)
    ['real', 'generated', 'abs_diff']
    >>> 'coastline_dimension' in table.index
    True
    """
    real_d, real_h, gen_d, gen_h = _describe_pair(real, generated, land_fraction, bins)
    table = pd.DataFrame(
        {
            "real": [real_d[name] for name in _SCALAR_METRICS],
            "generated": [gen_d[name] for name in _SCALAR_METRICS],
        },
        index=list(_SCALAR_METRICS),
    )
    table["abs_diff"] = (table["real"] - table["generated"]).abs()
    table.loc["histogram_l1"] = [np.nan, np.nan, _histogram_l1(real_h, gen_h)]
    return table


def terrain_distance(
    real: np.ndarray,
    generated: np.ndarray,
    land_fraction: float = 0.5,
    bins: int = 20,
) -> float:
    """Single number measuring how different two terrains look statistically.

    It is the mean of five terms: relative differences of the standard
    deviation of heights, mean slope, spectral exponent and coastline
    dimension, plus the half L1 distance of the height histograms. Zero means
    identical statistics.

    Parameters
    ----------
    real, generated, land_fraction, bins
        Same as in :func:`compare_terrains`.

    Returns
    -------
    float
        Non-negative distance.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the arrays are invalid or differ in shape, or a parameter is out
        of range.

    Examples
    --------
    >>> from worldgen.terrain import generate_heightmap
    >>> from worldgen.analysis import terrain_distance
    >>> a = generate_heightmap((64, 64), seed=1)
    >>> terrain_distance(a, a)
    0.0
    """
    real_d, real_h, gen_d, gen_h = _describe_pair(real, generated, land_fraction, bins)
    return _distance(real_d, real_h, gen_d, gen_h)


@dataclass(frozen=True)
class FitResult:
    """Outcome of :func:`fit_noise_params`.

    Attributes
    ----------
    params : dict
        Best ``scale``, ``octaves``, ``persistence`` and ``power`` (plus
        ``noise`` and ``lacunarity`` as used), ready to pass to ``generate_heightmap``.
    distance : float
        Mean :func:`terrain_distance` of the best parameters over all seeds.
    trials : pandas.DataFrame
        Every tried combination with its distance, best first.
    """

    params: Dict[str, Union[str, float, int]]
    distance: float
    trials: pd.DataFrame


def fit_noise_params(
    real: np.ndarray,
    seeds: Sequence[int] = (0, 1, 2),
    noise: str = "perlin",
    scales: Sequence[float] = (16.0, 32.0, 64.0, 128.0),
    octaves_options: Sequence[int] = (3, 4, 5, 6),
    persistences: Sequence[float] = (0.35, 0.5, 0.65),
    powers: Sequence[float] = (0.75, 1.0, 1.5, 2.0),
    lacunarity: float = 2.0,
    land_fraction: float = 0.5,
    bins: int = 20,
) -> FitResult:
    """Choose generator parameters that make fBm terrain resemble a real DEM.

    A grid search generates a height map of the same shape as ``real`` for
    every combination of ``scales``, ``octaves_options``, ``persistences``
    and ``powers`` (the height-redistribution exponent), and keeps the one with the smallest
    :func:`terrain_distance`. Distances are averaged over several seeds so
    that the result does not depend on one lucky random field.

    Parameters
    ----------
    real : numpy.ndarray
        2D array of finite elevations, at least 32 x 32 (resample large DEMs
        first, e.g. to 128 x 128, to keep the search fast).
    seeds : sequence of int, default (0, 1, 2)
        Non-negative seeds to average over; at least one.
    noise : {"perlin", "simplex"}, default "perlin"
        Noise algorithm.
    scales, octaves_options, persistences, powers : sequences
        Candidate values (non-empty); each is validated by
        :func:`worldgen.terrain.generate_heightmap`.
    lacunarity : float, default 2.0
        Fixed frequency multiplier, >= 1.
    land_fraction : float, default 0.5
        See :func:`compare_terrains`.
    bins : int, default 20
        Number of histogram bins.

    Returns
    -------
    FitResult
        Best parameters, their distance and the table of all trials.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``real`` is invalid or too small, a candidate list is empty, or a
        candidate value is out of range.

    Examples
    --------
    >>> from worldgen.terrain import generate_heightmap
    >>> from worldgen.analysis import fit_noise_params
    >>> target = generate_heightmap((48, 48), seed=9, scale=24.0, octaves=3)
    >>> result = fit_noise_params(target, seeds=(0,), scales=(12.0, 24.0),
    ...                           octaves_options=(2, 3), persistences=(0.5,),
    ...                           powers=(1.0,))
    >>> sorted(result.params)
    ['lacunarity', 'noise', 'octaves', 'persistence', 'power', 'scale']
    >>> len(result.trials)
    4
    """
    data = check_field(real, "real", unit_range=False)
    seeds = _non_empty(seeds, "seeds")
    scales = _non_empty(scales, "scales")
    octaves_options = _non_empty(octaves_options, "octaves_options")
    persistences = _non_empty(persistences, "persistences")
    powers = _non_empty(powers, "powers")
    seeds = [check_integer(s, "seed", 0) for s in seeds]
    if isinstance(noise, BaseNoise) or not isinstance(noise, str):
        raise TypeError("noise must be a name ('perlin' or 'simplex') for fitting")
    check_real(lacunarity, "lacunarity")

    real_d, real_h = _describe(data, land_fraction, bins)
    rows = []
    grid = itertools.product(scales, octaves_options, persistences, powers)
    for scale, octaves, persistence, power in grid:
        total = 0.0
        for seed in seeds:
            height = generate_heightmap(
                data.shape, seed, noise=noise, scale=scale, octaves=octaves,
                persistence=persistence, lacunarity=lacunarity, power=power,
            )
            gen_d, gen_h = _describe(height, land_fraction, bins)
            total += _distance(real_d, real_h, gen_d, gen_h)
        rows.append((scale, octaves, persistence, power, total / len(seeds)))

    trials = pd.DataFrame(rows, columns=["scale", "octaves", "persistence", "power", "distance"])
    trials = trials.sort_values("distance", kind="stable").reset_index(drop=True)
    best = trials.iloc[0]
    params = {
        "noise": noise,
        "scale": float(best["scale"]),
        "octaves": int(best["octaves"]),
        "persistence": float(best["persistence"]),
        "power": float(best["power"]),
        "lacunarity": float(lacunarity),
    }
    return FitResult(params=params, distance=float(best["distance"]), trials=trials)


# --------------------------------------------------------------------------- #
# Private helpers
# --------------------------------------------------------------------------- #
def _non_empty(values: Sequence, name: str) -> list:
    """Return ``values`` as a list; it must be a non-empty list or tuple."""
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(values).__name__}")
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty")
    return list(values)


def _describe(field: np.ndarray, land_fraction: float, bins: int) -> Tuple[Dict[str, float], np.ndarray]:
    """Scalar metrics and height histogram of a (min-max normalised) terrain."""
    fraction = check_real(land_fraction, "land_fraction")
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"land_fraction must be in (0, 1), got {fraction}")
    bins = check_integer(bins, "bins", 1)
    if min(field.shape) < 32:
        raise ValueError("terrain must be at least 32 x 32 cells")
    height = normalize(field)
    level = sea_level_for_land_fraction(height, fraction)
    metrics = {
        "contour_level": level,
        "mean_height": float(height.mean()),
        "std_height": float(height.std()),
        "mean_slope": float(slope_map(height).mean()),
        "spectral_exponent": spectral_exponent(height),
        "coastline_dimension": box_counting_dimension(height >= level),
    }
    return metrics, elevation_histogram(height, bins)[0]


def _describe_pair(real, generated, land_fraction, bins):
    """Validate two terrains and describe both."""
    real = check_field(real, "real", unit_range=False)
    generated = check_field(generated, "generated", unit_range=False)
    if real.shape != generated.shape:
        raise ValueError(
            f"real and generated must have the same shape, got {real.shape} and {generated.shape}"
        )
    return (*_describe(real, land_fraction, bins), *_describe(generated, land_fraction, bins))


def _histogram_l1(first: np.ndarray, second: np.ndarray) -> float:
    """Half L1 distance between two histograms that each sum to 1."""
    return float(0.5 * np.abs(first - second).sum())


def _distance(real_d, real_h, gen_d, gen_h) -> float:
    """Mean of five normalised differences (see :func:`terrain_distance`)."""
    terms = [
        abs(real_d[key] - gen_d[key]) / max(abs(real_d[key]), 1e-12)
        for key in ("std_height", "mean_slope", "spectral_exponent", "coastline_dimension")
    ]
    terms.append(_histogram_l1(real_h, gen_h))
    return float(np.mean(terms))
