"""Analysis of terrain: real DEM loading, statistics and generator fitting."""

from .compare import FitResult, compare_terrains, fit_noise_params, terrain_distance
from .dem import crop_resample, load_dem
from .metrics import (
    box_counting_dimension,
    elevation_histogram,
    land_fraction,
    power_spectrum,
    slope_distribution,
    slope_map,
    spectral_exponent,
)

__all__ = [
    "load_dem",
    "crop_resample",
    "elevation_histogram",
    "land_fraction",
    "slope_map",
    "slope_distribution",
    "power_spectrum",
    "spectral_exponent",
    "box_counting_dimension",
    "compare_terrains",
    "terrain_distance",
    "fit_noise_params",
    "FitResult",
]
