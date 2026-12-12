"""Private input validators for the analysis package."""

from __future__ import annotations

import math
import numbers
from typing import Any, Tuple

import numpy as np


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


def check_unit_interval(value: Any, name: str) -> float:
    """Return ``value`` as a ``float`` in ``[0, 1]`` or raise."""
    value = check_real(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


def check_shape(shape: Any) -> Tuple[int, int]:
    """Validate a ``(height, width)`` pair of positive integers."""
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise TypeError("shape must be a (height, width) tuple of two integers")
    return check_integer(shape[0], "shape[0]", 1), check_integer(shape[1], "shape[1]", 1)


def check_field(array: Any, name: str = "height", unit_range: bool = True) -> np.ndarray:
    """Validate a non-empty 2D array of finite numbers (optionally in [0, 1])."""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(array).__name__}")
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {array.shape}")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError(f"{name} must have a real numeric dtype, got {array.dtype}")
    field = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(field)):
        raise ValueError(f"{name} must contain only finite values")
    if unit_range and (field.min() < 0.0 or field.max() > 1.0):
        raise ValueError(f"{name} values must lie in [0, 1]")
    return field


def check_mask(mask: Any, name: str = "mask") -> np.ndarray:
    """Validate a non-empty 2D boolean array."""
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(mask).__name__}")
    if mask.dtype != np.bool_:
        raise TypeError(f"{name} must have dtype bool, got {mask.dtype}")
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {mask.shape}")
    return mask


def check_region(region: Any, shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Validate ``(row_start, row_stop, col_start, col_stop)`` inside ``shape``."""
    if not isinstance(region, (tuple, list)) or len(region) != 4:
        raise TypeError("region must be (row_start, row_stop, col_start, col_stop)")
    r0, r1, c0, c1 = (check_integer(v, f"region[{i}]", 0) for i, v in enumerate(region))
    if not (r0 < r1 <= shape[0] and c0 < c1 <= shape[1]):
        raise ValueError(f"region {tuple(region)} is empty or outside the array of shape {shape}")
    return r0, r1, c0, c1
