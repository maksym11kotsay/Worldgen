"""Whittaker-style biome classification and legend definitions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

BIOME_LEGEND: dict[int, str] = {
    0: "ocean",
    1: "tundra",
    2: "taiga",
    3: "forest",
    4: "grassland",
    5: "desert",
    6: "savanna",
    7: "rainforest",
    8: "mountain",
    9: "snow",
}


def _validate_2d_field(arr: object, name: str) -> NDArray[np.float64]:
    """Validate that a climate or terrain field is a non-empty 2D float array."""
    if not isinstance(arr, (np.ndarray, list, tuple)):
        raise TypeError(f"{name} must be a 2D array-like object, got {arr!r}.")
    field = np.asarray(arr, dtype=np.float64)
    if field.ndim != 2 or field.shape[0] == 0 or field.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {field.shape}.")
    if not np.all(np.isfinite(field)):
        raise ValueError(f"{name} must contain only finite numeric values.")
    return field


def _validate_water_mask(water: object, shape: tuple[int, int]) -> NDArray[np.bool_]:
    """Validate that water is a boolean 2D array matching target shape."""
    if not isinstance(water, (np.ndarray, list, tuple)):
        raise TypeError(f"water must be a boolean array-like object, got {water!r}.")
    mask = np.asarray(water, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"water must be a 2D array, got shape {mask.shape}.")
    if mask.shape != shape:
        raise ValueError(f"water shape {mask.shape} must match expected shape {shape}.")
    return mask


def classify_biomes(
    height: NDArray[np.floating],
    temperature: NDArray[np.floating],
    moisture: NDArray[np.floating],
    water: NDArray[np.bool_],
) -> NDArray[np.int64]:
    """Classify cells into biome label IDs using terrain, temperature, and moisture.

    Parameters
    ----------
    height : numpy.ndarray
        2D elevation array of shape ``(H, W)``.
    temperature : numpy.ndarray
        2D temperature field of shape ``(H, W)``, typically normalized to ``[0, 1]``.
    moisture : numpy.ndarray
        2D moisture field of shape ``(H, W)``, typically normalized to ``[0, 1]``.
    water : numpy.ndarray
        Boolean 2D water mask of shape ``(H, W)`` where ``True`` indicates water.

    Returns
    -------
    numpy.ndarray
        2D label map of shape ``(H, W)`` with dtype ``int64`` whose values are keys
        in :data:`BIOME_LEGEND`.

    Raises
    ------
    TypeError
        If any input cannot be converted to the expected array type.
    ValueError
        If input arrays have mismatched shapes or non-finite values.

    Examples
    --------
    >>> import numpy as np
    >>> h = np.full((4, 4), 0.5, dtype=np.float64)
    >>> t = np.full((4, 4), 0.6, dtype=np.float64)
    >>> m = np.full((4, 4), 0.5, dtype=np.float64)
    >>> w = np.zeros((4, 4), dtype=bool)
    >>> labels = classify_biomes(h, t, m, w)
    >>> labels.shape, labels.dtype
    ((4, 4), dtype('int64'))
    """
    h_arr = _validate_2d_field(height, "height")
    temp = _validate_2d_field(temperature, "temperature")
    moist = _validate_2d_field(moisture, "moisture")

    expected_shape = h_arr.shape
    if temp.shape != expected_shape:
        raise ValueError(
            f"temperature shape {temp.shape} must match height shape {expected_shape}."
        )
    if moist.shape != expected_shape:
        raise ValueError(
            f"moisture shape {moist.shape} must match height shape {expected_shape}."
        )
    w_mask = _validate_water_mask(water, expected_shape)

    # Start with grassland as default land biome ID (4).
    biome_map = np.full(expected_shape, 4, dtype=np.int64)

    # Whittaker-like classification on land cells.
    cold = temp < 0.25
    cool = (temp >= 0.25) & (temp < 0.45)
    temperate = (temp >= 0.45) & (temp < 0.70)
    warm = temp >= 0.70

    dry = moist < 0.30
    moderate = (moist >= 0.30) & (moist < 0.65)
    wet = moist >= 0.65

    # Cold band: snow on high/very cold areas, tundra otherwise.
    biome_map = np.where(cold & (h_arr >= 0.70), 9, biome_map)  # snow
    biome_map = np.where(cold & (h_arr < 0.70), 1, biome_map)   # tundra

    # Cool band: taiga on moderate/wet, grassland when dry.
    biome_map = np.where(cool & dry, 4, biome_map)              # grassland
    biome_map = np.where(cool & ~dry, 2, biome_map)             # taiga

    # Temperate band: desert/grassland when dry, forest/rainforest when wetter.
    biome_map = np.where(temperate & dry, 4, biome_map)         # grassland
    biome_map = np.where(temperate & moderate, 3, biome_map)    # forest
    biome_map = np.where(temperate & wet, 7, biome_map)         # rainforest

    # Warm band: desert -> savanna -> rainforest by moisture.
    biome_map = np.where(warm & dry, 5, biome_map)              # desert
    biome_map = np.where(warm & moderate, 6, biome_map)         # savanna
    biome_map = np.where(warm & wet, 7, biome_map)              # rainforest

    # High-elevation alpine zones override lower-elevation land biomes.
    high_peaks = (~w_mask) & (h_arr >= 0.85)
    biome_map = np.where(high_peaks & (temp < 0.35), 9, biome_map)  # snow
    biome_map = np.where(high_peaks & (temp >= 0.35), 8, biome_map) # mountain

    # Water cells always map to ocean (0).
    biome_map = np.where(w_mask, 0, biome_map)

    return biome_map.astype(np.int64)
