"""Colour palettes and colormaps used by the renderers.

Biome colours are looked up *by name* (``"forest"``, ``"desert"`` ...), so this
module needs no knowledge of the numeric labels chosen by the climate module:
it only reads the ``{label: name}`` legend that travels with the label map.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..core import validate_field, validate_legend, validate_number

__all__ = [
    "BIOME_COLORS",
    "list_colormaps",
    "apply_colormap",
    "terrain_colors",
    "biome_palette",
    "palette_to_lut",
]

RGB = tuple[int, int, int]

BIOME_COLORS: dict[str, RGB] = {
    "deep_ocean": (20, 50, 120),
    "ocean": (38, 86, 160),
    "beach": (233, 219, 160),
    "tundra": (170, 182, 170),
    "taiga": (47, 105, 86),
    "forest": (44, 130, 64),
    "grassland": (136, 176, 76),
    "desert": (232, 200, 120),
    "savanna": (190, 176, 84),
    "rainforest": (14, 98, 52),
    "mountain": (118, 112, 106),
    "snow": (245, 248, 250),
}

# Colours for biome names that are not in BIOME_COLORS.
_FALLBACK_COLORS: list[RGB] = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
]

_GRADIENTS: dict[str, list[tuple[float, RGB]]] = {
    "gray": [(0.0, (0, 0, 0)), (1.0, (255, 255, 255))],
    "heat": [(0.0, (49, 54, 149)), (0.25, (116, 173, 209)), (0.5, (255, 255, 191)),
             (0.75, (244, 109, 67)), (1.0, (165, 0, 38))],
    "moisture": [(0.0, (222, 184, 120)), (0.5, (120, 190, 120)), (1.0, (20, 80, 170))],
}
_WATER_STOPS: list[tuple[float, RGB]] = [(0.0, (20, 50, 120)), (1.0, (70, 135, 205))]
_LAND_STOPS: list[tuple[float, RGB]] = [
    (0.0, (233, 219, 160)), (0.12, (70, 150, 70)), (0.4, (120, 130, 70)),
    (0.65, (130, 115, 95)), (0.85, (155, 150, 145)), (1.0, (250, 250, 250)),
]


def _interpolate(values: np.ndarray, stops: Sequence[tuple[float, RGB]]) -> np.ndarray:
    """Map values in [0, 1] through colour stops to a uint8 RGB array."""
    xs = [s[0] for s in stops]
    channels = [np.interp(values, xs, [s[1][c] for s in stops]) for c in range(3)]
    return np.rint(np.stack(channels, axis=-1)).astype(np.uint8)


def list_colormaps() -> list[str]:
    """List the names accepted by :func:`apply_colormap`.

    Returns
    -------
    list of str
        Sorted colormap names.

    Examples
    --------
    >>> list_colormaps()
    ['gray', 'heat', 'moisture']
    """
    return sorted(_GRADIENTS)


def apply_colormap(field: np.ndarray, cmap: str = "gray") -> np.ndarray:
    """Colour a field with a named colormap.

    Parameters
    ----------
    field : numpy.ndarray
        Field of shape ``(H, W)`` with values in ``[0, 1]``.
    cmap : str, optional
        One of :func:`list_colormaps`.

    Returns
    -------
    numpy.ndarray
        ``uint8`` image of shape ``(H, W, 3)``.

    Raises
    ------
    TypeError
        If ``field`` is not a numeric array or ``cmap`` is not a string.
    ValueError
        If ``field`` is invalid or ``cmap`` is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> apply_colormap(np.array([[0.0, 1.0]]), "gray").tolist()
    [[[0, 0, 0], [255, 255, 255]]]
    """
    field = validate_field(field, "field")
    if not isinstance(cmap, str):
        raise TypeError(f"cmap must be a string, got {type(cmap).__name__}")
    if cmap not in _GRADIENTS:
        raise ValueError(f"unknown colormap '{cmap}', expected one of {list_colormaps()}")
    return _interpolate(field, _GRADIENTS[cmap])


def terrain_colors(height: np.ndarray, sea_level: float = 0.5) -> np.ndarray:
    """Colour a height field: blue gradient below the sea, land gradient above.

    Parameters
    ----------
    height : numpy.ndarray
        Height field of shape ``(H, W)`` in ``[0, 1]``.
    sea_level : float, optional
        Height of the sea surface in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        ``uint8`` image of shape ``(H, W, 3)``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``height`` is not a valid field or ``sea_level`` is outside ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> terrain_colors(np.array([[0.1, 0.9]]), sea_level=0.5).shape
    (1, 2, 3)
    """
    height = validate_field(height, "height")
    sea_level = validate_number(sea_level, "sea_level", minimum=0.0, maximum=1.0)
    zeros = np.zeros_like(height)
    t_water = np.divide(height, sea_level, out=zeros.copy(), where=sea_level > 0)
    t_land = np.divide(height - sea_level, 1.0 - sea_level, out=zeros.copy(), where=sea_level < 1)
    rgb = _interpolate(np.clip(t_land, 0.0, 1.0), _LAND_STOPS)
    water = height < sea_level
    rgb[water] = _interpolate(np.clip(t_water, 0.0, 1.0), _WATER_STOPS)[water]
    return rgb


def _normalise_name(name: str) -> str:
    """Lower-case a biome name and replace spaces/hyphens with underscores."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def biome_palette(legend: dict[int, str]) -> dict[int, RGB]:
    """Build a ``{label: colour}`` palette for a biome legend.

    Names are matched case-insensitively against :data:`BIOME_COLORS`; unknown
    names get distinct fallback colours so the map stays readable.

    Parameters
    ----------
    legend : dict
        ``{label: biome_name}``.

    Returns
    -------
    dict
        ``{label: (r, g, b)}``.

    Raises
    ------
    TypeError
        If ``legend`` is not a ``{int: str}`` dictionary.

    Examples
    --------
    >>> biome_palette({0: "Ocean", 1: "forest"})[1]
    (44, 130, 64)
    """
    legend = validate_legend(legend)
    palette: dict[int, RGB] = {}
    unknown = 0
    for label in sorted(legend):
        key = _normalise_name(legend[label])
        if key in BIOME_COLORS:
            palette[label] = BIOME_COLORS[key]
        else:
            palette[label] = _FALLBACK_COLORS[unknown % len(_FALLBACK_COLORS)]
            unknown += 1
    return palette


def palette_to_lut(palette: dict[int, Any]) -> np.ndarray:
    """Turn a ``{label: colour}`` palette into a lookup table.

    ``lut[label_map]`` then colours a whole label map in one vectorised step.
    Labels without a colour stay black.

    Parameters
    ----------
    palette : dict
        ``{non_negative_int: (r, g, b)}`` with channel values in ``0..255``.

    Returns
    -------
    numpy.ndarray
        ``uint8`` array of shape ``(max_label + 1, 3)``.

    Raises
    ------
    TypeError
        If the palette or a colour has the wrong type.
    ValueError
        If the palette is empty, a label is negative or a colour is invalid.

    Examples
    --------
    >>> palette_to_lut({0: (0, 0, 255), 2: (255, 0, 0)}).tolist()
    [[0, 0, 255], [0, 0, 0], [255, 0, 0]]
    """
    if not isinstance(palette, dict):
        raise TypeError(f"palette must be a dict, got {type(palette).__name__}")
    if not palette:
        raise ValueError("palette must not be empty")
    size = 0
    for label, color in palette.items():
        if isinstance(label, bool) or not isinstance(label, (int, np.integer)):
            raise TypeError(f"palette labels must be integers, got {type(label).__name__}")
        if label < 0:
            raise ValueError(f"palette labels must be >= 0, got {label}")
        if not isinstance(color, (tuple, list, np.ndarray)) or len(color) != 3:
            raise TypeError(f"colour for label {label} must be an (r, g, b) triple")
        if any(isinstance(c, bool) or not isinstance(c, (int, np.integer)) or not 0 <= c <= 255 for c in color):
            raise ValueError(f"colour for label {label} must have integer channels in 0..255")
        size = max(size, int(label) + 1)
    lut = np.zeros((size, 3), dtype=np.uint8)
    for label, color in palette.items():
        lut[int(label)] = color
    return lut
