"""Static rendering: world panels, fields and image files.

All ``render_*`` functions return plain ``uint8`` RGB arrays of shape
``(H, W, 3)``; :func:`save_image` writes them to disk.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
from PIL import Image

from ..core import World, validate_field, validate_int, validate_number
from .colormaps import apply_colormap, biome_palette, palette_to_lut, terrain_colors

__all__ = ["hillshade", "shade_rgb", "render_field", "render_world", "to_image", "save_image"]

PANELS = ("biome", "height", "temperature", "moisture", "water")


def _check_rgb(array: Any, name: str) -> np.ndarray:
    """Check that ``array`` is a uint8 image of shape (H, W, 3)."""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(array).__name__}")
    if array.dtype != np.uint8:
        raise TypeError(f"{name} must have dtype uint8, got {array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {array.shape}")
    return array


def hillshade(
    height: np.ndarray,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    z_factor: float = 20.0,
) -> np.ndarray:
    """Compute relief shading (how brightly each cell is lit).

    Parameters
    ----------
    height : numpy.ndarray
        Height field of shape ``(H, W)`` in ``[0, 1]``.
    azimuth : float, optional
        Direction of the light in degrees clockwise from north (default 315, north-west).
    altitude : float, optional
        Height of the light above the horizon in degrees (0..90).
    z_factor : float, optional
        Vertical exaggeration; heights are in ``[0, 1]`` so slopes are tiny without it.

    Returns
    -------
    numpy.ndarray
        Field in ``[0, 1]``; flat ground equals ``sin(altitude)``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``height`` is invalid or an angle/factor is out of range.

    Examples
    --------
    >>> import numpy as np
    >>> round(float(hillshade(np.zeros((4, 4)))[0, 0]), 3)
    0.707
    """
    height = validate_field(height, "height")
    azimuth = validate_number(azimuth, "azimuth", minimum=0.0, maximum=360.0)
    altitude = validate_number(altitude, "altitude", minimum=0.0, maximum=90.0)
    z_factor = validate_number(z_factor, "z_factor", minimum=0.0)
    az, alt = np.radians(azimuth), np.radians(altitude)
    if min(height.shape) < 2:  # no gradient can be computed
        return np.full(height.shape, np.sin(alt))
    dy, dx = np.gradient(height * z_factor)
    # Light vector in (east, south, up) coordinates; rows grow southwards.
    lx, ly, lz = np.sin(az) * np.cos(alt), -np.cos(az) * np.cos(alt), np.sin(alt)
    shade = (-dx * lx - dy * ly + lz) / np.sqrt(dx**2 + dy**2 + 1.0)
    return np.clip(shade, 0.0, 1.0)


def shade_rgb(
    rgb: np.ndarray,
    height: np.ndarray,
    *,
    strength: float = 1.0,
    mask: Optional[np.ndarray] = None,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    z_factor: float = 20.0,
) -> np.ndarray:
    """Darken/lighten an RGB image according to the relief.

    Parameters
    ----------
    rgb : numpy.ndarray
        ``uint8`` image of shape ``(H, W, 3)``.
    height : numpy.ndarray
        Height field of shape ``(H, W)``.
    strength : float, optional
        Effect strength; ``0`` leaves the image unchanged.
    mask : numpy.ndarray, optional
        Boolean ``(H, W)`` array; only ``True`` cells are shaded (e.g. land).
    azimuth, altitude, z_factor : float, optional
        Light settings, see :func:`hillshade`.

    Returns
    -------
    numpy.ndarray
        Shaded ``uint8`` image.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If shapes do not match or a value is out of range.

    Examples
    --------
    >>> import numpy as np
    >>> img = np.full((3, 3, 3), 100, dtype=np.uint8)
    >>> shade_rgb(img, np.zeros((3, 3))).tolist() == img.tolist()
    True
    """
    rgb = _check_rgb(rgb, "rgb")
    height = validate_field(height, "height", shape=rgb.shape[:2])
    strength = validate_number(strength, "strength", minimum=0.0)
    if mask is not None:
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
            raise TypeError("mask must be a boolean numpy array")
        if mask.shape != rgb.shape[:2]:
            raise ValueError(f"mask must have shape {rgb.shape[:2]}, got {mask.shape}")
    light = hillshade(height, azimuth, altitude, z_factor)
    factor = 1.0 + strength * (light - np.sin(np.radians(altitude)))
    if mask is not None:
        factor = np.where(mask, factor, 1.0)
    return np.rint(np.clip(rgb * factor[..., None], 0, 255)).astype(np.uint8)


def render_field(field: np.ndarray, cmap: str = "gray") -> np.ndarray:
    """Render a single field as a coloured image.

    Parameters
    ----------
    field : numpy.ndarray
        Field of shape ``(H, W)`` in ``[0, 1]``.
    cmap : str, optional
        Colormap name, see :func:`worldgen.render.colormaps.list_colormaps`.

    Returns
    -------
    numpy.ndarray
        ``uint8`` image of shape ``(H, W, 3)``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``field`` is invalid or ``cmap`` is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> render_field(np.zeros((2, 5)), "heat").shape
    (2, 5, 3)
    """
    return apply_colormap(field, cmap)


def _land_mask(world: World) -> np.ndarray:
    """Return the boolean mask of non-water cells of ``world``."""
    if world.has_layer("water"):
        return ~world.water
    return world.height >= world.sea_level


def _panel(world: World, name: str, shade: bool) -> np.ndarray:
    """Render one named panel of ``world``."""
    if name == "biome":
        world.require("biome")
        legend = world.legend or {int(k): str(k) for k in np.unique(world.biome)}
        rgb = palette_to_lut(biome_palette(legend))[world.biome]
    elif name == "height":
        world.require("height")
        rgb = terrain_colors(world.height, world.sea_level)
    elif name == "temperature":
        world.require("temperature")
        return apply_colormap(world.temperature, "heat")
    elif name == "moisture":
        world.require("moisture")
        return apply_colormap(world.moisture, "moisture")
    else:  # water
        world.require("water")
        return np.where(world.water[..., None], np.uint8(38), np.uint8(210)).repeat(3, axis=2).astype(np.uint8)
    if shade and world.has_layer("height"):
        rgb = shade_rgb(rgb, world.height, strength=0.8, mask=_land_mask(world))
    return rgb


def render_world(
    world: World,
    show: Union[str, Sequence[str]] = ("biome", "height"),
    *,
    shade: bool = True,
    gap: int = 4,
) -> np.ndarray:
    """Render selected layers of a world, side by side.

    Parameters
    ----------
    world : World
        The world to draw.
    show : str or sequence of str, optional
        Panels from ``"biome"``, ``"height"``, ``"temperature"``, ``"moisture"``,
        ``"water"``, drawn left to right.
    shade : bool, optional
        Add relief shading to the ``biome`` and ``height`` panels (needs ``height``).
    gap : int, optional
        Width in pixels of the dark separator between panels.

    Returns
    -------
    numpy.ndarray
        ``uint8`` image of shape ``(H, W * n_panels + gap * (n_panels - 1), 3)``.

    Raises
    ------
    TypeError
        If ``world`` is not a ``World`` or ``show`` has the wrong type.
    ValueError
        If ``show`` is empty/unknown or a needed layer is missing.

    Examples
    --------
    >>> import numpy as np
    >>> w = World(seed=1, shape=(4, 6), height=np.zeros((4, 6)))
    >>> render_world(w, show="height").shape
    (4, 6, 3)
    >>> render_world(w, show=("height", "height"), gap=2).shape
    (4, 14, 3)
    """
    if not isinstance(world, World):
        raise TypeError(f"world must be a World, got {type(world).__name__}")
    names = (show,) if isinstance(show, str) else show
    if not isinstance(names, (tuple, list)):
        raise TypeError(f"show must be a string or a sequence of strings, got {type(show).__name__}")
    if not names:
        raise ValueError("show must contain at least one panel")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"panel names must be strings, got {type(name).__name__}")
        if name not in PANELS:
            raise ValueError(f"unknown panel '{name}', expected one of {PANELS}")
    gap = validate_int(gap, "gap", minimum=0)
    panels = [_panel(world, name, bool(shade)) for name in names]
    pieces: list[np.ndarray] = []
    for index, panel in enumerate(panels):
        if index and gap:
            pieces.append(np.full((panel.shape[0], gap, 3), 30, dtype=np.uint8))
        pieces.append(panel)
    return np.concatenate(pieces, axis=1)


def to_image(array: np.ndarray, scale: int = 1) -> Image.Image:
    """Convert an RGB array to a Pillow image, enlarging pixels without blur.

    Parameters
    ----------
    array : numpy.ndarray
        ``uint8`` image of shape ``(H, W, 3)``.
    scale : int, optional
        Integer enlargement factor (nearest neighbour), ``>= 1``.

    Returns
    -------
    PIL.Image.Image
        The image, ``scale`` times larger in both directions.

    Raises
    ------
    TypeError
        If ``array`` is not a uint8 array or ``scale`` is not an integer.
    ValueError
        If ``array`` has the wrong shape or ``scale`` < 1.

    Examples
    --------
    >>> import numpy as np
    >>> to_image(np.zeros((2, 3, 3), dtype=np.uint8), scale=4).size
    (12, 8)
    """
    array = _check_rgb(array, "array")
    scale = validate_int(scale, "scale", minimum=1)
    image = Image.fromarray(array)
    if scale > 1:
        image = image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
    return image


def save_image(array: np.ndarray, path: Union[str, Path], scale: int = 1) -> Path:
    """Save an RGB array as an image file (the format follows the extension; use ``.png``).

    Parameters
    ----------
    array : numpy.ndarray
        ``uint8`` image of shape ``(H, W, 3)``.
    path : str or pathlib.Path
        Destination file.
    scale : int, optional
        Integer enlargement factor, see :func:`to_image`.

    Returns
    -------
    pathlib.Path
        The written path.

    Raises
    ------
    TypeError
        If ``path`` or another argument has the wrong type.
    ValueError
        If the array/scale is invalid or the extension is not a known image format.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> import numpy as np, tempfile, os
    >>> p = save_image(np.zeros((2, 2, 3), dtype=np.uint8), os.path.join(tempfile.mkdtemp(), "a.png"))
    >>> p.suffix
    '.png'
    """
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be a string or Path, got {type(path).__name__}")
    path = Path(path)
    to_image(array, scale).save(path)
    return path
