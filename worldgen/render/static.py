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

__all__ = ["hillshade", "shade_rgb", "render_field", "render_world", "to_image", "save_image",
           "plot_comparison", "save_figure", "relief_image"]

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


def relief_image(field: np.ndarray) -> np.ndarray:
    """Draw a height array as a shaded relief picture (no sea).

    The array is min-max normalised, coloured with the land gradient and lit
    from the north-west, so valleys and ridges are easy to see.

    Parameters
    ----------
    field : numpy.ndarray
        2D array of heights (any finite values, e.g. metres).

    Returns
    -------
    numpy.ndarray
        ``uint8`` image of shape ``(H, W, 3)``.

    Raises
    ------
    TypeError
        If ``field`` is not a numeric ndarray.
    ValueError
        If ``field`` is not 2D or contains NaN/inf.

    Examples
    --------
    >>> import numpy as np
    >>> relief_image(np.arange(16.0).reshape(4, 4)).shape
    (4, 4, 3)
    """
    if not isinstance(field, np.ndarray) or field.dtype.kind not in "fiu":
        raise TypeError("field must be a numeric numpy array")
    if field.ndim != 2:
        raise ValueError(f"field must be 2D, got {field.ndim}D")
    if not np.isfinite(field).all():
        raise ValueError("field contains NaN or inf")
    field = field.astype(np.float64)
    low, high = float(field.min()), float(field.max())
    unit = (field - low) / (high - low) if high > low else np.zeros_like(field)
    return shade_rgb(terrain_colors(unit, 0.0), unit, strength=1.2, z_factor=40.0)


def plot_comparison(
    real: np.ndarray,
    generated: np.ndarray,
    *,
    titles: tuple[str, str] = ("Real terrain", "Generated terrain"),
    bins: int = 20,
):
    """Draw a real and a generated terrain side by side with their statistics.

    The figure has two rows: both maps and the elevation histograms on top; the
    slope distributions, the radial power spectra and a table of metric
    differences (from :func:`worldgen.analysis.compare.compare_terrains`) below.
    Both terrains are min-max normalised, so only their *shape* is compared.

    Parameters
    ----------
    real, generated : numpy.ndarray
        2D height arrays of the same shape (any finite values).
    titles : tuple of str, optional
        Labels of the two terrains.
    bins : int, optional
        Number of histogram bins.

    Returns
    -------
    matplotlib.figure.Figure
        The figure; show it with ``plt.show()`` or save it with :func:`save_figure`.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the arrays are not 2D, differ in shape, contain NaN/inf, or are so small
        or flat (constant) that the statistics cannot be computed.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> fig = plot_comparison(rng.random((32, 32)), rng.random((32, 32)))
    >>> len(fig.axes)
    6
    >>> import matplotlib.pyplot as plt; plt.close(fig)
    """
    from matplotlib import pyplot as plt

    from ..analysis import elevation_histogram, power_spectrum, slope_distribution, slope_map
    from ..analysis.compare import compare_terrains

    arrays = []
    for name, array in (("real", real), ("generated", generated)):
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name} must be a numpy array, got {type(array).__name__}")
        if array.ndim != 2:
            raise ValueError(f"{name} must be 2D, got {array.ndim}D")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or inf")
        arrays.append(array.astype(np.float64))
    if arrays[0].shape != arrays[1].shape:
        raise ValueError(f"shapes differ: {arrays[0].shape} vs {arrays[1].shape}")
    if not (isinstance(titles, (tuple, list)) and len(titles) == 2 and all(isinstance(t, str) for t in titles)):
        raise TypeError("titles must be a pair of strings")
    bins = validate_int(bins, "bins", minimum=2)

    unit = []
    for array in arrays:
        low, high = array.min(), array.max()
        unit.append((array - low) / (high - low) if high > low else np.zeros_like(array))
    colors = ("#2b6cb0", "#dd6b20")
    # Common slope range (99th percentile), so steep terrain is not lumped into the last bin.
    max_slope = float(max(np.percentile(slope_map(f), 99) for f in unit)) or 0.05

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for ax, array, title in zip(axes[0, :2], arrays, titles):
        ax.imshow(relief_image(array))
        ax.set_title(title)
        ax.axis("off")

    for field, label, color in zip(unit, titles, colors):
        freq, edges = elevation_histogram(field, bins)
        axes[0, 2].stairs(freq, edges, label=label, color=color, linewidth=1.8)
        freq, edges = slope_distribution(field, bins, max_slope)
        axes[1, 0].stairs(freq, edges, label=label, color=color, linewidth=1.8)
        f, power = power_spectrum(field)
        axes[1, 1].loglog(f, power, label=label, color=color, linewidth=1.8)
    axes[0, 2].set(title="Elevation histogram", xlabel="normalised height", ylabel="share of cells")
    axes[1, 0].set(title="Slope distribution", xlabel="slope magnitude", ylabel="share of cells")
    axes[1, 1].set(title="Radial power spectrum", xlabel="frequency (cycles / cell)", ylabel="power")
    for ax in (axes[0, 2], axes[1, 0], axes[1, 1]):
        ax.legend()
        ax.grid(alpha=0.3)

    table = compare_terrains(arrays[0], arrays[1], bins=bins)
    cells = [[name] + ["-" if np.isnan(v) else f"{v:.3g}" for v in row]
             for name, row in zip(table.index, table[["real", "generated", "abs_diff"]].to_numpy())]
    ax = axes[1, 2]
    ax.axis("off")
    shown = ax.table(cellText=cells, colLabels=["metric", "real", "generated", "|diff|"], loc="center")
    shown.auto_set_font_size(False)
    shown.set_fontsize(8)
    shown.scale(1.0, 1.35)
    ax.set_title("Metric differences")
    fig.tight_layout()
    return fig


def save_figure(fig, path: Union[str, Path], dpi: int = 120) -> Path:
    """Save a matplotlib figure to an image file and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    path : str or pathlib.Path
        Destination file (``.png`` recommended).
    dpi : int, optional
        Resolution in dots per inch, ``>= 20``.

    Returns
    -------
    pathlib.Path
        The written path.

    Raises
    ------
    TypeError
        If ``fig`` is not a figure or ``path`` has the wrong type.
    ValueError
        If ``dpi`` is out of range.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> import numpy as np, tempfile, os
    >>> rng = np.random.default_rng(0)
    >>> fig = plot_comparison(rng.random((32, 32)), rng.random((32, 32)))
    >>> save_figure(fig, os.path.join(tempfile.mkdtemp(), "c.png")).suffix
    '.png'
    """
    from matplotlib import pyplot as plt
    from matplotlib.figure import Figure

    if not isinstance(fig, Figure):
        raise TypeError(f"fig must be a matplotlib Figure, got {type(fig).__name__}")
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be a string or Path, got {type(path).__name__}")
    dpi = validate_int(dpi, "dpi", minimum=20)
    path = Path(path)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
