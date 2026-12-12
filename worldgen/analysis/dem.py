"""Loading and resampling of real digital elevation models (DEM)."""

from __future__ import annotations

import os
from typing import Any, Optional, Tuple, Union

import numpy as np

from ._checks import check_field, check_real, check_region, check_shape

PathLike = Union[str, "os.PathLike[str]"]
_SUPPORTED = (".npy", ".csv", ".txt", ".asc", ".tif", ".tiff")


def load_dem(
    path: PathLike,
    region: Optional[Tuple[int, int, int, int]] = None,
    nodata: Optional[float] = None,
) -> np.ndarray:
    """Load a real elevation model as a 2D float array.

    Supported formats: ``.npy``, ``.csv``/``.txt`` (numeric table), ``.asc``
    (ESRI ASCII grid) and ``.tif``/``.tiff`` (GeoTIFF; needs ``rasterio`` or
    ``tifffile``). Cells equal to the no-data value (from the file header or
    the ``nodata`` argument) and NaNs are replaced by the lowest valid
    elevation, which is a reasonable choice for sea and voids.

    Parameters
    ----------
    path : str or os.PathLike
        Path of an existing file.
    region : tuple of int, optional
        ``(row_start, row_stop, col_start, col_stop)`` window to cut out.
    nodata : float, optional
        Explicit no-data value; overrides the one stored in the file.

    Returns
    -------
    numpy.ndarray
        Float64 array of elevations in the units of the file (usually metres).

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the extension is unsupported, the data are not a 2D numeric table,
        the region is invalid or there are no valid cells.
    ImportError
        For GeoTIFF files when neither ``rasterio`` nor ``tifffile`` is
        installed.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from worldgen.analysis import load_dem
    >>> path = os.path.join(tempfile.mkdtemp(), "dem.npy")
    >>> np.save(path, np.arange(12.0).reshape(3, 4))
    >>> load_dem(path).shape
    (3, 4)
    >>> load_dem(path, region=(0, 2, 1, 3)).tolist()
    [[1.0, 2.0], [5.0, 6.0]]
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or PathLike, got {type(path).__name__}")
    if nodata is not None:
        nodata = check_real(nodata, "nodata")
    path = os.fspath(path)
    ext = os.path.splitext(path)[1].lower()
    if ext not in _SUPPORTED:
        raise ValueError(f"unsupported file type {ext!r}; supported: {', '.join(_SUPPORTED)}")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    data, file_nodata = _read(path, ext)
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2 or data.size == 0:
        raise ValueError(f"DEM must be a non-empty 2D array, got shape {data.shape}")

    marker = nodata if nodata is not None else file_nodata
    invalid = ~np.isfinite(data)
    if marker is not None:
        invalid |= data == marker
    if invalid.all():
        raise ValueError("DEM contains no valid cells")
    data = np.where(invalid, data[~invalid].min(), data)

    if region is not None:
        r0, r1, c0, c1 = check_region(region, data.shape)
        data = data[r0:r1, c0:c1]
    return data


def crop_resample(
    dem: np.ndarray,
    shape: Tuple[int, int],
    region: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Cut a window out of a DEM and resample it to a given size.

    When the target is at least twice smaller, the DEM is first reduced by
    block averaging (to avoid aliasing) and then resampled bilinearly.

    Parameters
    ----------
    dem : numpy.ndarray
        2D array of finite elevations.
    shape : tuple of int
        Target ``(height, width)``.
    region : tuple of int, optional
        ``(row_start, row_stop, col_start, col_stop)`` window applied first.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape ``shape``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``dem`` is not a finite non-empty 2D array, ``shape`` has
        non-positive entries or ``region`` is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> from worldgen.analysis import crop_resample
    >>> dem = np.arange(100.0).reshape(10, 10)
    >>> crop_resample(dem, (5, 5)).shape
    (5, 5)
    >>> crop_resample(dem, (3, 4), region=(0, 5, 0, 5)).shape
    (3, 4)
    """
    data = check_field(dem, "dem", unit_range=False)
    target = check_shape(shape)
    if region is not None:
        r0, r1, c0, c1 = check_region(region, data.shape)
        data = data[r0:r1, c0:c1]
    return _bilinear(_block_reduce(data, target), target)


def _read(path: str, ext: str) -> Tuple[Any, Optional[float]]:
    """Read a file and return ``(array, nodata_or_None)``."""
    if ext == ".npy":
        return np.load(path, allow_pickle=False), None
    if ext in (".csv", ".txt"):
        try:
            return np.loadtxt(path, delimiter="," if ext == ".csv" else None), None
        except ValueError as exc:
            raise ValueError(f"{path} is not a numeric table: {exc}") from exc
    if ext == ".asc":
        return _read_ascii_grid(path)
    return _read_geotiff(path)


def _read_ascii_grid(path: str) -> Tuple[np.ndarray, Optional[float]]:
    """Read an ESRI ASCII grid (six header lines, then rows of numbers)."""
    header = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) == 2 and parts[0].replace("_", "").isalpha():
                header[parts[0].lower()] = float(parts[1])
            else:
                break
    try:
        data = np.loadtxt(path, skiprows=len(header))
    except ValueError as exc:
        raise ValueError(f"{path} is not a valid ASCII grid: {exc}") from exc
    return data, header.get("nodata_value")


def _read_geotiff(path: str) -> Tuple[np.ndarray, Optional[float]]:
    """Read the first band of a GeoTIFF with rasterio or tifffile."""
    try:
        import rasterio  # type: ignore

        with rasterio.open(path) as src:
            return src.read(1), src.nodata
    except ImportError:
        pass
    try:
        import tifffile  # type: ignore
    except ImportError as exc:
        raise ImportError("reading GeoTIFF needs 'rasterio' or 'tifffile' (pip install tifffile)") from exc
    array = np.asarray(tifffile.imread(path))
    return (array[0] if array.ndim == 3 else array), None


def _block_reduce(data: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Average integer-sized blocks if the target is >= 2x smaller."""
    fy = max(data.shape[0] // shape[0], 1)
    fx = max(data.shape[1] // shape[1], 1)
    if fy < 2 and fx < 2:
        return data
    h, w = (data.shape[0] // fy) * fy, (data.shape[1] // fx) * fx
    return data[:h, :w].reshape(h // fy, fy, w // fx, fx).mean(axis=(1, 3))


def _bilinear(data: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Bilinear resampling that maps corners to corners."""
    h, w = data.shape
    rows = np.linspace(0.0, h - 1, shape[0])
    cols = np.linspace(0.0, w - 1, shape[1])
    r0 = np.floor(rows).astype(int)
    c0 = np.floor(cols).astype(int)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    fr = (rows - r0)[:, None]
    fc = (cols - c0)[None, :]
    top = data[np.ix_(r0, c0)] * (1 - fc) + data[np.ix_(r0, c1)] * fc
    bottom = data[np.ix_(r1, c0)] * (1 - fc) + data[np.ix_(r1, c1)] * fc
    return top * (1 - fr) + bottom * fr
