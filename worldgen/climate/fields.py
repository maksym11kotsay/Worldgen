"""Climate scalar field generators for temperature and moisture."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt, gaussian_filter


def _validate_2d_float_array(arr: object, name: str) -> NDArray[np.float64]:
    """Validate that input is a non-empty 2D numeric array and convert to float64."""
    if not isinstance(arr, (np.ndarray, list, tuple)):
        raise TypeError(f"{name} must be a 2D array-like object, got {arr!r}.")
    array = np.asarray(arr, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numeric values.")
    return array


def _validate_bool_mask(mask: object, shape: tuple[int, int], name: str) -> NDArray[np.bool_]:
    """Validate that water mask is a boolean 2D array matching target shape."""
    if not isinstance(mask, (np.ndarray, list, tuple)):
        raise TypeError(f"{name} must be a boolean array-like object, got {mask!r}.")
    bool_mask = np.asarray(mask, dtype=bool)
    if bool_mask.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {bool_mask.shape}.")
    if bool_mask.shape != shape:
        raise ValueError(
            f"{name} shape {bool_mask.shape} must match height shape {shape}."
        )
    return bool_mask


def _validate_non_negative_float(value: object, name: str) -> float:
    """Validate that a numeric parameter is a non-negative finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a non-negative number, got {value!r}.")
    num = float(value)
    if np.isnan(num) or np.isinf(num) or num < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}.")
    return num


def _validate_seed(seed: object) -> int | None:
    """Validate that seed is an integer or None."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int or None, got {seed!r}.")
    return int(seed)


def _smooth_noise(
    shape: tuple[int, int],
    seed: int | None,
    sigma: float = 6.0,
) -> NDArray[np.float64]:
    """Generate a smooth normalized [0, 1] noise layer using seeded Gaussian filtering."""
    rng = np.random.default_rng(seed)
    raw = rng.random(shape, dtype=np.float64)
    smoothed = gaussian_filter(raw, sigma=sigma, mode="nearest")
    min_val = float(smoothed.min())
    max_val = float(smoothed.max())
    if max_val - min_val < 1e-12:
        return np.full(shape, 0.5, dtype=np.float64)
    return ((smoothed - min_val) / (max_val - min_val)).astype(np.float64)


def temperature_field(
    height: NDArray[np.floating],
    latitude_weight: float = 0.5,
    altitude_weight: float = 0.5,
    noise_amplitude: float = 0.05,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Compute a normalized ``[0, 1]`` temperature field from latitude, altitude, and noise.

    Temperature decreases with distance from the equator (row center) and drops as
    ``height`` increases, keeping strict monotonicity with respect to ``height``
    when ``noise_amplitude == 0``.

    Parameters
    ----------
    height : numpy.ndarray
        2D elevation array of shape ``(H, W)``.
    latitude_weight : float, default=0.5
        Non-negative weight controlling latitudinal gradient strength.
    altitude_weight : float, default=0.5
        Non-negative weight ``k`` controlling temperature drop with higher ``height``.
    noise_amplitude : float, default=0.05
        Non-negative amplitude of the seeded noise perturbation.
    seed : int or None, default=None
        Seed for deterministic noise generation.

    Returns
    -------
    numpy.ndarray
        2D array of shape ``(H, W)`` with dtype ``float64`` and values in ``[0.0, 1.0]``.

    Raises
    ------
    TypeError
        If any parameter has an invalid type.
    ValueError
        If array shapes are invalid or weights/amplitudes are negative or non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> h = np.zeros((8, 8), dtype=np.float64)
    >>> t = temperature_field(h, noise_amplitude=0.0, seed=42)
    >>> t.shape, t.dtype
    ((8, 8), dtype('float64'))
    """
    h_arr = _validate_2d_float_array(height, "height")
    lat_w = _validate_non_negative_float(latitude_weight, "latitude_weight")
    alt_w = _validate_non_negative_float(altitude_weight, "altitude_weight")
    noise_amp = _validate_non_negative_float(noise_amplitude, "noise_amplitude")
    valid_seed = _validate_seed(seed)

    rows, cols = h_arr.shape
    # Latitude profile peaks near the middle row (equator) in [0, 1].
    if rows == 1:
        lat_profile = np.ones((1, cols), dtype=np.float64)
    else:
        y_norm = np.linspace(-1.0, 1.0, rows, dtype=np.float64)
        equator_factor = 1.0 - np.abs(y_norm)
        lat_profile = np.broadcast_to(equator_factor[:, None], (rows, cols)).copy()

    if noise_amp > 0.0:
        noise = _smooth_noise((rows, cols), seed=valid_seed, sigma=max(1.0, min(rows, cols) / 8.0))
        centered_noise = noise - 0.5
    else:
        centered_noise = np.zeros((rows, cols), dtype=np.float64)

    # Subtract altitude penalty directly so higher elevation lowers temperature monotonically
    # when noise_amplitude == 0.
    raw_temp = (
        0.5
        + lat_w * (lat_profile - 0.5)
        - alt_w * h_arr
        + noise_amp * centered_noise
    )
    return np.clip(raw_temp, 0.0, 1.0).astype(np.float64)


def moisture_field(
    height: NDArray[np.floating],
    water: NDArray[np.bool_],
    seed: int | None = None,
    distance_decay: float = 0.08,
    noise_weight: float = 0.35,
    altitude_drying: float = 0.2,
) -> NDArray[np.float64]:
    """Compute a normalized ``[0, 1]`` moisture field from water proximity and noise.

    Cells closer to water bodies receive higher moisture, modulated by an
    independent seeded noise layer and mild high-altitude drying.

    Parameters
    ----------
    height : numpy.ndarray
        2D elevation array of shape ``(H, W)``.
    water : numpy.ndarray
        Boolean 2D array of shape ``(H, W)`` where ``True`` marks water cells.
    seed : int or None, default=None
        Seed for the independent moisture noise layer.
    distance_decay : float, default=0.08
        Non-negative decay rate controlling how fast moisture falls with distance from water.
    noise_weight : float, default=0.35
        Non-negative blend weight of the noise layer in ``[0.0, 1.0]``.
    altitude_drying : float, default=0.2
        Non-negative drying factor applied at higher elevations.

    Returns
    -------
    numpy.ndarray
        2D array of shape ``(H, W)`` with dtype ``float64`` and values in ``[0.0, 1.0]``.

    Raises
    ------
    TypeError
        If arguments have invalid types.
    ValueError
        If shapes mismatch or parameters are negative or non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> h = np.zeros((6, 6), dtype=np.float64)
    >>> w = np.zeros((6, 6), dtype=bool)
    >>> w[0, :] = True
    >>> m = moisture_field(h, w, seed=42)
    >>> m.shape, m.dtype
    ((6, 6), dtype('float64'))
    """
    h_arr = _validate_2d_float_array(height, "height")
    w_mask = _validate_bool_mask(water, h_arr.shape, "water")
    valid_seed = _validate_seed(seed)
    decay = _validate_non_negative_float(distance_decay, "distance_decay")
    n_weight = _validate_non_negative_float(noise_weight, "noise_weight")
    dry_factor = _validate_non_negative_float(altitude_drying, "altitude_drying")

    if np.any(w_mask):
        # distance_transform_edt computes Euclidean distance to nearest True pixel.
        dist_to_water = distance_transform_edt(~w_mask).astype(np.float64)
        proximity = np.exp(-decay * dist_to_water)
    else:
        proximity = np.full(h_arr.shape, 0.35, dtype=np.float64)

    noise_seed = None if valid_seed is None else valid_seed + 10_003
    noise_layer = _smooth_noise(
        h_arr.shape,
        seed=noise_seed,
        sigma=max(1.0, min(h_arr.shape[0], h_arr.shape[1]) / 7.0),
    )

    clamped_weight = min(1.0, n_weight)
    blended = (1.0 - clamped_weight) * proximity + clamped_weight * noise_layer
    moisture = blended - dry_factor * np.clip(h_arr, 0.0, 1.0)
    moisture = np.where(w_mask, 1.0, moisture)
    return np.clip(moisture, 0.0, 1.0).astype(np.float64)
