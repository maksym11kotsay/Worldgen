"""Core building blocks of ``worldgen``: the ``World`` container, validators, decorators.

Data contract (see SPEC section 3):

* a *field* is a ``float64`` array of shape ``(H, W)`` with values in ``[0, 1]``;
* a *label map* is an integer array of shape ``(H, W)`` plus a ``{int: str}`` legend;
* a *mask* is a ``bool`` array of shape ``(H, W)``.

Other modules exchange data only through :class:`World` and plain arrays.
"""
from __future__ import annotations

import functools
import inspect
import json
from collections import OrderedDict
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

__all__ = [
    "World",
    "validate_int",
    "validate_number",
    "validate_seed",
    "validate_shape",
    "validate_field",
    "validate_label_map",
    "validate_mask",
    "validate_legend",
    "optional",
    "validate_args",
    "cache_array",
    "requires_layers",
]

MAX_SEED = 2**32 - 1
FIELD_LAYERS = ("height", "temperature", "moisture")
LABEL_LAYERS = ("biome",)
MASK_LAYERS = ("water",)
LAYER_NAMES = FIELD_LAYERS + LABEL_LAYERS + MASK_LAYERS


# --------------------------------------------------------------------------
# Validators
# --------------------------------------------------------------------------
def validate_int(
    value: Any,
    name: str = "value",
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """Check that ``value`` is an integer inside optional bounds.

    Parameters
    ----------
    value : Any
        Value to check. ``bool`` is rejected on purpose.
    name : str, optional
        Argument name used in error messages.
    minimum, maximum : int, optional
        Inclusive bounds.

    Returns
    -------
    int
        ``value`` converted to a built-in ``int``.

    Raises
    ------
    TypeError
        If ``value`` is not an integer.
    ValueError
        If ``value`` is outside the bounds.

    Examples
    --------
    >>> validate_int(3, "octaves", minimum=1)
    3
    >>> validate_int(0, "octaves", minimum=1)
    Traceback (most recent call last):
        ...
    ValueError: octaves must be >= 1, got 0
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def validate_number(
    value: Any,
    name: str = "value",
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    exclusive_minimum: bool = False,
    exclusive_maximum: bool = False,
) -> float:
    """Check that ``value`` is a finite real number inside optional bounds.

    Parameters
    ----------
    value : Any
        Value to check. ``bool`` is rejected on purpose.
    name : str, optional
        Argument name used in error messages.
    minimum, maximum : float, optional
        Bounds; inclusive unless the matching ``exclusive_*`` flag is set.
    exclusive_minimum, exclusive_maximum : bool, optional
        Make the corresponding bound exclusive.

    Returns
    -------
    float
        ``value`` converted to ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a real number.
    ValueError
        If ``value`` is NaN, infinite or outside the bounds.

    Examples
    --------
    >>> validate_number(0.5, "persistence", minimum=0, maximum=1, exclusive_minimum=True)
    0.5
    >>> validate_number(0, "scale", minimum=0, exclusive_minimum=True)
    Traceback (most recent call last):
        ...
    ValueError: scale must be > 0, got 0.0
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if minimum is not None and (value <= minimum if exclusive_minimum else value < minimum):
        op = ">" if exclusive_minimum else ">="
        raise ValueError(f"{name} must be {op} {minimum}, got {value}")
    if maximum is not None and (value >= maximum if exclusive_maximum else value > maximum):
        op = "<" if exclusive_maximum else "<="
        raise ValueError(f"{name} must be {op} {maximum}, got {value}")
    return value


def validate_seed(seed: Any, name: str = "seed") -> int:
    """Check that ``seed`` is an integer in ``[0, 2**32 - 1]``.

    Parameters
    ----------
    seed : Any
        Candidate seed.
    name : str, optional
        Argument name used in error messages.

    Returns
    -------
    int
        The seed as a built-in ``int``.

    Raises
    ------
    TypeError
        If ``seed`` is not an integer.
    ValueError
        If ``seed`` is outside the allowed range.

    Examples
    --------
    >>> validate_seed(42)
    42
    """
    return validate_int(seed, name, minimum=0, maximum=MAX_SEED)


def validate_shape(shape: Any, name: str = "shape") -> tuple[int, int]:
    """Check that ``shape`` is a pair of positive integers ``(H, W)``.

    Parameters
    ----------
    shape : Any
        A tuple or list with two items.
    name : str, optional
        Argument name used in error messages.

    Returns
    -------
    tuple of int
        ``(height, width)``.

    Raises
    ------
    TypeError
        If ``shape`` is not a tuple/list of integers.
    ValueError
        If it does not have two items or an item is < 1.

    Examples
    --------
    >>> validate_shape([32, 64])
    (32, 64)
    """
    if not isinstance(shape, (tuple, list)):
        raise TypeError(f"{name} must be a tuple or list, got {type(shape).__name__}")
    if len(shape) != 2:
        raise ValueError(f"{name} must have exactly 2 items (H, W), got {len(shape)}")
    height, width = (validate_int(v, f"{name}[{i}]", minimum=1) for i, v in enumerate(shape))
    return (height, width)


def _check_array(array: Any, shape: Optional[tuple[int, int]], name: str) -> np.ndarray:
    """Check that ``array`` is a 2D ndarray (matching ``shape`` if given)."""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(array).__name__}")
    if array.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {array.ndim}D")
    if shape is not None and array.shape != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {array.shape}")
    return array


def validate_field(
    array: Any, name: str = "field", shape: Optional[tuple[int, int]] = None
) -> np.ndarray:
    """Check a field: 2D numeric array, finite, values in ``[0, 1]``.

    Parameters
    ----------
    array : Any
        Candidate field.
    name : str, optional
        Argument name used in error messages.
    shape : tuple of int, optional
        Expected ``(H, W)``.

    Returns
    -------
    numpy.ndarray
        The field as ``float64`` (no copy if it already is).

    Raises
    ------
    TypeError
        If ``array`` is not a numeric ndarray.
    ValueError
        If it is not 2D, has the wrong shape, contains NaN/inf or leaves ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> validate_field(np.zeros((2, 3))).shape
    (2, 3)
    """
    array = _check_array(array, shape, name)
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name} must be numeric, got dtype {array.dtype}")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or inf")
    if array.size and (array.min() < 0.0 or array.max() > 1.0):
        raise ValueError(f"{name} must have values in [0, 1]")
    return array


def validate_label_map(
    labels: Any,
    name: str = "label map",
    shape: Optional[tuple[int, int]] = None,
    legend: Optional[dict[int, str]] = None,
) -> np.ndarray:
    """Check a label map: 2D integer array, optionally consistent with a legend.

    Parameters
    ----------
    labels : Any
        Candidate label map.
    name : str, optional
        Argument name used in error messages.
    shape : tuple of int, optional
        Expected ``(H, W)``.
    legend : dict, optional
        ``{label: description}``; if given, every label must be a key.

    Returns
    -------
    numpy.ndarray
        The label map as an integer array.

    Raises
    ------
    TypeError
        If ``labels`` is not an integer ndarray.
    ValueError
        If it is not 2D, has the wrong shape, has negative labels or labels missing from ``legend``.

    Examples
    --------
    >>> import numpy as np
    >>> validate_label_map(np.zeros((2, 2), dtype=int), legend={0: "ocean"}).dtype.kind
    'i'
    """
    labels = _check_array(labels, shape, name)
    if labels.dtype.kind not in "iu":
        raise TypeError(f"{name} must have an integer dtype, got {labels.dtype}")
    if labels.size:
        if legend is not None:
            unknown = set(np.unique(labels).tolist()) - set(legend)
            if unknown:
                raise ValueError(f"{name} has labels missing from the legend: {sorted(unknown)}")
        elif labels.min() < 0:
            raise ValueError(f"{name} must not contain negative labels")
    return labels


def validate_mask(
    mask: Any, name: str = "mask", shape: Optional[tuple[int, int]] = None
) -> np.ndarray:
    """Check a boolean mask of shape ``(H, W)``.

    Parameters
    ----------
    mask : Any
        Candidate mask.
    name : str, optional
        Argument name used in error messages.
    shape : tuple of int, optional
        Expected ``(H, W)``.

    Returns
    -------
    numpy.ndarray
        The mask unchanged.

    Raises
    ------
    TypeError
        If ``mask`` is not a ``bool`` ndarray.
    ValueError
        If it is not 2D or has the wrong shape.

    Examples
    --------
    >>> import numpy as np
    >>> bool(validate_mask(np.ones((2, 2), dtype=bool)).all())
    True
    """
    mask = _check_array(mask, shape, name)
    if mask.dtype != np.bool_:
        raise TypeError(f"{name} must have dtype bool, got {mask.dtype}")
    return mask


def validate_legend(legend: Any, name: str = "legend") -> dict[int, str]:
    """Check that ``legend`` maps integer labels to string names.

    Parameters
    ----------
    legend : Any
        Candidate legend.
    name : str, optional
        Argument name used in error messages.

    Returns
    -------
    dict
        A new ``{int: str}`` dictionary.

    Raises
    ------
    TypeError
        If ``legend`` is not a dict or has keys/values of the wrong type.

    Examples
    --------
    >>> validate_legend({0: "ocean", 1: "forest"})
    {0: 'ocean', 1: 'forest'}
    """
    if not isinstance(legend, dict):
        raise TypeError(f"{name} must be a dict, got {type(legend).__name__}")
    result: dict[int, str] = {}
    for key, value in legend.items():
        if not isinstance(value, str):
            raise TypeError(f"{name} values must be strings, got {type(value).__name__}")
        result[validate_int(key, f"{name} key")] = value
    return result


# --------------------------------------------------------------------------
# Decorators
# --------------------------------------------------------------------------
def optional(validator: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a validator so that ``None`` passes through unchanged.

    Parameters
    ----------
    validator : callable
        A validator with the signature ``validator(value, name)``.

    Returns
    -------
    callable
        A validator that accepts ``None`` as well.

    Examples
    --------
    >>> optional(validate_seed)(None, "seed") is None
    True
    >>> optional(validate_seed)(7, "seed")
    7
    """

    @functools.wraps(validator)
    def wrapper(value: Any, name: str = "value") -> Any:
        return None if value is None else validator(value, name)

    return wrapper


def validate_args(**checks: Callable[..., Any]) -> Callable[[Callable], Callable]:
    """Decorator factory: validate (and normalise) named arguments before the call.

    Each keyword maps an argument name to a validator called as
    ``validator(value, argument_name)``; its return value replaces the argument.

    Parameters
    ----------
    **checks : callable
        ``argument_name=validator`` pairs, e.g. ``seed=validate_seed``.

    Returns
    -------
    callable
        A decorator.

    Raises
    ------
    TypeError
        At decoration time, if a name is not a parameter of the function or a
        validator is not callable; at call time, whatever the validators raise.

    Examples
    --------
    >>> from functools import partial
    >>> @validate_args(seed=validate_seed, octaves=partial(validate_int, minimum=1))
    ... def make(seed, octaves=5):
    ...     return seed, octaves
    >>> make(1)
    (1, 5)
    >>> make(1, octaves=0)
    Traceback (most recent call last):
        ...
    ValueError: octaves must be >= 1, got 0
    """
    for arg, check in checks.items():
        if not callable(check):
            raise TypeError(f"validator for '{arg}' must be callable")

    def decorator(func: Callable) -> Callable:
        signature = inspect.signature(func)
        unknown = set(checks) - set(signature.parameters)
        if unknown:
            raise TypeError(f"{func.__name__} has no parameters: {sorted(unknown)}")

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            for arg, check in checks.items():
                bound.arguments[arg] = check(bound.arguments[arg], arg)
            return func(*bound.args, **bound.kwargs)

        return wrapper

    return decorator


def cache_array(maxsize: int = 32) -> Callable[[Callable], Callable]:
    """Decorator factory: LRU cache for functions that return a NumPy array.

    Arguments must be hashable (otherwise the call is simply not cached). A cached
    result is stored read-only and every call returns a private copy, so callers
    can modify what they get without corrupting the cache. The wrapped function
    gets ``cache_info()`` and ``cache_clear()`` helpers.

    Parameters
    ----------
    maxsize : int, optional
        Maximum number of stored arrays (>= 1).

    Returns
    -------
    callable
        A decorator.

    Raises
    ------
    TypeError
        If ``maxsize`` is not an integer, or the decorated function returns
        something other than a ``numpy.ndarray``.
    ValueError
        If ``maxsize`` < 1.

    Examples
    --------
    >>> import numpy as np
    >>> @cache_array(maxsize=2)
    ... def ramp(n):
    ...     return np.arange(n, dtype=float)
    >>> _ = ramp(3); _ = ramp(3)
    >>> ramp.cache_info()
    {'hits': 1, 'misses': 1, 'size': 1}
    """
    maxsize = validate_int(maxsize, "maxsize", minimum=1)

    def decorator(func: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
        signature = inspect.signature(func)
        store: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        stats = {"hits": 0, "misses": 0}

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> np.ndarray:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            key = tuple(bound.arguments.items())
            try:
                hash(key)
            except TypeError:  # unhashable argument: skip the cache
                return func(*args, **kwargs)
            if key in store:
                store.move_to_end(key)
                stats["hits"] += 1
                return store[key].copy()
            stats["misses"] += 1
            result = func(*args, **kwargs)
            if not isinstance(result, np.ndarray):
                raise TypeError(f"{func.__name__} must return a numpy array to be cached")
            frozen = result.copy()
            frozen.setflags(write=False)
            store[key] = frozen
            if len(store) > maxsize:
                store.popitem(last=False)
            return result

        def cache_info() -> dict[str, int]:
            """Return hit/miss counters and the current cache size."""
            return {**stats, "size": len(store)}

        def cache_clear() -> None:
            """Drop all cached arrays and reset the counters."""
            store.clear()
            stats.update(hits=0, misses=0)

        wrapper.cache_info = cache_info  # type: ignore[attr-defined]
        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
        return wrapper

    return decorator


def requires_layers(*names: str) -> Callable[[Callable], Callable]:
    """Decorator factory: require that the first argument is a ``World`` with given layers.

    Parameters
    ----------
    *names : str
        Layer names that must be present (e.g. ``"height"``, ``"water"``).

    Returns
    -------
    callable
        A decorator.

    Raises
    ------
    TypeError
        At call time, if the first argument is not a ``World``.
    ValueError
        At call time, if a required layer is missing.

    Examples
    --------
    >>> @requires_layers("height")
    ... def peak(world):
    ...     return world.height.max()
    >>> peak(World(seed=1, shape=(4, 4)))
    Traceback (most recent call last):
        ...
    ValueError: World is missing layers: height
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(world: Any, *args: Any, **kwargs: Any) -> Any:
            if not isinstance(world, World):
                raise TypeError(f"first argument must be a World, got {type(world).__name__}")
            world.require(*names)
            return func(world, *args, **kwargs)

        return wrapper

    return decorator


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------
@dataclass(eq=False)
class World:
    """A generated world: seed, size and the data layers.

    Layers are filled step by step by the other modules, so all of them are
    optional. Everything given to the constructor is validated.

    Parameters
    ----------
    seed : int
        Seed the world was generated from (``0 .. 2**32 - 1``).
    shape : tuple of int
        ``(H, W)`` of every layer.
    height, temperature, moisture : numpy.ndarray, optional
        Fields in ``[0, 1]``.
    biome : numpy.ndarray, optional
        Integer label map.
    water : numpy.ndarray, optional
        Boolean mask, ``True`` where there is water.
    sea_level : float, optional
        Height threshold of the sea, in ``[0, 1]``. Default ``0.5``.
    legend : dict, optional
        ``{label: name}`` describing ``biome``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If a value or an array shape is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> w = World(seed=42, shape=(4, 6), height=np.zeros((4, 6)))
    >>> w.has_layer("height"), w.has_layer("water")
    (True, False)
    """

    seed: int
    shape: tuple[int, int]
    height: Optional[np.ndarray] = None
    temperature: Optional[np.ndarray] = None
    moisture: Optional[np.ndarray] = None
    biome: Optional[np.ndarray] = None
    water: Optional[np.ndarray] = None
    sea_level: float = 0.5
    legend: Optional[dict[int, str]] = None

    def __post_init__(self) -> None:
        self.seed = validate_seed(self.seed)
        self.shape = validate_shape(self.shape)
        self.sea_level = validate_number(self.sea_level, "sea_level", minimum=0.0, maximum=1.0)
        if self.legend is not None:
            self.legend = validate_legend(self.legend)
        for name in LAYER_NAMES:
            value = getattr(self, name)
            if value is not None:
                self.set_layer(name, value)

    def has_layer(self, name: str) -> bool:
        """Tell whether a layer is filled in.

        Parameters
        ----------
        name : str
            One of ``height, temperature, moisture, biome, water``.

        Returns
        -------
        bool
            ``True`` if the layer is not ``None``.

        Raises
        ------
        ValueError
            If ``name`` is not a layer name.

        Examples
        --------
        >>> World(seed=1, shape=(4, 4)).has_layer("biome")
        False
        """
        if name not in LAYER_NAMES:
            raise ValueError(f"unknown layer '{name}', expected one of {LAYER_NAMES}")
        return getattr(self, name) is not None

    def set_layer(self, name: str, array: np.ndarray) -> None:
        """Validate ``array`` for the given layer and store it.

        Parameters
        ----------
        name : str
            Layer name.
        array : numpy.ndarray
            Data of shape ``self.shape``.

        Raises
        ------
        ValueError
            If ``name`` is unknown or the data is invalid.
        TypeError
            If the data has the wrong type.

        Examples
        --------
        >>> import numpy as np
        >>> w = World(seed=1, shape=(2, 2))
        >>> w.set_layer("water", np.zeros((2, 2), dtype=bool))
        >>> w.has_layer("water")
        True
        """
        if name not in LAYER_NAMES:
            raise ValueError(f"unknown layer '{name}', expected one of {LAYER_NAMES}")
        if name in FIELD_LAYERS:
            checked = validate_field(array, name, self.shape)
        elif name in MASK_LAYERS:
            checked = validate_mask(array, name, self.shape)
        else:
            checked = validate_label_map(array, name, self.shape, self.legend)
        setattr(self, name, checked)

    def require(self, *names: str) -> None:
        """Make sure the given layers are present.

        Parameters
        ----------
        *names : str
            Layer names.

        Raises
        ------
        ValueError
            If any of them is missing.

        Examples
        --------
        >>> World(seed=1, shape=(4, 4)).require("height")
        Traceback (most recent call last):
            ...
        ValueError: World is missing layers: height
        """
        missing = [n for n in names if not self.has_layer(n)]
        if missing:
            raise ValueError(f"World is missing layers: {', '.join(missing)}")

    def biome_fractions(self) -> dict[Any, float]:
        """Share of the map covered by each biome label.

        Returns
        -------
        dict
            ``{name_or_label: fraction}``; names come from ``legend`` when set.

        Raises
        ------
        ValueError
            If the ``biome`` layer is missing.

        Examples
        --------
        >>> import numpy as np
        >>> w = World(seed=1, shape=(2, 2), biome=np.array([[0, 0], [0, 1]]),
        ...           legend={0: "ocean", 1: "forest"})
        >>> w.biome_fractions()
        {'ocean': 0.75, 'forest': 0.25}
        """
        self.require("biome")
        labels, counts = np.unique(self.biome, return_counts=True)
        total = counts.sum()
        names = self.legend or {}
        return {names.get(int(k), int(k)): float(c / total) for k, c in zip(labels, counts)}

    def copy(self) -> "World":
        """Return an independent deep copy.

        Returns
        -------
        World
            A new world with copied arrays.

        Examples
        --------
        >>> w = World(seed=1, shape=(2, 2))
        >>> w.copy() is w
        False
        """
        layers = {n: (None if getattr(self, n) is None else getattr(self, n).copy()) for n in LAYER_NAMES}
        return World(self.seed, self.shape, sea_level=self.sea_level,
                     legend=None if self.legend is None else dict(self.legend), **layers)

    def save(self, path: "str | Path") -> Path:
        """Save the world to a compressed ``.npz`` file.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination; ``.npz`` is appended by NumPy if missing.

        Returns
        -------
        pathlib.Path
            The path that was passed in.

        Examples
        --------
        >>> import tempfile, os
        >>> w = World(seed=3, shape=(2, 2))
        >>> p = w.save(os.path.join(tempfile.mkdtemp(), "w.npz"))
        >>> World.load(p).seed
        3
        """
        path = Path(path)
        meta = {"seed": self.seed, "shape": list(self.shape), "sea_level": self.sea_level,
                "legend": None if self.legend is None else {str(k): v for k, v in self.legend.items()}}
        layers = {n: getattr(self, n) for n in LAYER_NAMES if self.has_layer(n)}
        np.savez_compressed(path, meta=json.dumps(meta), **layers)
        return path

    @classmethod
    def load(cls, path: "str | Path") -> "World":
        """Load a world written by :meth:`save`.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the ``.npz`` file.

        Returns
        -------
        World
            The restored world.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.

        Examples
        --------
        >>> World.load("missing.npz")
        Traceback (most recent call last):
            ...
        FileNotFoundError: [Errno 2] No such file or directory: 'missing.npz'
        """
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            layers = {n: data[n] for n in LAYER_NAMES if n in data.files}
        legend = meta["legend"]
        if legend is not None:
            legend = {int(k): v for k, v in legend.items()}
        return cls(meta["seed"], tuple(meta["shape"]), sea_level=meta["sea_level"],
                   legend=legend, **layers)
