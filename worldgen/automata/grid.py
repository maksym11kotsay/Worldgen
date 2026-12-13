"""Grid data structure for cellular automata simulations."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

BoundaryMode = Literal["wrap", "wall"]


class Grid:
    """2D state grid for cellular automata with configurable boundary handling.

    Parameters
    ----------
    shape : tuple[int, int]
        Grid dimensions ``(height, width)`` with positive integers.
    boundary : {"wrap", "wall"}, default="wrap"
        Boundary behavior when querying neighboring cells outside the grid.
    dtype : np.dtype[np.integer], default=np.int64
        Integer NumPy data type used to store cell states.

    Returns
    -------
    Grid
        Initialized grid instance filled with zeros.

    Raises
    ------
    TypeError
        If ``shape`` is not a tuple of two integers or ``boundary`` is not a string.
    ValueError
        If ``shape`` dimensions are not positive or ``boundary`` is unsupported.

    Examples
    --------
    >>> grid = Grid((10, 10), boundary="wrap")
    >>> grid.shape
    (10, 10)
    """

    _VALID_BOUNDARIES = ("wrap", "wall")

    def __init__(
        self,
        shape: tuple[int, int],
        boundary: BoundaryMode = "wrap",
        dtype: type[np.integer] | np.dtype = np.int64,
    ) -> None:
        self._validate_shape(shape)
        self._validate_boundary(boundary)

        resolved_dtype = np.dtype(dtype)
        if not np.issubdtype(resolved_dtype, np.integer):
            raise TypeError(f"dtype must be an integer type, got {resolved_dtype!r}.")

        self._shape: tuple[int, int] = (int(shape[0]), int(shape[1]))
        self._boundary: BoundaryMode = boundary
        self.cells: NDArray[np.integer] = np.zeros(self._shape, dtype=resolved_dtype)

    @property
    def shape(self) -> tuple[int, int]:
        """Return grid dimensions as ``(height, width)``."""
        return self._shape

    @property
    def boundary(self) -> BoundaryMode:
        """Return boundary condition mode (``'wrap'`` or ``'wall'``)."""
        return self._boundary

    @staticmethod
    def _validate_shape(shape: object) -> None:
        """Validate that shape is a 2-tuple of positive integers."""
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise TypeError(f"shape must be a tuple of (height, width), got {shape!r}.")
        height, width = shape
        if (
            isinstance(height, bool)
            or isinstance(width, bool)
            or not isinstance(height, (int, np.integer))
            or not isinstance(width, (int, np.integer))
        ):
            raise TypeError(f"shape dimensions must be integers, got {shape!r}.")
        if int(height) <= 0 or int(width) <= 0:
            raise ValueError(f"shape dimensions must be positive, got {shape!r}.")

    @classmethod
    def _validate_boundary(cls, boundary: object) -> None:
        """Validate that boundary mode is either 'wrap' or 'wall'."""
        if not isinstance(boundary, str):
            raise TypeError(f"boundary must be a str, got {boundary!r}.")
        if boundary not in cls._VALID_BOUNDARIES:
            raise ValueError(
                f"boundary must be one of {cls._VALID_BOUNDARIES}, got {boundary!r}."
            )

    def copy(self) -> Grid:
        """Return a deep copy of this grid preserving state, shape, and boundary mode.

        Returns
        -------
        Grid
            Cloned grid instance with an independent cell array.

        Raises
        ------
        RuntimeError
            If the underlying cell array cannot be copied.

        Examples
        --------
        >>> g1 = Grid((4, 4))
        >>> g2 = g1.copy()
        >>> g2.cells[0, 0] = 1
        >>> int(g1.cells[0, 0])
        0
        """
        cloned = Grid(self._shape, boundary=self._boundary, dtype=self.cells.dtype)
        cloned.cells = self.cells.copy()
        return cloned

    def randomize(
        self,
        seed: int | None = None,
        p_active: float = 0.5,
        active_value: int = 1,
        inactive_value: int = 0,
    ) -> Grid:
        """Fill the grid deterministically using a seeded random generator.

        Parameters
        ----------
        seed : int or None, default=None
            Seed for NumPy's ``default_rng`` to guarantee reproducible output.
        p_active : float, default=0.5
            Probability of assigning ``active_value`` to each cell, in ``[0.0, 1.0]``.
        active_value : int, default=1
            Value assigned when a cell is selected as active.
        inactive_value : int, default=0
            Value assigned when a cell is not active.

        Returns
        -------
        Grid
            Self, after updating ``self.cells`` in place.

        Raises
        ------
        TypeError
            If ``seed`` or state values are invalid types, or ``p_active`` is not numeric.
        ValueError
            If ``p_active`` is outside ``[0.0, 1.0]``.

        Examples
        --------
        >>> g = Grid((5, 5), boundary="wall").randomize(seed=42, p_active=0.4)
        >>> g.cells.shape
        (5, 5)
        """
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
        ):
            raise TypeError(f"seed must be an int or None, got {seed!r}.")
        if isinstance(p_active, bool) or not isinstance(p_active, (int, float, np.number)):
            raise TypeError(f"p_active must be a float in [0.0, 1.0], got {p_active!r}.")
        p_val = float(p_active)
        if not (0.0 <= p_val <= 1.0) or np.isnan(p_val):
            raise ValueError(f"p_active must be between 0.0 and 1.0, got {p_active!r}.")
        if (
            isinstance(active_value, bool)
            or isinstance(inactive_value, bool)
            or not isinstance(active_value, (int, np.integer))
            or not isinstance(inactive_value, (int, np.integer))
        ):
            raise TypeError("active_value and inactive_value must be integers.")

        rng = np.random.default_rng(seed)
        mask = rng.random(self._shape) < p_val
        self.cells = np.where(
            mask,
            np.asarray(active_value, dtype=self.cells.dtype),
            np.asarray(inactive_value, dtype=self.cells.dtype),
        )
        return self

    def neighbor_count(
        self,
        state: int = 1,
        include_diagonals: bool = True,
        wall_state: int = 0,
    ) -> NDArray[np.int64]:
        """Count neighbors matching ``state`` for every cell according to boundary mode.

        Parameters
        ----------
        state : int, default=1
            Target cell state value to count among neighbors.
        include_diagonals : bool, default=True
            If True, use the 8-cell Moore neighborhood; if False, use 4-cell von Neumann.
        wall_state : int, default=0
            Assumed state for out-of-bounds neighbors when ``boundary == "wall"``.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(height, width)`` with dtype ``int64`` containing neighbor counts.

        Raises
        ------
        TypeError
            If arguments have invalid types.
        ValueError
            If ``wall_state`` is not an integer.

        Examples
        --------
        >>> g = Grid((3, 3), boundary="wall")
        >>> g.cells[1, 1] = 1
        >>> int(g.neighbor_count(state=1)[0, 0])
        1
        """
        if isinstance(state, bool) or not isinstance(state, (int, np.integer)):
            raise TypeError(f"state must be an int, got {state!r}.")
        if not isinstance(include_diagonals, bool):
            raise TypeError(
                f"include_diagonals must be a bool, got {include_diagonals!r}."
            )
        if isinstance(wall_state, bool) or not isinstance(wall_state, (int, np.integer)):
            raise TypeError(f"wall_state must be an int, got {wall_state!r}.")

        target_mask = self.cells == int(state)
        wall_matches = int(wall_state) == int(state)

        if self._boundary == "wrap":
            padded = np.pad(target_mask, pad_width=1, mode="wrap")
        else:
            fill = bool(wall_matches)
            padded = np.pad(target_mask, pad_width=1, mode="constant", constant_values=fill)

        offsets = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
        ]
        if include_diagonals:
            offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])

        h, w = self._shape
        counts = np.zeros((h, w), dtype=np.int64)
        for dy, dx in offsets:
            counts += padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w].astype(np.int64)

        return counts

    def __repr__(self) -> str:
        """Return an unambiguous string representation of the Grid."""
        return f"Grid(shape={self._shape!r}, boundary={self._boundary!r})"
