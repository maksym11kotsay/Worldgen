"""Cellular automaton rules for grid-based simulations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from worldgen.automata.grid import Grid


def _validate_probability(value: object, name: str) -> float:
    """Validate that a numeric value is a probability in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a float in [0.0, 1.0], got {value!r}.")
    prob = float(value)
    if np.isnan(prob) or not (0.0 <= prob <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0, got {value!r}.")
    return prob


def _validate_seed(seed: object) -> int | None:
    """Validate that a seed is an integer or None."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int or None, got {seed!r}.")
    return int(seed)


def _validate_grid(grid: object) -> Grid:
    """Validate that an object is a Grid instance."""
    if not isinstance(grid, Grid):
        raise TypeError(f"grid must be a Grid instance, got {grid!r}.")
    return grid


class Rule(ABC):
    """Abstract base class for cellular automaton transition rules.

    Returns
    -------
    Rule
        Abstract rule instance.

    Raises
    ------
    TypeError
        If instantiated directly without implementing ``step``.

    Examples
    --------
    >>> isinstance(LifeRule(), Rule)
    True
    """

    @abstractmethod
    def step(self, grid: Grid) -> Grid:
        """Advance the given grid by one simulation step.

        Parameters
        ----------
        grid : Grid
            Current simulation grid state.

        Returns
        -------
        Grid
            New grid instance representing the next state.

        Raises
        ------
        TypeError
            If ``grid`` is not a valid ``Grid``.
        """


class LifeRule(Rule):
    """Conway's Game of Life transition rule on an 8-neighbor Moore grid.

    Dead cells (``0``) with exactly ``3`` live neighbors (``1``) become alive.
    Live cells (``1``) with ``2`` or ``3`` live neighbors survive; all others die.

    Returns
    -------
    LifeRule
        Configured Game of Life rule instance.

    Raises
    ------
    TypeError
        If ``step`` receives an invalid ``grid``.

    Examples
    --------
    >>> grid = Grid((5, 5), boundary="wrap")
    >>> grid.cells[1:4, 2] = 1
    >>> next_grid = LifeRule().step(grid)
    >>> int(next_grid.cells[2, 1:4].sum())
    3
    """

    def step(self, grid: Grid) -> Grid:
        """Apply one Game of Life step and return a new grid.

        Parameters
        ----------
        grid : Grid
            Current grid containing binary states ``0`` (dead) and ``1`` (alive).

        Returns
        -------
        Grid
            Updated grid after one step.

        Raises
        ------
        TypeError
            If ``grid`` is not a ``Grid`` instance.

        Examples
        --------
        >>> g = Grid((3, 3), boundary="wall")
        >>> out = LifeRule().step(g)
        >>> out.shape
        (3, 3)
        """
        valid_grid = _validate_grid(grid)
        neighbors = valid_grid.neighbor_count(
            state=1, include_diagonals=True, wall_state=0
        )
        alive = valid_grid.cells == 1
        survive = alive & ((neighbors == 2) | (neighbors == 3))
        born = (~alive) & (neighbors == 3)

        next_grid = valid_grid.copy()
        next_grid.cells = np.where(
            survive | born,
            np.asarray(1, dtype=valid_grid.cells.dtype),
            np.asarray(0, dtype=valid_grid.cells.dtype),
        )
        return next_grid


class CaveRule(Rule):
    """Cellular automaton smoothing rule (4-5 rule) for cave generation.

    Cells with state ``1`` represent walls and ``0`` represents open space.
    Using the 8-neighbor Moore count of wall cells, a cell becomes a wall if it
    has ``>= wall_threshold`` wall neighbors (default ``5``, corresponding to
    the classic 4-5 cave smoothing rule).

    Parameters
    ----------
    wall_threshold : int, default=5
        Minimum number of wall neighbors required for a cell to become a wall.

    Returns
    -------
    CaveRule
        Configured cave smoothing rule instance.

    Raises
    ------
    TypeError
        If ``wall_threshold`` is not an integer or ``grid`` is not a ``Grid``.
    ValueError
        If ``wall_threshold`` is outside ``[0, 8]``.

    Examples
    --------
    >>> grid = Grid((8, 8), boundary="wall").randomize(seed=42, p_active=0.45)
    >>> smoothed = CaveRule().step(grid)
    >>> smoothed.shape
    (8, 8)
    """

    def __init__(self, wall_threshold: int = 5) -> None:
        if isinstance(wall_threshold, bool) or not isinstance(
            wall_threshold, (int, np.integer)
        ):
            raise TypeError(
                f"wall_threshold must be an int, got {wall_threshold!r}."
            )
        threshold_val = int(wall_threshold)
        if not (0 <= threshold_val <= 8):
            raise ValueError(
                f"wall_threshold must be between 0 and 8, got {wall_threshold!r}."
            )
        self._wall_threshold = threshold_val

    def step(self, grid: Grid) -> Grid:
        """Apply one cave smoothing step and return a new grid.

        Parameters
        ----------
        grid : Grid
            Current grid with ``1`` for walls and ``0`` for open cells.

        Returns
        -------
        Grid
            Smoothed grid after one iteration.

        Raises
        ------
        TypeError
            If ``grid`` is not a ``Grid`` instance.

        Examples
        --------
        >>> g = Grid((4, 4), boundary="wall")
        >>> out = CaveRule(wall_threshold=5).step(g)
        >>> int(out.cells.sum())
        0
        """
        valid_grid = _validate_grid(grid)
        wall_neighbors = valid_grid.neighbor_count(
            state=1, include_diagonals=True, wall_state=1
        )
        next_grid = valid_grid.copy()
        next_grid.cells = np.where(
            wall_neighbors >= self._wall_threshold,
            np.asarray(1, dtype=valid_grid.cells.dtype),
            np.asarray(0, dtype=valid_grid.cells.dtype),
        )
        return next_grid


class ElementaryRule(Rule):
    """One-dimensional Wolfram elementary cellular automaton rule (e.g. 30, 110).

    Updates each row (or single-row grid) using 3-cell neighborhoods
    ``(left, center, right)`` mapped through the 8-bit rule number.

    Parameters
    ----------
    rule_number : int
        Wolfram rule code in range ``0..255`` (e.g., ``30`` or ``110``).

    Returns
    -------
    ElementaryRule
        Configured 1D elementary automaton rule.

    Raises
    ------
    TypeError
        If ``rule_number`` is not an integer or ``grid`` is not a ``Grid``.
    ValueError
        If ``rule_number`` is outside ``[0, 255]``.

    Examples
    --------
    >>> grid = Grid((1, 7), boundary="wall")
    >>> grid.cells[0, 3] = 1
    >>> next_grid = ElementaryRule(110).step(grid)
    >>> next_grid.shape
    (1, 7)
    """

    def __init__(self, rule_number: int) -> None:
        if isinstance(rule_number, bool) or not isinstance(
            rule_number, (int, np.integer)
        ):
            raise TypeError(f"rule_number must be an int, got {rule_number!r}.")
        code = int(rule_number)
        if not (0 <= code <= 255):
            raise ValueError(
                f"rule_number must be between 0 and 255, got {rule_number!r}."
            )
        self._rule_number = code
        # Precompute lookup table for 3-bit patterns 0..7 (left*4 + center*2 + right).
        self._lookup = np.array(
            [(code >> idx) & 1 for idx in range(8)], dtype=np.int64
        )

    @property
    def rule_number(self) -> int:
        """Return the Wolfram rule number in ``0..255``."""
        return self._rule_number

    def step(self, grid: Grid) -> Grid:
        """Apply one 1D elementary step across rows of the grid.

        Parameters
        ----------
        grid : Grid
            Current grid containing binary cell values ``0`` and ``1``.

        Returns
        -------
        Grid
            Updated grid after applying the elementary rule.

        Raises
        ------
        TypeError
            If ``grid`` is not a ``Grid`` instance.

        Examples
        --------
        >>> g = Grid((1, 5), boundary="wrap")
        >>> out = ElementaryRule(30).step(g)
        >>> out.shape
        (1, 5)
        """
        valid_grid = _validate_grid(grid)
        active = (valid_grid.cells != 0).astype(np.int64)

        if valid_grid.boundary == "wrap":
            left = np.roll(active, shift=1, axis=1)
            right = np.roll(active, shift=-1, axis=1)
        else:
            padded = np.pad(active, pad_width=((0, 0), (1, 1)), mode="constant", constant_values=0)
            left = padded[:, :-2]
            right = padded[:, 2:]

        pattern_idx = (left << 2) | (active << 1) | right
        next_states = self._lookup[pattern_idx]

        next_grid = valid_grid.copy()
        next_grid.cells = next_states.astype(valid_grid.cells.dtype)
        return next_grid


class ForestFireRule(Rule):
    """Stochastic forest-fire automaton with growth, lightning, wind, and biomes.

    Cell states:
    - ``0``: empty / non-flammable ground
    - ``1``: tree / flammable vegetation
    - ``2``: burning
    - ``3``: burned / ash

    Parameters
    ----------
    growth_prob : float, default=0.05
        Probability that an empty cell (``0``) grows a tree (``1``) per step.
    lightning_prob : float, default=0.001
        Probability that a tree cell (``1``) ignites spontaneously per step.
    spread_prob : float, default=0.6
        Base probability that a burning neighbor ignites an adjacent tree cell.
    wind : tuple[int, int] or None, default=None
        Optional wind offset ``(dy, dx)`` boosting ignition along the wind direction.
    biome_flammability : Mapping[int, float] or None, default=None
        Optional mapping from biome label IDs to flammability multipliers in ``[0, 1]``.
    biome_map : numpy.ndarray or None, default=None
        Optional integer array of shape ``(H, W)`` containing biome labels.
    seed : int or None, default=None
        Random seed for deterministic stochastic transitions.

    Returns
    -------
    ForestFireRule
        Configured forest-fire rule instance.

    Raises
    ------
    TypeError
        If parameters or arrays have invalid types.
    ValueError
        If probabilities or shapes are out of range.

    Examples
    --------
    >>> grid = Grid((6, 6), boundary="wall")
    >>> grid.cells.fill(1)
    >>> grid.cells[3, 3] = 2
    >>> next_grid = ForestFireRule(seed=42).step(grid)
    >>> next_grid.shape
    (6, 6)
    """

    EMPTY: int = 0
    TREE: int = 1
    BURNING: int = 2
    BURNED: int = 3

    def __init__(
        self,
        growth_prob: float = 0.05,
        lightning_prob: float = 0.001,
        spread_prob: float = 0.6,
        wind: tuple[int, int] | None = None,
        biome_flammability: Mapping[int, float] | None = None,
        biome_map: NDArray[np.integer] | None = None,
        seed: int | None = None,
    ) -> None:
        self._growth_prob = _validate_probability(growth_prob, "growth_prob")
        self._lightning_prob = _validate_probability(lightning_prob, "lightning_prob")
        self._spread_prob = _validate_probability(spread_prob, "spread_prob")
        self._seed = _validate_seed(seed)
        self._rng = np.random.default_rng(self._seed)

        if wind is not None:
            if not isinstance(wind, tuple) or len(wind) != 2:
                raise TypeError(f"wind must be a tuple (dy, dx) or None, got {wind!r}.")
            dy, dx = wind
            if (
                isinstance(dy, bool)
                or isinstance(dx, bool)
                or not isinstance(dy, (int, np.integer))
                or not isinstance(dx, (int, np.integer))
            ):
                raise TypeError(f"wind offsets must be integers, got {wind!r}.")
            self._wind: tuple[int, int] | None = (int(dy), int(dx))
        else:
            self._wind = None

        if biome_flammability is not None:
            if not isinstance(biome_flammability, Mapping):
                raise TypeError(
                    "biome_flammability must be a mapping of {biome_id: multiplier}."
                )
            validated_map: dict[int, float] = {}
            for biome_id, factor in biome_flammability.items():
                if isinstance(biome_id, bool) or not isinstance(
                    biome_id, (int, np.integer)
                ):
                    raise TypeError(
                        f"biome_flammability keys must be ints, got {biome_id!r}."
                    )
                validated_map[int(biome_id)] = _validate_probability(
                    factor, f"biome_flammability[{biome_id!r}]"
                )
            self._biome_flammability: dict[int, float] | None = validated_map
        else:
            self._biome_flammability = None

        if biome_map is not None:
            arr = np.asarray(biome_map)
            if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
                raise TypeError(
                    "biome_map must be a 2D integer array or None."
                )
            self._biome_map: NDArray[np.integer] | None = arr
        else:
            self._biome_map = None

    def _flammability_multiplier(self, shape: tuple[int, int]) -> NDArray[np.float64]:
        """Compute per-cell flammability multiplier array of shape (H, W)."""
        multiplier = np.ones(shape, dtype=np.float64)
        if self._biome_map is not None and self._biome_flammability is not None:
            if self._biome_map.shape != shape:
                raise ValueError(
                    f"biome_map shape {self._biome_map.shape} does not match grid shape {shape}."
                )
            for biome_id, factor in self._biome_flammability.items():
                multiplier = np.where(self._biome_map == biome_id, factor, multiplier)
        return multiplier

    def step(self, grid: Grid) -> Grid:
        """Advance the forest-fire simulation by one step.

        Parameters
        ----------
        grid : Grid
            Current grid using states ``0`` (empty), ``1`` (tree), ``2`` (burning),
            and ``3`` (burned).

        Returns
        -------
        Grid
            New grid representing the state after one step.

        Raises
        ------
        TypeError
            If ``grid`` is not a ``Grid`` instance.
        ValueError
            If ``biome_map`` shape does not match ``grid.shape``.

        Examples
        --------
        >>> g = Grid((4, 4), boundary="wall")
        >>> out = ForestFireRule(seed=1).step(g)
        >>> out.shape
        (4, 4)
        """
        valid_grid = _validate_grid(grid)
        cells = valid_grid.cells
        h, w = valid_grid.shape

        burning_neighbors = valid_grid.neighbor_count(
            state=self.BURNING, include_diagonals=True, wall_state=self.EMPTY
        )
        has_burning_neighbor = burning_neighbors > 0

        wind_boost = np.zeros((h, w), dtype=bool)
        if self._wind is not None:
            dy, dx = self._wind
            burning_mask = cells == self.BURNING
            if valid_grid.boundary == "wrap":
                shifted_burn = np.roll(burning_mask, shift=(dy, dx), axis=(0, 1))
                wind_boost = shifted_burn & (cells == self.TREE)
            else:
                padded = np.pad(
                    burning_mask, pad_width=1, mode="constant", constant_values=False
                )
                src_y = np.clip(1 - dy, 0, padded.shape[0] - h)
                src_x = np.clip(1 - dx, 0, padded.shape[1] - w)
                wind_boost = (
                    padded[src_y : src_y + h, src_x : src_x + w] & (cells == self.TREE)
                )

        flammability = self._flammability_multiplier((h, w))
        rand_spread = self._rng.random((h, w))
        rand_ignite = self._rng.random((h, w))
        rand_grow = self._rng.random((h, w))

        effective_spread = np.clip(
            self._spread_prob * flammability * np.where(wind_boost, 1.35, 1.0),
            0.0,
            1.0,
        )
        effective_lightning = np.clip(
            self._lightning_prob * flammability,
            0.0,
            1.0,
        )

        next_cells = cells.copy()

        # Burning cells transition to burned/ash on the next step.
        next_cells[cells == self.BURNING] = self.BURNED

        # Trees ignite from burning neighbors or lightning.
        tree_mask = cells == self.TREE
        spread_ignition = tree_mask & has_burning_neighbor & (rand_spread < effective_spread)
        lightning_ignition = tree_mask & (rand_ignite < effective_lightning)
        next_cells[spread_ignition | lightning_ignition] = self.BURNING

        # Empty cells regrow trees with growth_prob.
        empty_mask = cells == self.EMPTY
        next_cells[empty_mask & (rand_grow < self._growth_prob)] = self.TREE

        next_grid = valid_grid.copy()
        next_grid.cells = next_cells.astype(valid_grid.cells.dtype)
        return next_grid
