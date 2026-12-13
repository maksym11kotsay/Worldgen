"""Step-by-step simulation runner and frame generator for cellular automata."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from worldgen.automata.grid import Grid
from worldgen.automata.rules import Rule


class Simulator:
    """Runner and frame generator for advancing a ``Grid`` under a ``Rule``.

    Parameters
    ----------
    rule : Rule
        Transition rule defining how each simulation step is computed.

    Returns
    -------
    Simulator
        Configured simulator instance.

    Raises
    ------
    TypeError
        If ``rule`` is not a ``Rule`` instance.

    Examples
    --------
    >>> from worldgen.automata.rules import LifeRule
    >>> g = Grid((4, 4), boundary="wrap")
    >>> sim = Simulator(LifeRule())
    >>> final_grid = sim.run(g, steps=3)
    >>> final_grid.shape
    (4, 4)
    """

    def __init__(self, rule: Rule) -> None:
        if not isinstance(rule, Rule):
            raise TypeError(f"rule must be a Rule instance, got {rule!r}.")
        self._rule: Rule = rule

    @property
    def rule(self) -> Rule:
        """Return the rule used by this simulator."""
        return self._rule

    @staticmethod
    def _validate_inputs(grid: object, steps: object) -> tuple[Grid, int]:
        """Validate target grid and non-negative integer step count."""
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a Grid instance, got {grid!r}.")
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
            raise TypeError(f"steps must be an int, got {steps!r}.")
        step_count = int(steps)
        if step_count < 0:
            raise ValueError(f"steps must be non-negative, got {steps!r}.")
        return grid, step_count

    def iter_frames(self, grid: Grid, steps: int) -> Iterator[Grid]:
        """Yield grid states step by step as a generator.

        Parameters
        ----------
        grid : Grid
            Initial grid state before running steps.
        steps : int
            Number of simulation steps to generate (must be ``>= 0``).

        Yields
        ------
        Grid
            Grid snapshot after each individual step from ``1`` to ``steps``.

        Raises
        ------
        TypeError
            If ``grid`` is not a ``Grid`` or ``steps`` is not an integer.
        ValueError
            If ``steps`` is negative.

        Examples
        --------
        >>> from worldgen.automata.rules import LifeRule
        >>> g = Grid((3, 3), boundary="wrap")
        >>> frames = list(Simulator(LifeRule()).iter_frames(g, steps=2))
        >>> len(frames)
        2
        """
        current, step_count = self._validate_inputs(grid, steps)
        state = current.copy()
        for _ in range(step_count):
            state = self._rule.step(state)
            yield state.copy()

    def run(self, grid: Grid, steps: int) -> Grid:
        """Advance the grid for a fixed number of steps and return the final grid.

        Parameters
        ----------
        grid : Grid
            Initial grid state.
        steps : int
            Number of simulation steps to run (must be ``>= 0``).

        Returns
        -------
        Grid
            Final grid state after ``steps`` iterations.

        Raises
        ------
        TypeError
            If ``grid`` is not a ``Grid`` or ``steps`` is not an integer.
        ValueError
            If ``steps`` is negative.

        Examples
        --------
        >>> from worldgen.automata.rules import CaveRule
        >>> g = Grid((6, 6), boundary="wall").randomize(seed=7, p_active=0.5)
        >>> out = Simulator(CaveRule()).run(g, steps=2)
        >>> out.shape
        (6, 6)
        """
        current, step_count = self._validate_inputs(grid, steps)
        state = current.copy()
        for _ in range(step_count):
            state = self._rule.step(state)
        return state
