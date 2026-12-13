"""Cellular automata subpackage for grids, transition rules, and simulation."""

from worldgen.automata.grid import BoundaryMode, Grid
from worldgen.automata.rules import (
    CaveRule,
    ElementaryRule,
    ForestFireRule,
    LifeRule,
    Rule,
)
from worldgen.automata.simulator import Simulator

__all__ = [
    "BoundaryMode",
    "Grid",
    "Rule",
    "LifeRule",
    "CaveRule",
    "ElementaryRule",
    "ForestFireRule",
    "Simulator",
]
