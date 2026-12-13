"""Example showing climate biome classification driving biome-aware forest fire."""

from __future__ import annotations

import numpy as np

from worldgen.automata import ForestFireRule, Grid, Simulator
from worldgen.climate import (
    BIOME_LEGEND,
    classify_biomes,
    moisture_field,
    temperature_field,
)


def run_biome_fire_demo(shape: tuple[int, int] = (24, 24), seed: int = 42) -> list[int]:
    """Build climate biomes and simulate forest fire steps, returning burning counts."""
    rows, cols = shape
    y = np.linspace(0.0, 1.0, rows, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 1.0, cols, dtype=np.float64)[None, :]
    # Simple synthetic heightmap in [0, 1] for standalone demonstration.
    height = np.clip(0.55 * (1.0 - np.hypot(y - 0.5, x - 0.5)), 0.0, 1.0)
    sea_level = 0.25
    water = height < sea_level

    temp = temperature_field(
        height,
        latitude_weight=0.4,
        altitude_weight=0.5,
        noise_amplitude=0.05,
        seed=seed,
    )
    moist = moisture_field(height, water, seed=seed)
    biomes = classify_biomes(height, temp, moist, water)

    # Map biome IDs to flammability multipliers (water/desert/snow are non-flammable).
    flammability: dict[int, float] = {}
    for biome_id, name in BIOME_LEGEND.items():
        if name in {"forest", "rainforest", "taiga"}:
            flammability[biome_id] = 0.9
        elif name in {"grassland", "savanna"}:
            flammability[biome_id] = 0.65
        else:
            flammability[biome_id] = 0.0

    grid = Grid(shape, boundary="wall")
    # Place trees where biome has positive flammability.
    flammable_mask = np.zeros(shape, dtype=bool)
    for biome_id, mult in flammability.items():
        if mult > 0.0:
            flammable_mask |= biomes == biome_id

    grid.cells[flammable_mask] = ForestFireRule.TREE
    tree_coords = np.argwhere(grid.cells == ForestFireRule.TREE)
    if len(tree_coords) > 0:
        r0, c0 = tree_coords[len(tree_coords) // 2]
        grid.cells[int(r0), int(c0)] = ForestFireRule.BURNING

    rule = ForestFireRule(
        growth_prob=0.01,
        lightning_prob=0.001,
        spread_prob=0.75,
        wind=(0, 1),
        biome_flammability=flammability,
        biome_map=biomes,
        seed=seed,
    )
    sim = Simulator(rule)

    burning_per_step: list[int] = []
    for frame in sim.iter_frames(grid, steps=15):
        burning_per_step.append(int(np.sum(frame.cells == ForestFireRule.BURNING)))

    return burning_per_step


if __name__ == "__main__":
    counts = run_biome_fire_demo()
    print("Burning cells per step:", counts)
