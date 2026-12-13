"""Unit tests for worldgen.automata and worldgen.climate modules."""

from __future__ import annotations

import numpy as np
import pytest

from worldgen.automata import (
    CaveRule,
    ElementaryRule,
    ForestFireRule,
    Grid,
    LifeRule,
    Simulator,
)
from worldgen.climate import (
    BIOME_LEGEND,
    classify_biomes,
    moisture_field,
    temperature_field,
)


def test_grid_validation_and_wrap_vs_wall() -> None:
    """Verify Grid validation errors and boundary behavior differences."""
    with pytest.raises(TypeError):
        Grid((4, 4), boundary=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Grid((0, 4))
    with pytest.raises(ValueError):
        Grid((4, 4), boundary="invalid")  # type: ignore[arg-type]

    wrap_grid = Grid((3, 3), boundary="wrap")
    wall_grid = Grid((3, 3), boundary="wall")
    wrap_grid.cells[0, 1] = 1
    wall_grid.cells[0, 1] = 1

    # Bottom-center cell (2, 1) sees top-center (0, 1) as neighbor under wrap, not wall.
    assert int(wrap_grid.neighbor_count(state=1)[2, 1]) == 1
    assert int(wall_grid.neighbor_count(state=1)[2, 1]) == 0


def test_life_rule_blinker_and_glider() -> None:
    """Verify LifeRule on canonical blinker and glider patterns."""
    # Blinker: vertical bar of length 3 in center of 5x5 turns horizontal after 1 step.
    blinker = Grid((5, 5), boundary="wrap")
    blinker.cells[1:4, 2] = 1
    after_1 = LifeRule().step(blinker)
    assert np.array_equal(after_1.cells[2, 1:4], np.array([1, 1, 1]))
    assert int(after_1.cells.sum()) == 3

    after_2 = LifeRule().step(after_1)
    assert np.array_equal(after_2.cells, blinker.cells)

    # Glider on 8x8 wrap grid shifts by (+1, +1) every 4 steps.
    glider = Grid((8, 8), boundary="wrap")
    glider_coords = [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    for r, c in glider_coords:
        glider.cells[r, c] = 1

    sim = Simulator(LifeRule())
    shifted = sim.run(glider, steps=4)
    expected_coords = [((r + 1) % 8, (c + 1) % 8) for r, c in glider_coords]
    expected = np.zeros((8, 8), dtype=glider.cells.dtype)
    for r, c in expected_coords:
        expected[r, c] = 1
    assert np.array_equal(shifted.cells, expected)


def test_simulator_iter_frames_and_determinism() -> None:
    """Verify iter_frames yields exact step count and seeded runs are deterministic."""
    g1 = Grid((6, 6), boundary="wall").randomize(seed=42, p_active=0.45)
    g2 = Grid((6, 6), boundary="wall").randomize(seed=42, p_active=0.45)
    assert np.array_equal(g1.cells, g2.cells)

    sim = Simulator(CaveRule())
    frames = list(sim.iter_frames(g1, steps=3))
    assert len(frames) == 3
    assert all(frame.shape == (6, 6) for frame in frames)

    final_from_run = sim.run(g2, steps=3)
    assert np.array_equal(frames[-1].cells, final_from_run.cells)


def test_elementary_and_forest_fire_rules() -> None:
    """Verify ElementaryRule and ForestFireRule execute without errors."""
    row = Grid((1, 9), boundary="wrap")
    row.cells[0, 4] = 1
    next_row = ElementaryRule(110).step(row)
    assert next_row.shape == (1, 9)

    fire_grid = Grid((6, 6), boundary="wall")
    fire_grid.cells.fill(1)
    fire_grid.cells[3, 3] = 2
    rule = ForestFireRule(growth_prob=0.1, lightning_prob=0.0, spread_prob=1.0, seed=123)
    next_fire = rule.step(fire_grid)
    assert next_fire.shape == (6, 6)
    assert int(next_fire.cells[3, 3]) == 3


def test_climate_fields_monotonicity_and_biomes() -> None:
    """Verify temperature monotonicity with elevation and biome classification contract."""
    # Single row removes latitudinal variation so elevation effect is isolated.
    heights = np.linspace(0.0, 0.9, 10, dtype=np.float64).reshape(1, 10)
    temps = temperature_field(
        heights,
        latitude_weight=0.0,
        altitude_weight=0.8,
        noise_amplitude=0.0,
        seed=42,
    )
    assert temps.shape == (1, 10)
    assert temps.dtype == np.float64
    assert np.all((temps >= 0.0) & (temps <= 1.0))
    assert np.all(np.diff(temps[0]) <= 0.0)

    water = np.zeros((1, 10), dtype=bool)
    water[0, 0] = True
    moist = moisture_field(heights, water, seed=42)
    assert moist.shape == (1, 10)
    assert moist.dtype == np.float64
    assert np.all((moist >= 0.0) & (moist <= 1.0))

    biomes = classify_biomes(heights, temps, moist, water)
    assert biomes.shape == (1, 10)
    assert np.issubdtype(biomes.dtype, np.integer)
    assert int(biomes[0, 0]) == 0
    assert BIOME_LEGEND[0] == "ocean"
    assert set(np.unique(biomes)).issubset(set(BIOME_LEGEND.keys()))


def test_simulator_and_rules_validation_errors() -> None:
    """Verify validation errors and zero-step edge cases for Simulator and Rules."""
    grid = Grid((4, 4), boundary="wall")
    sim = Simulator(LifeRule())

    assert list(sim.iter_frames(grid, steps=0)) == []
    assert np.array_equal(sim.run(grid, steps=0).cells, grid.cells)

    with pytest.raises(TypeError):
        Simulator("not-a-rule")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sim.run(grid, steps=-1)
    with pytest.raises(TypeError):
        sim.run(grid, steps=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CaveRule(wall_threshold=9)
    with pytest.raises(ValueError):
        ElementaryRule(256)
    with pytest.raises(ValueError):
        ForestFireRule(growth_prob=1.5)


def test_forest_fire_biome_flammability() -> None:
    """Verify ForestFireRule respects biome-specific flammability multipliers."""
    grid = Grid((2, 2), boundary="wall")
    grid.cells.fill(ForestFireRule.TREE)
    grid.cells[0, 0] = ForestFireRule.BURNING

    # Biome 0 is non-flammable (0.0), biome 3 is highly flammable (1.0).
    biome_map = np.array([[0, 3], [0, 3]], dtype=np.int64)
    flammability = {0: 0.0, 3: 1.0}

    rule = ForestFireRule(
        growth_prob=0.0,
        lightning_prob=0.0,
        spread_prob=1.0,
        biome_flammability=flammability,
        biome_map=biome_map,
        seed=42,
    )
    next_grid = rule.step(grid)
    # Cell (0, 1) has biome 3 and neighbor (0, 0) burning -> should ignite.
    assert int(next_grid.cells[0, 1]) == ForestFireRule.BURNING
    # Cell (1, 0) has biome 0 (0.0 flammability) -> must not ignite.
    assert int(next_grid.cells[1, 0]) == ForestFireRule.TREE


def test_climate_validation_errors() -> None:
    """Verify TypeError and ValueError on invalid climate inputs."""
    h = np.zeros((4, 4), dtype=np.float64)
    w = np.zeros((4, 4), dtype=bool)

    with pytest.raises(ValueError):
        temperature_field(h, altitude_weight=-0.1)
    with pytest.raises(ValueError):
        moisture_field(h, w, distance_decay=-0.5)
    with pytest.raises(ValueError):
        classify_biomes(h, np.zeros((3, 4)), np.zeros((4, 4)), w)
    with pytest.raises(TypeError):
        classify_biomes("invalid", h, h, w)  # type: ignore[arg-type]
