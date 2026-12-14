"""Tests for worldgen.pipeline.generate_world and the package namespace."""
import numpy as np
import pytest

import worldgen
from worldgen import World, generate_world


def test_public_api():
    assert worldgen.__version__ == "0.1.0"
    assert {"World", "generate_world"} <= set(worldgen.__all__)


def test_generate_world_fills_all_layers():
    world = generate_world(5, (40, 48))
    assert isinstance(world, World) and world.shape == (40, 48) and world.seed == 5
    for layer in ("height", "temperature", "moisture", "biome", "water"):
        assert world.has_layer(layer)
    assert world.legend and set(np.unique(world.biome)) <= set(world.legend)


def test_generate_world_is_deterministic():
    a, b, c = generate_world(3, (32, 32)), generate_world(3, (32, 32)), generate_world(4, (32, 32))
    assert np.array_equal(a.biome, b.biome) and np.array_equal(a.height, b.height)
    assert not np.array_equal(a.height, c.height)


def test_sea_level_controls_water():
    dry = generate_world(1, (48, 48), sea_level=0.2)
    wet = generate_world(1, (48, 48), sea_level=0.8)
    assert wet.water.mean() > dry.water.mean()


def test_extra_heightmap_parameters_are_passed_on():
    default = generate_world(1, (32, 32))
    rough = generate_world(1, (32, 32), octaves=2, scale=8.0)
    assert not np.array_equal(default.height, rough.height)


@pytest.mark.parametrize("kwargs,exc", [
    ({"seed": -1}, ValueError), ({"seed": 1.5}, TypeError),
    ({"shape": (0, 5)}, ValueError), ({"shape": 5}, TypeError),
    ({"sea_level": 2.0}, ValueError), ({"sea_level": "high"}, TypeError),
])
def test_invalid_arguments(kwargs, exc):
    with pytest.raises(exc):
        generate_world(**{"seed": 1, "shape": (16, 16), **kwargs})


def test_setup_forest_fire():
    from worldgen.automata import ForestFireRule, Simulator
    from worldgen.pipeline import setup_forest_fire

    world = generate_world(42, (64, 64))
    grid, rule = setup_forest_fire(world, seed=3)
    assert grid.shape == world.shape and int((grid.cells == ForestFireRule.BURNING).sum()) == 1
    assert int((grid.cells == ForestFireRule.TREE).sum()) > 100
    frames = list(Simulator(rule).iter_frames(grid, 20))
    assert max(int((f.cells == ForestFireRule.BURNING).sum()) for f in frames) > 5  # the fire really spreads
    again, _ = setup_forest_fire(world, seed=3)
    assert np.array_equal(again.cells, grid.cells)  # deterministic ignition point


def test_setup_forest_fire_errors():
    from worldgen.pipeline import setup_forest_fire

    world = generate_world(42, (32, 32))
    with pytest.raises(TypeError):
        setup_forest_fire("world")
    with pytest.raises(ValueError):
        setup_forest_fire(world, spread_prob=2.0)
    with pytest.raises(ValueError):
        setup_forest_fire(World(seed=1, shape=(8, 8)))
    with pytest.raises(ValueError, match="legend"):
        setup_forest_fire(World(seed=1, shape=(8, 8), biome=np.zeros((8, 8), dtype=int)))
    with pytest.raises(ValueError, match="no flammable land"):
        setup_forest_fire(generate_world(42, (32, 32), sea_level=1.0))
