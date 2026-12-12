"""Tests for the worldgen.terrain package."""

import numpy as np
import pytest

from worldgen.noise import SimplexNoise
from worldgen.terrain import (
    apply_sea_level,
    generate_heightmap,
    island_mask,
    normalize,
    sea_level_for_land_fraction,
)


def test_heightmap_shape_range_determinism():
    a = generate_heightmap((60, 90), seed=3, scale=32.0)
    b = generate_heightmap((60, 90), seed=3, scale=32.0)
    assert a.shape == (60, 90)
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert np.array_equal(a, b)


def test_different_seed_and_noise_type_differ():
    base = generate_heightmap((40, 40), seed=1)
    assert not np.array_equal(base, generate_heightmap((40, 40), seed=2))
    assert not np.array_equal(base, generate_heightmap((40, 40), seed=1, noise="simplex"))


def test_noise_instance_is_used_and_seed_ignored():
    noise = SimplexNoise(5)
    a = generate_heightmap((30, 30), seed=0, noise=noise)
    b = generate_heightmap((30, 30), seed=99, noise=noise)
    assert np.array_equal(a, b)


def test_mountains_and_power_change_the_map():
    base = generate_heightmap((50, 50), seed=4)
    assert not np.array_equal(base, generate_heightmap((50, 50), seed=4, mountains=0.6))
    powered = generate_heightmap((50, 50), seed=4, power=2.0)
    assert powered.mean() < base.mean()
    assert np.allclose(powered, base**2.0)


def test_island_falloff_sinks_the_borders():
    height = generate_heightmap((100, 100), seed=7, island_falloff=2.0)
    border = np.concatenate([height[0], height[-1], height[:, 0], height[:, -1]])
    assert border.max() < 1e-9
    assert height[40:60, 40:60].mean() > border.mean()


def test_island_mask_properties():
    mask = island_mask((41, 61), falloff=2.0)
    assert mask.shape == (41, 61)
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    assert mask[20, 30] == pytest.approx(1.0)
    assert island_mask((1, 1))[0, 0] == 1.0
    assert island_mask((50, 50), 4.0).sum() > island_mask((50, 50), 1.0).sum()


def test_normalize():
    out = normalize(np.array([[3.0, 5.0], [7.0, 11.0]]))
    assert out.min() == 0.0 and out.max() == 1.0
    assert np.array_equal(normalize(np.full((3, 3), 2.5)), np.zeros((3, 3)))


def test_apply_sea_level():
    height = generate_heightmap((80, 80), seed=2)
    water, elevation = apply_sea_level(height, 0.5)
    assert water.dtype == bool and water.shape == height.shape
    assert np.array_equal(water, height < 0.5)
    assert elevation.min() >= 0.0 and elevation.max() <= 1.0
    assert np.all(elevation[water] == 0.0)
    assert np.all(elevation[~water] >= 0.0)


def test_sea_level_edge_values():
    height = np.array([[0.1, 0.9], [0.4, 0.6]])
    water, elevation = apply_sea_level(height, 1.0)
    assert water.all() and not elevation.any()
    water, elevation = apply_sea_level(height, 0.0)
    assert not water.any()
    assert np.allclose(elevation, height)


@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_land_fraction_hits_target(fraction):
    height = generate_heightmap((120, 120), seed=5)
    level = sea_level_for_land_fraction(height, fraction)
    water, _ = apply_sea_level(height, level)
    assert abs((~water).mean() - fraction) < 0.02


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"shape": (0, 5)}, ValueError),
        ({"shape": 5}, TypeError),
        ({"seed": -1}, ValueError),
        ({"seed": 1.5}, TypeError),
        ({"noise": "worley"}, ValueError),
        ({"noise": 3}, TypeError),
        ({"mountains": 1.5}, ValueError),
        ({"power": 0}, ValueError),
        ({"island_falloff": -1}, ValueError),
        ({"scale": 0}, ValueError),
        ({"octaves": 0}, ValueError),
        ({"persistence": 2.0}, ValueError),
    ],
)
def test_generate_heightmap_invalid_arguments(kwargs, error):
    args = {"shape": (8, 8), "seed": 0}
    args.update(kwargs)
    with pytest.raises(error):
        generate_heightmap(**args)


@pytest.mark.parametrize(
    "height, level, error",
    [
        ([[0.1]], 0.5, TypeError),
        (np.zeros(5), 0.5, ValueError),
        (np.empty((0, 3)), 0.5, ValueError),
        (np.array([[0.1, 1.5]]), 0.5, ValueError),
        (np.array([[0.1, np.nan]]), 0.5, ValueError),
        (np.array([["a"]]), 0.5, TypeError),
        (np.array([[0.1]]), 1.5, ValueError),
        (np.array([[0.1]]), "x", TypeError),
    ],
)
def test_apply_sea_level_invalid_arguments(height, level, error):
    with pytest.raises(error):
        apply_sea_level(height, level)


def test_other_functions_validate_inputs():
    with pytest.raises(ValueError):
        sea_level_for_land_fraction(np.zeros((3, 3)), 1.2)
    with pytest.raises(TypeError):
        normalize([[1, 2]])
    with pytest.raises(ValueError):
        island_mask((5, 5), falloff=0)
    with pytest.raises(TypeError):
        island_mask("big")
