"""Tests for the worldgen.noise package."""

import numpy as np
import pytest

from worldgen.noise import PerlinNoise, SimplexNoise, fbm, octave_layers, ridged

NOISES = [PerlinNoise, SimplexNoise]


@pytest.mark.parametrize("cls", NOISES)
def test_same_seed_is_deterministic(cls):
    a = cls(5).grid((32, 32), 8.0)
    b = cls(5).grid((32, 32), 8.0)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("cls", NOISES)
def test_different_seeds_differ(cls):
    assert not np.array_equal(cls(1).grid((32, 32), 8.0), cls(2).grid((32, 32), 8.0))


@pytest.mark.parametrize("cls", NOISES)
def test_shape_range_and_mean(cls):
    field = cls(3).grid((200, 300), 20.0)
    assert field.shape == (200, 300)
    assert field.min() >= 0.0 and field.max() <= 1.0
    assert 0.45 < field.mean() < 0.55


@pytest.mark.parametrize("cls", NOISES)
def test_field_is_smooth(cls):
    field = cls(4).grid((100, 100), 64.0)
    assert np.abs(np.diff(field, axis=0)).max() < 0.1
    assert np.abs(np.diff(field, axis=1)).max() < 0.1


@pytest.mark.parametrize("cls", NOISES)
def test_sample_scalar_and_array_agree(cls):
    noise = cls(9)
    xs = np.array([0.3, 1.7, -2.4])
    ys = np.array([0.9, -0.2, 3.1])
    arr = noise.sample(xs, ys)
    assert isinstance(noise.sample(0.3, 0.9), float)
    assert arr.shape == (3,)
    assert arr[0] == pytest.approx(noise.sample(0.3, 0.9))


def test_perlin_is_half_on_lattice_points():
    noise = PerlinNoise(11)
    for x in range(-3, 4):
        for y in range(-3, 4):
            assert noise.sample(float(x), float(y)) == pytest.approx(0.5)


@pytest.mark.parametrize("cls", NOISES)
def test_offset_shifts_the_field(cls):
    noise = cls(2)
    shifted = noise.grid((10, 10), 1.0, offset=(5.0, 0.0))
    base = noise.grid((10, 15), 1.0)
    assert np.allclose(shifted, base[:, 5:15])


@pytest.mark.parametrize("cls", NOISES)
@pytest.mark.parametrize(
    "seed, error", [(-1, ValueError), ("a", TypeError), (True, TypeError), (1.5, TypeError)]
)
def test_invalid_seed(cls, seed, error):
    with pytest.raises(error):
        cls(seed)


@pytest.mark.parametrize(
    "shape, error",
    [((0, 5), ValueError), ((5,), TypeError), (5, TypeError), ((2.0, 3), TypeError), ((-1, 4), ValueError)],
)
def test_invalid_shape(shape, error):
    with pytest.raises(error):
        PerlinNoise(0).grid(shape, 4.0)


@pytest.mark.parametrize(
    "scale, error",
    [(0, ValueError), (-1.0, ValueError), (float("nan"), ValueError), ("x", TypeError), (True, TypeError)],
)
def test_invalid_scale(scale, error):
    with pytest.raises(error):
        SimplexNoise(0).grid((4, 4), scale)


def test_invalid_offset_and_coordinates():
    noise = PerlinNoise(0)
    with pytest.raises(TypeError):
        noise.grid((4, 4), 2.0, offset=1.0)
    with pytest.raises(ValueError):
        noise.sample(float("inf"), 0.0)
    with pytest.raises(ValueError):
        noise.sample(np.zeros(3), np.zeros(4))
    with pytest.raises(TypeError):
        noise.sample("a", 0.0)
    with pytest.raises(ValueError):
        noise.sample(1e12, 0.0)


@pytest.mark.parametrize("cls", NOISES)
def test_fbm_range_shape_and_determinism(cls):
    a = fbm(cls(1), (64, 80), 32.0, octaves=5)
    b = fbm(cls(1), (64, 80), 32.0, octaves=5)
    assert a.shape == (64, 80)
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert np.array_equal(a, b)


def test_fbm_single_octave_equals_plain_noise():
    noise = PerlinNoise(8)
    assert np.array_equal(fbm(noise, (20, 20), 10.0, octaves=1), noise.grid((20, 20), 10.0))


def test_more_octaves_add_detail():
    noise = PerlinNoise(8)
    smooth = fbm(noise, (128, 128), 64.0, octaves=1)
    detailed = fbm(noise, (128, 128), 64.0, octaves=5)
    assert np.abs(np.diff(detailed, axis=1)).mean() > np.abs(np.diff(smooth, axis=1)).mean()


def test_octave_layers_amplitudes_and_validation():
    layers = list(octave_layers(PerlinNoise(1), (8, 8), 8.0, octaves=4, persistence=0.5))
    assert [a for a, _ in layers] == [1.0, 0.5, 0.25, 0.125]
    with pytest.raises(ValueError):
        octave_layers(PerlinNoise(1), (8, 8), 8.0, octaves=0)  # raised immediately


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"octaves": 0}, ValueError),
        ({"octaves": 2.5}, TypeError),
        ({"persistence": 0.0}, ValueError),
        ({"persistence": 1.5}, ValueError),
        ({"lacunarity": 0.5}, ValueError),
        ({"lacunarity": "2"}, TypeError),
    ],
)
def test_fbm_invalid_parameters(kwargs, error):
    with pytest.raises(error):
        fbm(PerlinNoise(0), (8, 8), 4.0, **kwargs)


def test_fbm_requires_noise_object():
    with pytest.raises(TypeError):
        fbm("perlin", (8, 8), 4.0)


@pytest.mark.parametrize("cls", NOISES)
def test_ridged_range_and_sharpness_validation(cls):
    field = ridged(cls(2), (64, 64), 32.0, octaves=4)
    assert field.shape == (64, 64)
    assert field.min() >= 0.0 and field.max() <= 1.0
    with pytest.raises(ValueError):
        ridged(cls(2), (8, 8), 4.0, sharpness=0)
