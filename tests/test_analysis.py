"""Tests for the worldgen.analysis package."""

import numpy as np
import pandas as pd
import pytest

from worldgen.analysis import (
    FitResult,
    box_counting_dimension,
    compare_terrains,
    crop_resample,
    elevation_histogram,
    fit_noise_params,
    land_fraction,
    load_dem,
    power_spectrum,
    slope_distribution,
    slope_map,
    spectral_exponent,
    terrain_distance,
)
from worldgen.terrain import generate_heightmap, sea_level_for_land_fraction


# ----------------------------------------------------------------- loading
def test_load_npy_csv_and_region(tmp_path):
    data = np.arange(20.0).reshape(4, 5)
    np.save(tmp_path / "a.npy", data)
    np.savetxt(tmp_path / "a.csv", data, delimiter=",")
    assert np.array_equal(load_dem(tmp_path / "a.npy"), data)
    assert np.array_equal(load_dem(str(tmp_path / "a.csv")), data)
    assert load_dem(tmp_path / "a.npy", region=(1, 3, 0, 2)).tolist() == [[5.0, 6.0], [10.0, 11.0]]


def test_load_ascii_grid_with_nodata(tmp_path):
    text = "ncols 3\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 30\nNODATA_value -9999\n5 6 -9999\n7 8 9\n"
    (tmp_path / "g.asc").write_text(text)
    dem = load_dem(tmp_path / "g.asc")
    assert dem.shape == (2, 3)
    assert dem[0, 2] == 5.0  # nodata replaced by the lowest valid value


def test_load_geotiff_with_tifffile(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    tifffile.imwrite(tmp_path / "d.tif", data)
    assert np.array_equal(load_dem(tmp_path / "d.tif"), data)


def test_explicit_nodata_overrides(tmp_path):
    np.save(tmp_path / "a.npy", np.array([[1.0, 2.0], [0.0, 3.0]]))
    assert load_dem(tmp_path / "a.npy", nodata=0.0)[1, 0] == 1.0


@pytest.mark.parametrize(
    "name, error",
    [("missing.npy", FileNotFoundError), ("file.xyz", ValueError)],
)
def test_load_dem_errors(tmp_path, name, error):
    with pytest.raises(error):
        load_dem(tmp_path / name)


def test_load_dem_other_errors(tmp_path):
    np.save(tmp_path / "v.npy", np.arange(5.0))
    np.save(tmp_path / "n.npy", np.full((3, 3), np.nan))
    np.save(tmp_path / "ok.npy", np.ones((3, 3)))
    with pytest.raises(ValueError):
        load_dem(tmp_path / "v.npy")
    with pytest.raises(ValueError):
        load_dem(tmp_path / "n.npy")
    with pytest.raises(ValueError):
        load_dem(tmp_path / "ok.npy", region=(0, 9, 0, 2))
    with pytest.raises(TypeError):
        load_dem(5)
    with pytest.raises(TypeError):
        load_dem(tmp_path / "ok.npy", nodata="x")


def test_crop_resample_shapes_and_values():
    ramp = np.tile(np.linspace(0.0, 10.0, 100), (80, 1))
    out = crop_resample(ramp, (20, 30))
    assert out.shape == (20, 30)
    assert out[0, 0] == pytest.approx(ramp[:4, :3].mean(), abs=0.2)
    assert out.min() >= 0.0 and out.max() <= 10.0
    up = crop_resample(np.array([[0.0, 1.0], [2.0, 3.0]]), (3, 3))
    assert up[1, 1] == pytest.approx(1.5)
    assert crop_resample(ramp, (10, 10), region=(0, 40, 0, 50)).shape == (10, 10)


@pytest.mark.parametrize(
    "dem, shape, error",
    [
        ([[1.0]], (2, 2), TypeError),
        (np.zeros(4), (2, 2), ValueError),
        (np.ones((4, 4)), (0, 2), ValueError),
        (np.ones((4, 4)), 3, TypeError),
        (np.array([[1.0, np.inf]]), (1, 1), ValueError),
    ],
)
def test_crop_resample_invalid(dem, shape, error):
    with pytest.raises(error):
        crop_resample(dem, shape)


# ----------------------------------------------------------------- metrics
def test_histogram_and_land_fraction():
    height = generate_heightmap((60, 60), seed=1)
    fractions, edges = elevation_histogram(height, bins=10)
    assert fractions.sum() == pytest.approx(1.0)
    assert len(edges) == 11
    level = sea_level_for_land_fraction(height, 0.3)
    assert land_fraction(height, level) == pytest.approx(0.3, abs=0.01)
    assert land_fraction(height, 0.0) == 1.0


def test_slope_known_values():
    ramp = np.tile(np.linspace(0.0, 1.0, 21), (21, 1))
    assert np.allclose(slope_map(ramp), 0.05)
    assert np.allclose(slope_map(np.full((5, 5), 0.5)), 0.0)
    fractions, edges = slope_distribution(ramp, bins=5, max_slope=0.1)
    assert fractions.sum() == pytest.approx(1.0)
    assert fractions[2] == 1.0  # slope 0.05 is in the middle bin of [0, 0.1]


def test_spectral_exponent_smoother_terrain_is_steeper():
    smooth = generate_heightmap((128, 128), seed=3, persistence=0.3)
    rough = generate_heightmap((128, 128), seed=3, persistence=0.8)
    assert spectral_exponent(smooth) < spectral_exponent(rough) < 0


def test_power_spectrum_shapes():
    freq, power = power_spectrum(generate_heightmap((64, 96), seed=1))
    assert freq.shape == power.shape
    assert freq.min() > 0 and freq.max() <= 0.5
    assert np.all(power >= 0)


def test_box_counting_known_and_terrain():
    coast = np.zeros((64, 64), dtype=bool)
    coast[:, :32] = True
    assert box_counting_dimension(coast) == pytest.approx(1.0, abs=0.05)
    smooth = generate_heightmap((128, 128), seed=2, octaves=1)
    rough = generate_heightmap((128, 128), seed=2, octaves=5, persistence=0.7)
    d_smooth = box_counting_dimension(smooth >= np.median(smooth))
    d_rough = box_counting_dimension(rough >= np.median(rough))
    assert 0.9 < d_smooth < d_rough < 2.0


@pytest.mark.parametrize(
    "call, error",
    [
        (lambda: elevation_histogram(np.array([[2.0]])), ValueError),
        (lambda: elevation_histogram(np.zeros((3, 3)), bins=0), ValueError),
        (lambda: elevation_histogram(np.zeros((3, 3)), bins=2.5), TypeError),
        (lambda: land_fraction(np.zeros((3, 3)), 1.5), ValueError),
        (lambda: land_fraction([[0.1]], 0.5), TypeError),
        (lambda: slope_map(np.zeros((1, 5))), ValueError),
        (lambda: slope_distribution(np.zeros((4, 4)), max_slope=0), ValueError),
        (lambda: power_spectrum(np.zeros((4, 4))), ValueError),
        (lambda: spectral_exponent(np.zeros((16, 16)), fmin=0.3, fmax=0.1), ValueError),
        (lambda: spectral_exponent(np.zeros((16, 16)), fmin=0.2, fmax=0.21), ValueError),
        (lambda: box_counting_dimension(np.zeros((40, 40))), TypeError),
        (lambda: box_counting_dimension(np.zeros((40, 40), dtype=bool)), ValueError),
        (lambda: box_counting_dimension(np.zeros((8, 8), dtype=bool)), ValueError),
    ],
)
def test_metric_validation(call, error):
    with pytest.raises(error):
        call()


# ----------------------------------------------------------------- comparison
def test_compare_terrains_table():
    a = generate_heightmap((64, 64), seed=1)
    b = generate_heightmap((64, 64), seed=2, persistence=0.7)
    table = compare_terrains(a, b)
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["real", "generated", "abs_diff"]
    assert "histogram_l1" in table.index and "spectral_exponent" in table.index
    same = compare_terrains(a, a)
    assert (same["abs_diff"] == 0).all()


def test_compare_is_invariant_to_height_scaling():
    a = generate_heightmap((64, 64), seed=4)
    assert terrain_distance(a * 3000.0 - 200.0, a) == pytest.approx(0.0, abs=1e-9)


def test_terrain_distance_zero_and_positive():
    a = generate_heightmap((64, 64), seed=1)
    b = generate_heightmap((64, 64), seed=1, octaves=1)
    assert terrain_distance(a, a) == 0.0
    assert terrain_distance(a, b) > 0.05


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"land_fraction": 0.0}, ValueError),
        ({"land_fraction": 1.0}, ValueError),
        ({"land_fraction": "x"}, TypeError),
        ({"bins": 0}, ValueError),
    ],
)
def test_compare_invalid_parameters(kwargs, error):
    a = generate_heightmap((64, 64), seed=1)
    with pytest.raises(error):
        compare_terrains(a, a, **kwargs)


def test_compare_invalid_inputs():
    a = generate_heightmap((64, 64), seed=1)
    with pytest.raises(ValueError):
        compare_terrains(a, generate_heightmap((48, 48), seed=1))
    with pytest.raises(ValueError):
        compare_terrains(a[:16, :16], a[:16, :16])
    with pytest.raises(TypeError):
        compare_terrains([[1.0]], a)


# ----------------------------------------------------------------- fitting
def test_fit_prefers_matching_parameters():
    target = generate_heightmap((96, 96), seed=123, scale=48.0, octaves=5, persistence=0.5)
    result = fit_noise_params(
        target,
        seeds=(0, 1),
        scales=(8.0, 48.0),
        octaves_options=(1, 5),
        persistences=(0.5,),
        powers=(1.0,),
    )
    assert isinstance(result, FitResult)
    assert result.params["scale"] == 48.0 and result.params["octaves"] == 5
    assert result.distance == result.trials["distance"].min()
    assert result.trials["distance"].is_monotonic_increasing
    assert len(result.trials) == 4
    # fitted parameters can be fed straight back to the generator
    kwargs = {k: v for k, v in result.params.items()}
    assert generate_heightmap((32, 32), seed=0, **kwargs).shape == (32, 32)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"seeds": ()}, ValueError),
        ({"seeds": (-1,)}, ValueError),
        ({"scales": []}, ValueError),
        ({"scales": 64}, TypeError),
        ({"noise": "worley"}, ValueError),
        ({"noise": 3}, TypeError),
        ({"lacunarity": 0.5}, ValueError),
        ({"persistences": (2.0,)}, ValueError),
        ({"powers": (0.0,)}, ValueError),
        ({"powers": ()}, ValueError),
    ],
)
def test_fit_invalid_arguments(kwargs, error):
    target = generate_heightmap((40, 40), seed=1)
    base = dict(seeds=(0,), scales=(8.0,), octaves_options=(2,), persistences=(0.5,), powers=(1.0,))
    base.update(kwargs)
    with pytest.raises(error):
        fit_noise_params(target, **base)
