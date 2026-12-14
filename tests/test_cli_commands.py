"""Tests for the ``simulate`` and ``compare`` sub-commands."""
import numpy as np
import pytest
from PIL import Image

from worldgen.cli import main
from worldgen.terrain.heightmap import generate_heightmap


@pytest.mark.parametrize("rule", ["life", "caves"])
def test_simulate_plain_automata(tmp_path, rule):
    out = tmp_path / f"{rule}.gif"
    assert main(["simulate", "--rule", rule, "--size", "24", "--steps", "6", "--scale", "2", "--out", str(out)]) == 0
    with Image.open(out) as gif:
        assert gif.format == "GIF" and gif.n_frames > 1 and gif.size == (48, 48)


def test_simulate_forest_fire(tmp_path, capsys):
    out = tmp_path / "fire.gif"
    assert main(["simulate", "--rule", "forest-fire", "--size", "64", "--steps", "15", "--out", str(out)]) == 0
    assert "saved" in capsys.readouterr().out
    with Image.open(out) as gif:
        assert gif.n_frames > 3


def test_simulate_is_deterministic(tmp_path):
    a, b = tmp_path / "a.gif", tmp_path / "b.gif"
    for path in (a, b):
        main(["simulate", "--rule", "life", "--size", "16", "--steps", "4", "--seed", "9", "--out", str(path)])
    assert a.read_bytes() == b.read_bytes()


def test_simulate_default_steps_follow_rule(tmp_path):
    out = tmp_path / "c.gif"
    assert main(["simulate", "--rule", "caves", "--size", "16", "--out", str(out)]) == 0


@pytest.mark.parametrize("extra", [["--steps", "0"], ["--size", "2"], ["--spread", "3"], ["--seed", "-1"], ["--fps", "0"]])
def test_simulate_invalid_arguments(tmp_path, capsys, extra):
    assert main(["simulate", "--rule", "life", "--out", str(tmp_path / "x.gif"), *extra]) == 2
    assert "error:" in capsys.readouterr().err


def test_simulate_fire_without_land_fails(tmp_path, monkeypatch, capsys):
    import worldgen.cli as cli
    from worldgen import generate_world

    monkeypatch.setattr(cli, "_build_world", lambda seed, size, sea: generate_world(seed, (size, size), sea_level=1.0))
    assert main(["simulate", "--rule", "forest-fire", "--size", "32", "--out", str(tmp_path / "x.gif")]) == 2
    assert "no flammable land" in capsys.readouterr().err


@pytest.fixture
def dem_file(tmp_path):
    path = tmp_path / "dem.npy"
    np.save(path, generate_heightmap((64, 64), 11, scale=16.0) * 1500 + 400)
    return path


def test_compare_writes_report_and_csv(tmp_path, dem_file, capsys):
    out, csv = tmp_path / "report.png", tmp_path / "metrics.csv"
    assert main(["compare", "--dem", str(dem_file), "--size", "32", "--csv", str(csv), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "default generator" in text and "histogram_l1" in text
    assert out.exists() and csv.read_text().startswith(",real,generated,abs_diff")


def test_compare_with_fit_improves_or_keeps_distance(tmp_path, dem_file, capsys):
    out = tmp_path / "fit.png"
    assert main(["compare", "--dem", str(dem_file), "--size", "32", "--fit", "--out", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    before = float(next(l for l in lines if l.startswith("default generator")).split("=")[1])
    after = float(next(l for l in lines if l.startswith("fitted generator")).split("=")[1])
    assert after <= before and out.exists()


def test_compare_region_and_errors(tmp_path, dem_file, capsys):
    out = tmp_path / "r.png"
    assert main(["compare", "--dem", str(dem_file), "--region", "0", "48", "0", "48", "--size", "32", "--out", str(out)]) == 0
    assert main(["compare", "--dem", str(tmp_path / "missing.npy"), "--out", str(out)]) == 2
    assert main(["compare", "--dem", str(dem_file), "--size", "4", "--out", str(out)]) == 2
    assert main(["compare", "--dem", str(dem_file), "--region", "0", "999", "0", "48", "--out", str(out)]) == 2
    assert capsys.readouterr().err.count("error:") == 3


def test_compare_on_the_bundled_dem(tmp_path):
    from pathlib import Path

    dem = Path(__file__).resolve().parents[1] / "data" / "carpathians_dem.npy"
    if not dem.exists():
        pytest.skip("bundled DEM not present")
    assert main(["compare", "--dem", str(dem), "--size", "48", "--out", str(tmp_path / "bundled.png")]) == 0
