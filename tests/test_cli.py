"""Tests for worldgen.cli."""
import numpy as np
import pytest
from PIL import Image

import worldgen.cli as cli
from worldgen.core import World


def _fake_world(seed, size, sea_level):
    rng = np.random.default_rng(seed)
    shape = (size, size)
    height = rng.random(shape)
    return World(seed, shape, height=height, temperature=rng.random(shape), moisture=rng.random(shape),
                 biome=rng.integers(0, 2, shape), water=height < sea_level, sea_level=sea_level,
                 legend={0: "ocean", 1: "forest"})


def test_parser_defaults():
    args = cli.build_parser().parse_args(["generate"])
    assert (args.seed, args.size, args.sea_level, args.scale) == (42, 256, 0.5, 1)
    assert args.show == ["biome", "height"] and args.out == "world.png" and not args.no_shade


def test_parser_rejects_unknown_input():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["generate", "--show", "nothing"])


def test_generate_writes_png(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_build_world", _fake_world)
    out = tmp_path / "w.png"
    code = cli.main(["generate", "--seed", "5", "--size", "16", "--scale", "2", "--show", "biome", "--out", str(out)])
    assert code == 0 and "saved" in capsys.readouterr().out
    with Image.open(out) as img:
        assert img.size == (32, 32)


def test_generate_two_panels_no_shade(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_build_world", _fake_world)
    out = tmp_path / "w.png"
    assert cli.main(["generate", "--size", "16", "--no-shade", "--out", str(out)]) == 0
    with Image.open(out) as img:
        assert img.size == (16 * 2 + 4, 16)


@pytest.mark.parametrize("extra", [["--seed", "-1"], ["--size", "3"], ["--sea-level", "2"], ["--scale", "0"]])
def test_invalid_arguments_return_2(tmp_path, monkeypatch, capsys, extra):
    monkeypatch.setattr(cli, "_build_world", _fake_world)
    assert cli.main(["generate", "--out", str(tmp_path / "x.png"), *extra]) == 2
    assert "error:" in capsys.readouterr().err


def test_unwritable_path_returns_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_build_world", _fake_world)
    assert cli.main(["generate", "--size", "16", "--out", str(tmp_path / "missing" / "x.png")]) == 2
    assert "error:" in capsys.readouterr().err


def test_generate_with_real_pipeline(tmp_path):
    """Smoke test of the real pipeline; runs only when the other modules exist."""
    for module in ("worldgen.terrain.heightmap", "worldgen.climate.fields", "worldgen.climate.biomes"):
        pytest.importorskip(module)
    out = tmp_path / "real.png"
    assert cli.main(["generate", "--seed", "1", "--size", "32", "--out", str(out)]) == 0
    assert out.exists()


def test_real_simulator_frames_to_gif(tmp_path):
    """Frames of the automata Simulator can be passed straight to save_gif."""
    automata = pytest.importorskip("worldgen.automata")
    from worldgen.render import save_gif

    grid = automata.Grid((16, 16), boundary="wrap")
    grid.randomize(seed=1)
    frames = automata.Simulator(automata.LifeRule()).iter_frames(grid, steps=5)
    with Image.open(save_gif(frames, tmp_path / "life.gif", fps=5, scale=4)) as gif:
        assert gif.n_frames >= 2
