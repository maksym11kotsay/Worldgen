"""Tests for worldgen.render: colormaps, static images and GIF animation."""
import numpy as np
import pytest
from PIL import Image

from worldgen.core import World
from worldgen.render import (BIOME_COLORS, apply_colormap, biome_palette, hillshade, list_colormaps,
                             palette_to_lut, render_field, render_world, save_gif, save_image,
                             shade_rgb, terrain_colors, to_image)

SHAPE = (12, 16)
LEGEND = {0: "ocean", 1: "Forest", 2: "mystery"}


@pytest.fixture
def world() -> World:
    rng = np.random.default_rng(1)
    height = np.clip(np.cumsum(rng.random(SHAPE) - 0.5, axis=1) / 8 + 0.5, 0, 1)
    return World(seed=3, shape=SHAPE, height=height, temperature=rng.random(SHAPE),
                 moisture=rng.random(SHAPE), biome=rng.integers(0, 3, SHAPE),
                 water=height < 0.5, sea_level=0.5, legend=LEGEND)


# ------------------------------ colormaps ----------------------------------
def test_apply_colormap_endpoints_and_errors():
    out = apply_colormap(np.array([[0.0, 1.0]]), "gray")
    assert out.dtype == np.uint8 and out.tolist() == [[[0, 0, 0], [255, 255, 255]]]
    assert set(list_colormaps()) == {"gray", "heat", "moisture"}
    for name in list_colormaps():
        assert apply_colormap(np.random.default_rng(0).random((3, 3)), name).shape == (3, 3, 3)
    with pytest.raises(ValueError, match="unknown colormap"):
        apply_colormap(np.zeros((2, 2)), "nope")
    with pytest.raises(TypeError):
        apply_colormap(np.zeros((2, 2)), 5)
    with pytest.raises(ValueError):
        apply_colormap(np.full((2, 2), 2.0))


@pytest.mark.parametrize("sea", [0.0, 0.5, 1.0])
def test_terrain_colors(sea):
    height = np.linspace(0, 1, 20).reshape(4, 5)
    rgb = terrain_colors(height, sea)
    assert rgb.shape == (4, 5, 3) and rgb.dtype == np.uint8


def test_terrain_colors_water_is_blue_and_peaks_are_light():
    rgb = terrain_colors(np.array([[0.05, 0.99]]), 0.5)
    assert rgb[0, 0, 2] > rgb[0, 0, 0]  # water: blue dominates red
    assert rgb[0, 1].min() > 200  # high land is almost white
    with pytest.raises(ValueError):
        terrain_colors(np.zeros((2, 2)), 1.5)


def test_biome_palette_and_lut():
    palette = biome_palette(LEGEND)
    assert palette[0] == BIOME_COLORS["ocean"] and palette[1] == BIOME_COLORS["forest"]
    assert palette[2] not in BIOME_COLORS.values()  # fallback colour
    other = biome_palette({5: "x", 6: "y"})
    assert other[5] != other[6]
    assert biome_palette({0: "Deep Ocean"})[0] == BIOME_COLORS["deep_ocean"]
    lut = palette_to_lut(palette)
    assert lut.shape == (3, 3) and lut.dtype == np.uint8
    with pytest.raises(TypeError):
        biome_palette([1, 2])


def test_palette_to_lut_errors():
    with pytest.raises(TypeError):
        palette_to_lut([(1, 2, 3)])
    with pytest.raises(ValueError):
        palette_to_lut({})
    with pytest.raises(ValueError):
        palette_to_lut({-1: (0, 0, 0)})
    with pytest.raises(TypeError):
        palette_to_lut({"a": (0, 0, 0)})
    with pytest.raises(TypeError):
        palette_to_lut({0: (0, 0)})
    with pytest.raises(ValueError):
        palette_to_lut({0: (0, 0, 300)})


# ------------------------------- static ------------------------------------
def test_hillshade_flat_and_directional():
    flat = hillshade(np.zeros((5, 5)))
    assert np.allclose(flat, np.sin(np.radians(45)))
    ramp = np.tile(np.linspace(0, 1, 20), (20, 1))  # rises towards the east
    lit_from_west = hillshade(ramp, azimuth=270)
    lit_from_east = hillshade(ramp, azimuth=90)
    assert lit_from_west.mean() > lit_from_east.mean()
    assert 0 <= lit_from_west.min() and lit_from_west.max() <= 1
    assert hillshade(np.zeros((1, 5))).shape == (1, 5)


def test_hillshade_validation():
    with pytest.raises(ValueError):
        hillshade(np.zeros((3, 3)), azimuth=400)
    with pytest.raises(ValueError):
        hillshade(np.zeros((3, 3)), altitude=-1)
    with pytest.raises(ValueError):
        hillshade(np.zeros((3, 3)), z_factor=-1)
    with pytest.raises(TypeError):
        hillshade([[0.0]])


def test_shade_rgb(world):
    rgb = np.full((*SHAPE, 3), 120, dtype=np.uint8)
    assert np.array_equal(shade_rgb(rgb, world.height, strength=0), rgb)
    shaded = shade_rgb(rgb, world.height, strength=2.0)
    assert shaded.dtype == np.uint8 and not np.array_equal(shaded, rgb)
    mask = np.zeros(SHAPE, dtype=bool)
    only = shade_rgb(rgb, world.height, strength=2.0, mask=mask)
    assert np.array_equal(only, rgb)
    with pytest.raises(TypeError):
        shade_rgb(rgb, world.height, mask=np.zeros(SHAPE))
    with pytest.raises(ValueError):
        shade_rgb(rgb, world.height, mask=np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        shade_rgb(rgb, np.zeros((3, 3)))
    with pytest.raises(TypeError):
        shade_rgb(rgb.astype(float), world.height)
    with pytest.raises(ValueError):
        shade_rgb(rgb[..., :2], world.height)


def test_render_field():
    assert render_field(np.zeros((3, 4)), "heat").shape == (3, 4, 3)


@pytest.mark.parametrize("panel", ["biome", "height", "temperature", "moisture", "water"])
def test_render_world_single_panels(world, panel):
    img = render_world(world, show=panel)
    assert img.shape == (*SHAPE, 3) and img.dtype == np.uint8


def test_render_world_multi_panel_layout(world):
    img = render_world(world, gap=5)  # default: biome + height
    assert img.shape == (SHAPE[0], SHAPE[1] * 2 + 5, 3)
    assert (img[:, SHAPE[1]:SHAPE[1] + 5] == 30).all()
    assert render_world(world, show=["height", "water", "moisture"], gap=0).shape[1] == SHAPE[1] * 3


def test_render_world_shading_changes_biome_panel(world):
    shaded = render_world(world, show="biome", shade=True)
    flat = render_world(world, show="biome", shade=False)
    assert not np.array_equal(shaded, flat)
    water = world.water
    assert np.array_equal(shaded[water], flat[water])  # water is never shaded


def test_render_world_without_legend_and_height():
    w = World(seed=1, shape=(3, 3), biome=np.array([[0, 1, 2]] * 3))
    img = render_world(w, show="biome")
    assert img.shape == (3, 3, 3)
    assert len({tuple(p) for p in img.reshape(-1, 3)}) == 3


def test_render_world_errors(world):
    with pytest.raises(TypeError):
        render_world("world")
    with pytest.raises(ValueError):
        render_world(world, show=())
    with pytest.raises(ValueError, match="unknown panel"):
        render_world(world, show=("nope",))
    with pytest.raises(TypeError):
        render_world(world, show=(1,))
    with pytest.raises(TypeError):
        render_world(world, show=5)
    with pytest.raises(ValueError):
        render_world(world, gap=-1)
    with pytest.raises(ValueError, match="missing layers"):
        render_world(World(seed=1, shape=(3, 3)), show="biome")


def test_to_image_and_save_image(tmp_path, world):
    arr = render_world(world)
    assert to_image(arr, 3).size == (arr.shape[1] * 3, arr.shape[0] * 3)
    path = save_image(arr, tmp_path / "w.png", scale=2)
    with Image.open(path) as img:
        assert img.format == "PNG" and img.size == (arr.shape[1] * 2, arr.shape[0] * 2)
    with pytest.raises(ValueError):
        to_image(arr, 0)
    with pytest.raises(TypeError):
        to_image(arr, 1.5)
    with pytest.raises(TypeError):
        to_image(arr.astype(float))
    with pytest.raises(ValueError):
        to_image(arr[..., 0])
    with pytest.raises(TypeError):
        to_image([[1]])
    with pytest.raises(TypeError):
        save_image(arr, 5)
    with pytest.raises(ValueError):
        save_image(arr, tmp_path / "w.unknownext")


# -------------------------------- GIF --------------------------------------
def _states(n=4):
    for k in range(n):
        frame = np.zeros((8, 8), dtype=int)
        frame[k, :] = 1
        yield frame


def test_save_gif_from_generator_with_palette(tmp_path):
    palette = {0: (0, 0, 0), 1: (255, 120, 20)}
    path = save_gif(_states(4), tmp_path / "fire.gif", fps=5, palette=palette, scale=3, hold_last=1.0)
    with Image.open(path) as gif:
        assert gif.format == "GIF" and gif.n_frames == 4 and gif.size == (24, 24)


def test_save_gif_default_palette_bool_float_and_rgb(tmp_path):
    bools = [np.eye(5, dtype=bool), np.fliplr(np.eye(5, dtype=bool))]
    assert save_gif(bools, tmp_path / "a.gif").exists()
    floats = [np.full((4, 4), v) for v in (0.0, 0.5, 1.0)]
    assert save_gif(floats, tmp_path / "b.gif").exists()
    rgbs = [np.full((4, 4, 3), v, dtype=np.uint8) for v in (0, 100, 200)]
    with Image.open(save_gif(rgbs, tmp_path / "c.gif")) as gif:
        assert gif.n_frames == 3


def test_save_gif_errors(tmp_path):
    out = tmp_path / "x.gif"
    with pytest.raises(ValueError, match="empty"):
        save_gif([], out)
    with pytest.raises(TypeError):
        save_gif(5, out)
    with pytest.raises(TypeError):
        save_gif(_states(), 5)
    for bad_fps in (0, -1, 101):
        with pytest.raises(ValueError):
            save_gif(_states(), out, fps=bad_fps)
    with pytest.raises(TypeError):
        save_gif(_states(), out, fps="fast")
    with pytest.raises(ValueError):
        save_gif(_states(), out, scale=0)
    with pytest.raises(ValueError, match="missing from the palette"):
        save_gif(_states(), out, palette={0: (0, 0, 0)})
    with pytest.raises(ValueError, match="shape"):
        save_gif([np.zeros((4, 4), dtype=int), np.zeros((5, 5), dtype=int)], out)
    with pytest.raises(ValueError):
        save_gif([np.zeros(4, dtype=int)], out)
    with pytest.raises(ValueError):
        save_gif([np.zeros((4, 4, 4), dtype=np.uint8)], out)
    with pytest.raises(ValueError):
        save_gif([np.full((3, 3), -1)], out)
    with pytest.raises(TypeError):
        save_gif([np.zeros((3, 3), dtype=complex)], out)
    with pytest.raises(ValueError, match="frame 0"):
        save_gif([np.full((3, 3), 2.0)], out)
    with pytest.raises(TypeError):
        save_gif([np.zeros((3, 3))], out, palette={0: (0, 0, 0)})


def test_save_gif_accepts_objects_with_cells(tmp_path):
    class Frame:  # mimics the automata Grid
        def __init__(self, cells):
            self.cells = cells

    frames = (Frame(f) for f in _states(3))
    with Image.open(save_gif(frames, tmp_path / "grid.gif", palette={0: (0, 0, 0), 1: (255, 0, 0)})) as gif:
        assert gif.n_frames == 3
