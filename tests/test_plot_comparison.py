"""Tests for plot_comparison / save_figure."""
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from worldgen.render import plot_comparison, save_figure  # noqa: E402
from worldgen.terrain.heightmap import generate_heightmap  # noqa: E402


@pytest.fixture
def terrains():
    return generate_heightmap((48, 48), 1) * 900 + 300, generate_heightmap((48, 48), 2)


def test_plot_comparison_layout(terrains):
    fig = plot_comparison(*terrains, titles=("A", "B"))
    try:
        assert isinstance(fig, Figure) and len(fig.axes) == 6
        assert fig.axes[0].get_title() == "A" and fig.axes[1].get_title() == "B"
    finally:
        plt.close(fig)


def test_plot_comparison_rejects_constant_terrain():
    """A constant terrain has no spectrum, so the statistics are undefined."""
    with pytest.raises(ValueError):
        plot_comparison(np.zeros((32, 32)), generate_heightmap((32, 32), 3))


def test_plot_comparison_validation(terrains):
    real, generated = terrains
    with pytest.raises(TypeError):
        plot_comparison([[1.0]], generated)
    with pytest.raises(ValueError, match="2D"):
        plot_comparison(real.ravel(), generated)
    with pytest.raises(ValueError, match="shapes differ"):
        plot_comparison(real, generated[:32, :32])
    with pytest.raises(ValueError, match="NaN"):
        plot_comparison(np.full((32, 32), np.nan), np.zeros((32, 32)))
    with pytest.raises(TypeError):
        plot_comparison(real, generated, titles=("only one",))
    with pytest.raises(ValueError):
        plot_comparison(real, generated, bins=1)


def test_save_figure(tmp_path, terrains):
    path = save_figure(plot_comparison(*terrains), tmp_path / "c.png", dpi=50)
    with Image.open(path) as img:
        assert img.format == "PNG" and img.width > 200
    with pytest.raises(TypeError):
        save_figure("not a figure", tmp_path / "x.png")
    fig = plot_comparison(*terrains)
    with pytest.raises(TypeError):
        save_figure(fig, 5)
    with pytest.raises(ValueError):
        save_figure(fig, tmp_path / "x.png", dpi=5)
    plt.close(fig)


def test_relief_image():
    from worldgen.render import relief_image

    ramp = np.tile(np.linspace(100, 900, 24), (24, 1))  # heights in metres
    img = relief_image(ramp)
    assert img.shape == (24, 24, 3) and img.dtype == np.uint8
    assert relief_image(np.full((8, 8), 5.0)).shape == (8, 8, 3)  # constant input is fine
    with pytest.raises(TypeError):
        relief_image([[1.0]])
    with pytest.raises(ValueError):
        relief_image(np.zeros(5))
    with pytest.raises(ValueError):
        relief_image(np.full((4, 4), np.inf))
