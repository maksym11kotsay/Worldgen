"""Tests for worldgen.core: validators, decorators and the World dataclass."""
from functools import partial

import numpy as np
import pytest

from worldgen.core import (
    World,
    cache_array,
    optional,
    requires_layers,
    validate_args,
    validate_field,
    validate_int,
    validate_label_map,
    validate_legend,
    validate_mask,
    validate_number,
    validate_seed,
    validate_shape,
)

SHAPE = (6, 8)
LEGEND = {0: "ocean", 1: "forest", 2: "mountain"}


@pytest.fixture
def full_world() -> World:
    rng = np.random.default_rng(0)
    return World(
        seed=42,
        shape=SHAPE,
        height=rng.random(SHAPE),
        temperature=rng.random(SHAPE),
        moisture=rng.random(SHAPE),
        biome=rng.integers(0, 3, SHAPE),
        water=rng.random(SHAPE) < 0.4,
        sea_level=0.4,
        legend=LEGEND,
    )


# ----------------------------- validators ---------------------------------
def test_validate_int_ok():
    assert validate_int(np.int64(5), minimum=1, maximum=9) == 5


@pytest.mark.parametrize("bad", [1.5, "3", None, True])
def test_validate_int_type_errors(bad):
    with pytest.raises(TypeError):
        validate_int(bad, "x")


def test_validate_int_bounds():
    with pytest.raises(ValueError, match="x must be >= 1"):
        validate_int(0, "x", minimum=1)
    with pytest.raises(ValueError, match="x must be <= 3"):
        validate_int(4, "x", maximum=3)


def test_validate_number():
    assert validate_number(1, "n") == 1.0
    with pytest.raises(TypeError):
        validate_number("1", "n")
    with pytest.raises(TypeError):
        validate_number(True, "n")
    with pytest.raises(ValueError):
        validate_number(float("nan"), "n")
    with pytest.raises(ValueError):
        validate_number(0.0, "scale", minimum=0, exclusive_minimum=True)
    with pytest.raises(ValueError):
        validate_number(1.0, "p", maximum=1, exclusive_maximum=True)
    assert validate_number(1.0, "p", maximum=1) == 1.0


@pytest.mark.parametrize("bad,exc", [(-1, ValueError), (2**32, ValueError), (1.5, TypeError), ("1", TypeError)])
def test_validate_seed_errors(bad, exc):
    with pytest.raises(exc):
        validate_seed(bad)


def test_validate_shape():
    assert validate_shape([3, 4]) == (3, 4)
    with pytest.raises(TypeError):
        validate_shape(5)
    with pytest.raises(ValueError):
        validate_shape((1, 2, 3))
    with pytest.raises(ValueError):
        validate_shape((0, 4))
    with pytest.raises(TypeError):
        validate_shape((2.0, 4))


def test_validate_field():
    assert validate_field(np.zeros((2, 2), dtype=int)).dtype == np.float64
    with pytest.raises(TypeError):
        validate_field([[0.1]])
    with pytest.raises(TypeError):
        validate_field(np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        validate_field(np.zeros(4))
    with pytest.raises(ValueError):
        validate_field(np.zeros((2, 2)), shape=(3, 3))
    with pytest.raises(ValueError):
        validate_field(np.full((2, 2), 1.5))
    with pytest.raises(ValueError):
        validate_field(np.full((2, 2), np.nan))


def test_validate_label_map():
    labels = np.array([[0, 1], [1, 0]])
    assert validate_label_map(labels, legend={0: "a", 1: "b"}) is labels
    with pytest.raises(TypeError):
        validate_label_map(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="missing from the legend"):
        validate_label_map(labels, legend={0: "a"})
    with pytest.raises(ValueError, match="negative"):
        validate_label_map(np.array([[-1, 0]]))


def test_validate_mask():
    validate_mask(np.zeros((2, 2), dtype=bool))
    with pytest.raises(TypeError):
        validate_mask(np.zeros((2, 2)))


def test_validate_legend():
    assert validate_legend({np.int64(1): "a"}) == {1: "a"}
    with pytest.raises(TypeError):
        validate_legend([1])
    with pytest.raises(TypeError):
        validate_legend({0: 5})
    with pytest.raises(TypeError):
        validate_legend({"a": "b"})


# ----------------------------- decorators ---------------------------------
def test_optional_passes_none():
    assert optional(validate_seed)(None, "seed") is None
    assert optional(validate_seed)(3, "seed") == 3


def test_validate_args():
    @validate_args(seed=validate_seed, octaves=partial(validate_int, minimum=1))
    def f(seed, octaves=5):
        return seed, octaves

    assert f(1) == (1, 5)
    assert f(np.int32(2), octaves=3) == (2, 3)
    with pytest.raises(ValueError, match="octaves"):
        f(1, octaves=0)
    with pytest.raises(TypeError, match="seed"):
        f("1")


def test_validate_args_decoration_errors():
    with pytest.raises(TypeError):
        validate_args(missing=validate_seed)(lambda x: x)
    with pytest.raises(TypeError):
        validate_args(x=5)


def test_validate_args_keeps_metadata():
    @validate_args(seed=validate_seed)
    def documented(seed):
        """Doc."""

    assert documented.__name__ == "documented" and documented.__doc__ == "Doc."


def test_cache_array_hits_and_copies():
    calls = []

    @cache_array(maxsize=2)
    def ramp(n, offset=0.0):
        calls.append(n)
        return np.arange(n, dtype=float) + offset

    a = ramp(3)
    a[:] = -1  # mutating the result must not poison the cache
    b = ramp(3)
    assert calls == [3]
    assert np.array_equal(b, [0, 1, 2])
    assert ramp(3, offset=0.0) is not None and ramp.cache_info()["hits"] == 2


def test_cache_array_eviction_and_clear():
    @cache_array(maxsize=2)
    def f(n):
        return np.zeros(n)

    f(1), f(2), f(3)
    assert ramp_size(f) == 2
    f.cache_clear()
    assert f.cache_info() == {"hits": 0, "misses": 0, "size": 0}


def ramp_size(func):
    return func.cache_info()["size"]


def test_cache_array_unhashable_and_errors():
    @cache_array()
    def f(values):
        return np.array(values, dtype=float)

    assert f([1, 2]).tolist() == [1.0, 2.0]  # list is unhashable -> not cached
    assert f.cache_info()["size"] == 0

    @cache_array()
    def bad(n):
        return [n]

    with pytest.raises(TypeError):
        bad(1)
    with pytest.raises(ValueError):
        cache_array(maxsize=0)
    with pytest.raises(TypeError):
        cache_array(maxsize=1.5)


def test_requires_layers():
    @requires_layers("height", "water")
    def f(world):
        return "ok"

    with pytest.raises(TypeError):
        f("not a world")
    world = World(seed=1, shape=(2, 2), height=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="water"):
        f(world)
    world.set_layer("water", np.zeros((2, 2), dtype=bool))
    assert f(world) == "ok"


# ------------------------------- World ------------------------------------
def test_world_minimal():
    w = World(seed=1, shape=[3, 4])
    assert w.shape == (3, 4) and w.sea_level == 0.5
    assert not any(w.has_layer(n) for n in ("height", "temperature", "moisture", "biome", "water"))


def test_world_validates_constructor():
    with pytest.raises(ValueError):
        World(seed=-1, shape=(2, 2))
    with pytest.raises(TypeError):
        World(seed=1.0, shape=(2, 2))
    with pytest.raises(ValueError):
        World(seed=1, shape=(0, 2))
    with pytest.raises(ValueError):
        World(seed=1, shape=(2, 2), sea_level=1.5)
    with pytest.raises(ValueError):
        World(seed=1, shape=(2, 2), height=np.zeros((3, 3)))
    with pytest.raises(TypeError):
        World(seed=1, shape=(2, 2), water=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        World(seed=1, shape=(2, 2), biome=np.array([[0, 9], [0, 0]]), legend={0: "a"})


def test_world_layer_api(full_world):
    full_world.require("height", "water")
    with pytest.raises(ValueError):
        World(seed=1, shape=(2, 2)).require("biome", "water")
    with pytest.raises(ValueError):
        full_world.has_layer("nope")
    with pytest.raises(ValueError):
        full_world.set_layer("nope", np.zeros(SHAPE))
    with pytest.raises(ValueError):
        full_world.set_layer("height", np.full(SHAPE, 2.0))


def test_biome_fractions(full_world):
    fractions = full_world.biome_fractions()
    assert set(fractions) <= set(LEGEND.values())
    assert pytest.approx(sum(fractions.values())) == 1.0
    plain = World(seed=1, shape=(2, 2), biome=np.array([[0, 0], [0, 1]]))
    assert plain.biome_fractions() == {0: 0.75, 1: 0.25}
    with pytest.raises(ValueError):
        World(seed=1, shape=(2, 2)).biome_fractions()


def test_copy_is_independent(full_world):
    clone = full_world.copy()
    clone.height[:] = 0
    clone.legend[0] = "changed"
    assert full_world.height.any() and full_world.legend[0] == "ocean"
    assert clone.seed == full_world.seed and clone.sea_level == full_world.sea_level


def test_save_load_roundtrip(tmp_path, full_world):
    path = full_world.save(tmp_path / "world.npz")
    loaded = World.load(path)
    assert (loaded.seed, loaded.shape, loaded.sea_level) == (42, SHAPE, 0.4)
    assert loaded.legend == LEGEND
    for name in ("height", "temperature", "moisture", "biome", "water"):
        assert np.array_equal(getattr(loaded, name), getattr(full_world, name))


def test_save_load_partial_world(tmp_path):
    loaded = World.load(World(seed=5, shape=(3, 3)).save(tmp_path / "w.npz"))
    assert loaded.seed == 5 and loaded.legend is None and loaded.height is None
