"""One-call world generation: terrain -> climate -> biomes."""
from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

from .automata import ForestFireRule, Grid
from .climate.biomes import BIOME_LEGEND, classify_biomes
from .climate.fields import moisture_field, temperature_field
from .core import World, validate_args, validate_number, validate_seed, validate_shape
from .terrain.heightmap import apply_sea_level, generate_heightmap

__all__ = ["generate_world", "setup_forest_fire", "FLAMMABILITY"]

# How easily each biome burns (0 = never); keys are biome names from the world legend.
FLAMMABILITY: dict[str, float] = {
    "forest": 0.9, "rainforest": 0.8, "taiga": 0.9, "savanna": 0.7, "grassland": 0.6, "tundra": 0.15,
}


@validate_args(
    seed=validate_seed,
    shape=validate_shape,
    sea_level=partial(validate_number, minimum=0.0, maximum=1.0),
)
def generate_world(
    seed: int = 42,
    shape: tuple[int, int] = (256, 256),
    sea_level: float = 0.5,
    **heightmap_params: Any,
) -> World:
    """Generate a complete world from a seed.

    Runs the whole pipeline: height map, sea mask, temperature and moisture
    fields, biome classification. The same arguments always give the same world.

    Parameters
    ----------
    seed : int, optional
        World seed, ``0 .. 2**32 - 1``.
    shape : tuple of int, optional
        ``(H, W)`` of the map.
    sea_level : float, optional
        Height of the sea in ``[0, 1]``; larger values give more water.
    **heightmap_params
        Extra arguments for :func:`worldgen.terrain.heightmap.generate_heightmap`
        (``scale``, ``octaves``, ``persistence``, ``mountains``, ``island_falloff`` ...).

    Returns
    -------
    World
        A world with all layers filled and the biome legend set.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is out of range.

    Examples
    --------
    >>> world = generate_world(seed=1, shape=(32, 32))
    >>> world.shape, world.has_layer("biome")
    ((32, 32), True)
    >>> import numpy as np
    >>> bool(np.array_equal(generate_world(1, (32, 32)).biome, world.biome))
    True
    """
    height = generate_heightmap(shape, seed, **heightmap_params)
    water, _ = apply_sea_level(height, sea_level)  # only the mask is needed; keep the raw height
    temperature = temperature_field(height, seed=seed)
    moisture = moisture_field(height, water, seed=seed)
    biome = classify_biomes(height, temperature, moisture, water)
    return World(
        seed, shape, height=height, temperature=temperature, moisture=moisture,
        biome=biome, water=water, sea_level=sea_level, legend=dict(BIOME_LEGEND),
    )


def setup_forest_fire(world: World, seed: int = 0, spread_prob: float = 0.6) -> tuple[Grid, ForestFireRule]:
    """Prepare a biome-aware forest fire on a generated world.

    Trees stand on flammable biomes (see :data:`FLAMMABILITY`); one tree inside a
    dense, highly flammable forest is set on fire. Run the result with
    ``Simulator(rule).iter_frames(grid, steps)``.

    Parameters
    ----------
    world : World
        A world with the ``biome`` layer and its legend.
    seed : int, optional
        Seed for the choice of the ignition point and for the fire randomness.
    spread_prob : float, optional
        Base probability that fire spreads to a neighbouring tree, in ``[0, 1]``.

    Returns
    -------
    tuple
        ``(grid, rule)``: the initial :class:`~worldgen.automata.Grid` and the
        :class:`~worldgen.automata.ForestFireRule` to simulate it with.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the world has no ``biome``/legend or no flammable land.

    Examples
    --------
    >>> world = generate_world(42, (64, 64))
    >>> grid, rule = setup_forest_fire(world, seed=1)
    >>> int((grid.cells == ForestFireRule.BURNING).sum())
    1
    """
    if not isinstance(world, World):
        raise TypeError(f"world must be a World, got {type(world).__name__}")
    seed = validate_seed(seed)
    spread_prob = validate_number(spread_prob, "spread_prob", minimum=0.0, maximum=1.0)
    world.require("biome")
    if not world.legend:
        raise ValueError("the world needs a biome legend to know which biomes can burn")
    flammability = {label: FLAMMABILITY.get(name, 0.0) for label, name in world.legend.items()}
    weight = np.zeros(world.shape)
    for label, value in flammability.items():
        weight[world.biome == label] = value
    trees = weight > 0
    if not trees.any():
        raise ValueError("this world has no flammable land; try another seed or a lower sea level")
    # Ignite inside a dense, highly flammable forest, otherwise the fire may die at once.
    density = uniform_filter(weight, size=9)
    candidates = np.argwhere(trees & (density >= np.percentile(density[trees], 90)))
    y, x = candidates[np.random.default_rng(seed).integers(len(candidates))]
    grid = Grid(world.shape, boundary="wall")
    grid.cells[:] = trees.astype(grid.cells.dtype)
    grid.cells[y, x] = ForestFireRule.BURNING
    rule = ForestFireRule(growth_prob=0.01, lightning_prob=0.0, spread_prob=spread_prob,
                          biome_flammability=flammability, biome_map=world.biome, seed=seed)
    return grid, rule
