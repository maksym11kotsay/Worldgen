"""Command line interface: ``worldgen generate | simulate | compare``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

from .core import World, validate_int, validate_number, validate_seed
from .pipeline import generate_world, setup_forest_fire
from .render.animate import save_gif
from .render.static import PANELS, plot_comparison, render_world, save_figure, save_image

__all__ = ["build_parser", "main"]

RULES = ("forest-fire", "life", "caves")
DEFAULT_STEPS = {"forest-fire": 60, "life": 60, "caves": 5}
FIRE_COLOR = (255, 120, 20)
ASH_COLOR = (45, 40, 40)


def _build_world(seed: int, size: int, sea_level: float) -> World:
    """Generate a square world (a separate function so tests can replace it)."""
    return generate_world(seed, (size, size), sea_level=sea_level)


# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------
def _cmd_generate(args: argparse.Namespace) -> int:
    """Execute ``worldgen generate``."""
    seed = validate_seed(args.seed)
    size = validate_int(args.size, "size", minimum=8, maximum=4096)
    sea_level = validate_number(args.sea_level, "sea_level", minimum=0.0, maximum=1.0)
    world = _build_world(seed, size, sea_level)
    image = render_world(world, show=tuple(args.show), shade=not args.no_shade)
    print(f"saved {save_image(image, args.out, scale=args.scale)}")
    return 0


# --------------------------------------------------------------------------
# simulate
# --------------------------------------------------------------------------
def _fire_frames(world: World, frames) -> Iterator[np.ndarray]:
    """Turn automaton states into RGB images: the biome map with fire and ash on top."""
    from .automata import ForestFireRule

    base = render_world(world, show="biome")
    for frame in frames:
        image = base.copy()
        image[frame.cells == ForestFireRule.BURNING] = FIRE_COLOR
        image[frame.cells == ForestFireRule.BURNED] = ASH_COLOR
        yield image


def _cmd_simulate(args: argparse.Namespace) -> int:
    """Execute ``worldgen simulate``."""
    from .automata import CaveRule, Grid, LifeRule, Simulator

    seed = validate_seed(args.seed)
    size = validate_int(args.size, "size", minimum=8, maximum=1024)
    steps = validate_int(DEFAULT_STEPS[args.rule] if args.steps is None else args.steps, "steps", minimum=1)
    spread = validate_number(args.spread, "spread", minimum=0.0, maximum=1.0)
    palette = None
    if args.rule == "forest-fire":
        world = _build_world(seed, size, 0.5)
        grid, rule = setup_forest_fire(world, seed, spread)
        convert = lambda frames: _fire_frames(world, frames)  # noqa: E731
    elif args.rule == "life":
        grid = Grid((size, size), boundary="wrap").randomize(seed=seed, p_active=0.3)
        rule, convert = LifeRule(), (lambda frames: frames)
        palette = {0: (15, 15, 25), 1: (120, 255, 150)}
    else:
        grid = Grid((size, size), boundary="wall").randomize(seed=seed, p_active=0.6)
        rule, convert = CaveRule(), (lambda frames: frames)
        palette = {0: (205, 190, 165), 1: (40, 40, 50)}
    frames = convert(Simulator(rule).iter_frames(grid, steps))
    path = save_gif(frames, args.out, fps=args.fps, palette=palette, scale=args.scale, hold_last=1.0)
    print(f"saved {path}")
    return 0


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------
def _cmd_compare(args: argparse.Namespace) -> int:
    """Execute ``worldgen compare``."""
    from .analysis import crop_resample, load_dem
    from .analysis.compare import compare_terrains, fit_noise_params, terrain_distance
    from .terrain.heightmap import generate_heightmap

    seed = validate_seed(args.seed)
    size = validate_int(args.size, "size", minimum=16, maximum=1024)
    region = None if args.region is None else tuple(args.region)
    real = crop_resample(load_dem(args.dem, region=region), (size, size))
    generated = generate_heightmap((size, size), seed)
    print(f"default generator: distance to the real terrain = {terrain_distance(real, generated):.4f}")
    if args.fit:
        result = fit_noise_params(real)
        generated = generate_heightmap((size, size), seed, **result.params)
        print(f"fitted parameters: {result.params}")
        print(f"fitted generator:  distance to the real terrain = {terrain_distance(real, generated):.4f}")
    table = compare_terrains(real, generated)
    print(table.round(4).to_string())
    if args.csv:
        table.to_csv(args.csv)
        print(f"saved {args.csv}")
    titles = ("Real terrain", "Generated (fitted)" if args.fit else "Generated (defaults)")
    print(f"saved {save_figure(plot_comparison(real, generated, titles=titles), args.out)}")
    return 0


# --------------------------------------------------------------------------
# parser and entry point
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser of the ``worldgen`` command.

    Returns
    -------
    argparse.ArgumentParser
        Parser with the ``generate``, ``simulate`` and ``compare`` sub-commands.

    Examples
    --------
    >>> build_parser().parse_args(["generate", "--seed", "7"]).seed
    7
    >>> build_parser().parse_args(["simulate", "--rule", "life"]).rule
    'life'
    """
    parser = argparse.ArgumentParser(prog="worldgen", description="Procedural 2D world generation")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate a world and save it as a PNG image")
    gen.add_argument("--seed", type=int, default=42, help="world seed (default: 42)")
    gen.add_argument("--size", type=int, default=256, help="map side in cells, 8..4096 (default: 256)")
    gen.add_argument("--sea-level", type=float, default=0.5, help="sea level in [0, 1] (default: 0.5)")
    gen.add_argument("--show", nargs="+", default=["biome", "height"], choices=PANELS,
                     help="panels to draw, left to right (default: biome height)")
    gen.add_argument("--scale", type=int, default=1, help="pixel enlargement factor (default: 1)")
    gen.add_argument("--no-shade", action="store_true", help="disable relief shading")
    gen.add_argument("--out", default="world.png", help="output image path (default: world.png)")

    sim = sub.add_parser("simulate", help="run a cellular automaton and save it as a GIF")
    sim.add_argument("--rule", choices=RULES, default="forest-fire", help="automaton (default: forest-fire)")
    sim.add_argument("--seed", type=int, default=42, help="seed of the world / initial state (default: 42)")
    sim.add_argument("--size", type=int, default=128, help="grid side in cells (default: 128)")
    sim.add_argument("--steps", type=int, default=None, help="number of steps (default depends on the rule)")
    sim.add_argument("--spread", type=float, default=0.6, help="fire spread probability (default: 0.6)")
    sim.add_argument("--fps", type=float, default=10, help="frames per second (default: 10)")
    sim.add_argument("--scale", type=int, default=4, help="pixel enlargement factor (default: 4)")
    sim.add_argument("--out", default="simulation.gif", help="output GIF path (default: simulation.gif)")

    cmp_ = sub.add_parser("compare", help="compare generated terrain with a real DEM")
    cmp_.add_argument("--dem", required=True, help="real elevation file (.npy, .asc, .csv or .tif)")
    cmp_.add_argument("--region", nargs=4, type=int, metavar=("ROW0", "ROW1", "COL0", "COL1"),
                      help="pixel window to cut out of the DEM")
    cmp_.add_argument("--seed", type=int, default=42, help="seed of the generated terrain (default: 42)")
    cmp_.add_argument("--size", type=int, default=128, help="comparison grid side (default: 128)")
    cmp_.add_argument("--fit", action="store_true", help="fit the generator parameters to the DEM first")
    cmp_.add_argument("--csv", help="also save the metric table as CSV")
    cmp_.add_argument("--out", default="report.png", help="output image path (default: report.png)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of the ``worldgen`` command.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments (without the program name); ``sys.argv`` is used if omitted.

    Returns
    -------
    int
        Exit code: ``0`` on success, ``2`` for invalid input or I/O errors.

    Examples
    --------
    >>> main(["generate", "--seed", "-1"])  # doctest: +SKIP
    2
    """
    args = build_parser().parse_args(argv)
    handlers = {"generate": _cmd_generate, "simulate": _cmd_simulate, "compare": _cmd_compare}
    try:
        return handlers[args.command](args)
    except (TypeError, ValueError, OSError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
