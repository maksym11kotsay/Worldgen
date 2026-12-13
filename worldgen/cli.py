"""Command line interface: ``worldgen generate`` (more commands are added later)."""
from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .core import World, validate_int, validate_number, validate_seed
from .render.static import PANELS, render_world, save_image

__all__ = ["build_parser", "main"]


def _build_world(seed: int, size: int, sea_level: float) -> World:
    """Run the whole generation pipeline (terrain -> climate -> biomes) and return a World."""
    # Imported here so that `worldgen --help` works even if a module is broken.
    from .climate.biomes import BIOME_LEGEND, classify_biomes
    from .climate.fields import moisture_field, temperature_field
    from .terrain.heightmap import apply_sea_level, generate_heightmap

    shape = (size, size)
    height = generate_heightmap(shape, seed)
    water, _ = apply_sea_level(height, sea_level)  # keep the raw height; only the mask is needed
    temperature = temperature_field(height, seed=seed)
    moisture = moisture_field(height, water, seed=seed)
    biome = classify_biomes(height, temperature, moisture, water)
    return World(seed, shape, height=height, temperature=temperature, moisture=moisture,
                 biome=biome, water=water, sea_level=sea_level, legend=dict(BIOME_LEGEND))


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser of the ``worldgen`` command.

    Returns
    -------
    argparse.ArgumentParser
        Parser with the ``generate`` sub-command.

    Examples
    --------
    >>> build_parser().parse_args(["generate", "--seed", "7"]).seed
    7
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
    return parser


def _cmd_generate(args: argparse.Namespace) -> int:
    """Execute the ``generate`` sub-command."""
    seed = validate_seed(args.seed)
    size = validate_int(args.size, "size", minimum=8, maximum=4096)
    sea_level = validate_number(args.sea_level, "sea_level", minimum=0.0, maximum=1.0)
    world = _build_world(seed, size, sea_level)
    image = render_world(world, show=tuple(args.show), shade=not args.no_shade)
    path = save_image(image, args.out, scale=args.scale)
    print(f"saved {path}")
    return 0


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
    try:
        if args.command == "generate":
            return _cmd_generate(args)
    except (TypeError, ValueError, OSError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
