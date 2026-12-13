"""Rendering: palettes, static images and animations."""
from .animate import save_gif
from .colormaps import (BIOME_COLORS, apply_colormap, biome_palette, list_colormaps,
                        palette_to_lut, terrain_colors)
from .static import hillshade, render_field, render_world, save_image, shade_rgb, to_image

__all__ = [
    "BIOME_COLORS", "apply_colormap", "biome_palette", "list_colormaps", "palette_to_lut",
    "terrain_colors", "hillshade", "shade_rgb", "render_field", "render_world",
    "to_image", "save_image", "save_gif",
]
