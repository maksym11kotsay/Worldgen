"""worldgen: procedural 2D world generation."""
from .core import World
from .pipeline import generate_world

__version__ = "0.1.0"
__all__ = ["World", "generate_world", "__version__"]
