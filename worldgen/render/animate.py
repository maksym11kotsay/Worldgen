"""Animation: write a sequence of frames as a looping GIF."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np
from PIL import Image

from ..core import validate_int, validate_number
from .colormaps import apply_colormap, palette_to_lut
from .static import to_image

__all__ = ["save_gif"]

# Used for integer/bool frames when no palette is given.
_DEFAULT_STATE_COLORS = np.array(
    [(20, 20, 24), (46, 160, 67), (255, 120, 20), (110, 100, 100),
     (66, 133, 244), (250, 200, 60), (150, 60, 180), (220, 60, 100)],
    dtype=np.uint8,
)


def _frame_to_rgb(frame: Any, index: int, lut: Optional[np.ndarray], defined: Optional[set]) -> np.ndarray:
    """Convert one frame (RGB image, state map or float field) to an RGB array."""
    array = np.asarray(getattr(frame, "cells", frame))  # accepts automata Grid objects too
    if array.ndim == 3:
        if array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError(f"frame {index}: a 3D frame must be uint8 with shape (H, W, 3)")
        return array
    if array.ndim != 2:
        raise ValueError(f"frame {index}: expected a 2D or (H, W, 3) array, got {array.ndim}D")
    if array.dtype == np.bool_:
        array = array.astype(np.int64)
    if array.dtype.kind in "iu":
        if array.size and array.min() < 0:
            raise ValueError(f"frame {index}: state values must be >= 0")
        if lut is None:
            return _DEFAULT_STATE_COLORS[array % len(_DEFAULT_STATE_COLORS)]
        missing = set(np.unique(array).tolist()) - defined
        if missing:
            raise ValueError(f"frame {index}: states {sorted(missing)} are missing from the palette")
        return lut[array]
    if array.dtype.kind == "f":
        if lut is not None:
            raise TypeError(f"frame {index}: a palette cannot be used with float frames")
        try:
            return apply_colormap(array, "gray")
        except ValueError as exc:
            raise ValueError(f"frame {index}: {exc}") from None
    raise TypeError(f"frame {index}: unsupported dtype {array.dtype}")


def save_gif(
    frames: Iterable[Any],
    path: Union[str, Path],
    fps: float = 10,
    *,
    palette: Optional[dict[int, Any]] = None,
    scale: int = 1,
    loop: int = 0,
    hold_last: float = 0.0,
) -> Path:
    """Write frames to an animated GIF.

    ``frames`` may be any iterable, including a generator such as
    ``Simulator.iter_frames``: frames are converted one at a time as they arrive.
    Each frame can be an array or any object with a ``cells`` array attribute
    (such as the ``Grid`` objects yielded by the automata simulator), holding

    * a ``uint8`` RGB array ``(H, W, 3)``;
    * an integer/bool state array ``(H, W)`` (coloured through ``palette``);
    * a float field ``(H, W)`` in ``[0, 1]`` (drawn in grey).

    Parameters
    ----------
    frames : iterable
        The frames, all of the same size.
    path : str or pathlib.Path
        Destination ``.gif`` file.
    fps : float, optional
        Frames per second, in ``(0, 100]``.
    palette : dict, optional
        ``{state: (r, g, b)}`` for integer/bool frames. Without it a built-in
        palette is used (state 0 dark, 1 green, 2 orange, ...).
    scale : int, optional
        Integer enlargement of every pixel.
    loop : int, optional
        Number of repeats; ``0`` means forever.
    hold_last : float, optional
        Extra seconds to keep the last frame on screen.

    Returns
    -------
    pathlib.Path
        The written path.

    Raises
    ------
    TypeError
        If an argument or a frame has the wrong type.
    ValueError
        If ``frames`` is empty, frames differ in size, a state is missing from
        ``palette`` or a number is out of range.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> import numpy as np, tempfile, os
    >>> frames = (np.eye(4, dtype=int) * k for k in range(1, 4))
    >>> p = save_gif(frames, os.path.join(tempfile.mkdtemp(), "a.gif"), fps=5)
    >>> p.suffix
    '.gif'
    """
    fps = validate_number(fps, "fps", minimum=0.0, maximum=100.0, exclusive_minimum=True)
    scale = validate_int(scale, "scale", minimum=1)
    loop = validate_int(loop, "loop", minimum=0)
    hold_last = validate_number(hold_last, "hold_last", minimum=0.0)
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be a string or Path, got {type(path).__name__}")
    try:
        iterator = iter(frames)
    except TypeError:
        raise TypeError(f"frames must be iterable, got {type(frames).__name__}") from None
    lut = defined = None
    if palette is not None:
        lut = palette_to_lut(palette)
        defined = {int(k) for k in palette}

    images: list[Image.Image] = []
    size: Optional[tuple[int, ...]] = None
    for index, frame in enumerate(iterator):
        rgb = _frame_to_rgb(frame, index, lut, defined)
        if size is None:
            size = rgb.shape
        elif rgb.shape != size:
            raise ValueError(f"frame {index} has shape {rgb.shape[:2]}, expected {size[:2]}")
        images.append(to_image(rgb, scale))
    if not images:
        raise ValueError("frames is empty")

    delay = max(10, round(1000 / fps))  # GIF timing has a 10 ms resolution
    durations = [delay] * len(images)
    durations[-1] += round(hold_last * 1000)
    path = Path(path)
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=loop, disposal=2)
    return path
