"""Cut a small DEM out of a large GeoTIFF so it can live in the repository.

The full GeoTIFF (hundreds of MB) is NOT committed. Only the 512x512 crop made by
this script is stored in ``data/carpathians_dem.npy``.

Usage::

    python scripts/make_dem_crop.py path/to/output_hh.tif
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from worldgen.analysis import crop_resample, load_dem

# Window around Chornohora / Hoverla (48.0-48.43 N, 24.11-24.79 E) in pixel indices
# of the source file (1 arc-second grid whose top-left corner is 22.2539 E, 49.3631 N).
REGION = (3359, 4979, 6682, 9130)  # (row_start, row_stop, col_start, col_stop)
OUT_SHAPE = (512, 512)


def main(source: str) -> None:
    """Crop ``source`` to REGION, resample to OUT_SHAPE and save it as float32 ``.npy``."""
    dem = load_dem(source, region=REGION)
    small = crop_resample(dem, OUT_SHAPE).astype(np.float32)
    out = Path(__file__).resolve().parents[1] / "data" / "carpathians_dem.npy"
    out.parent.mkdir(exist_ok=True)
    np.save(out, small)
    print(f"saved {out}  shape={small.shape}  min={small.min():.0f} m  max={small.max():.0f} m")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
