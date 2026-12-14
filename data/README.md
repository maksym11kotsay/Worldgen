# Data

## `carpathians_dem.npy`

A real elevation model used for the real-data comparison (SPEC section 6).

| | |
|---|---|
| Area | Chornohora massif, Ukrainian Carpathians (about 24.11-24.79 E, 47.98-48.43 N, roughly 50 x 50 km) |
| Contents | 512 x 512 array of `float32`, elevation in **metres** (381 m ... 2033 m) |
| Cell size | about 100 m (the source data is 30 m, block-averaged) |
| Made by | `scripts/make_dem_crop.py` from a 30 m global DEM GeoTIFF (6589 x 13352 cells, EPSG:4326) |

The original GeoTIFF is about 350 MB and is **not** stored in the repository (GitHub rejects files above 100 MB).
Only the small crop is committed. To rebuild it:

```bash
pip install -e .[dem]
python scripts/make_dem_crop.py path/to/output_hh.tif
```

**Source and licence:** TODO - write here the name of the elevation dataset and the website it was downloaded from
(for example "Copernicus GLO-30 via OpenTopography"), together with the required attribution. This is needed for the report.
