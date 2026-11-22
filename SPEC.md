# SPEC: worldgen — procedural 2D world generation library

Status: DRAFT v0.1 (to be reviewed and edited by the team before code generation)

## 1. Purpose

`worldgen` is a Python package for generating, simulating, analysing and
visualising 2D fantasy-world maps. A world is produced deterministically from
an integer seed. The package combines:

- gradient noise (Perlin, Simplex, fBm) for terrain;
- climate fields (temperature, moisture) and biome classification;
- cellular automata (caves, islands, forest-fire and growth simulation);
- an analysis module that compares generated terrain with real elevation
  data (DEM) and fits generator parameters to it.

All core algorithms are implemented by the authors on top of NumPy. SciPy,
pandas and matplotlib are used for optimisation, tabular results and plotting.

## 2. Global requirements

| ID | Requirement |
|----|-------------|
| G1 | Python >= 3.10. Dependencies: numpy, scipy, pandas, matplotlib, pillow (GIF), optional rasterio/tifffile (DEM loading). |
| G2 | Every public function and method validates its inputs and raises `TypeError` / `ValueError` with a clear message. |
| G3 | Every public class, method and function has a full docstring (summary, Parameters, Returns, Raises, Examples). Private helpers have a one-line docstring. |
| G4 | Pythonic style: PEP 8, type hints everywhere, snake_case, no mutable default arguments, f-strings, dataclasses where suitable. |
| G5 | OOP for stateful objects (`World`, `Grid`, `Rule`), functional style (pure functions) for map transformations. |
| G6 | Course-lecture tools must be used meaningfully: at least one custom decorator (argument validation and/or noise caching) and at least one generator (frame-by-frame automaton steps). |
| G7 | Determinism: same `seed` and parameters always give the same result. |
| G8 | All README content (except the title block) and all code comments are in English. |
| G9 | Test suite in pytest, target coverage >= 80%. |

## 3. Data contract

- A **field** is a `numpy.ndarray` of shape `(H, W)`, dtype `float64`, values in `[0, 1]` unless stated otherwise.
- A **label map** is an `ndarray` of shape `(H, W)`, dtype `int`, with an accompanying `dict[int, str]` legend.
- `World` is a dataclass holding: `seed`, `shape`, `height`, `temperature`, `moisture`, `biome`, `water` (bool mask), `sea_level`.
- Modules communicate only through `World` and plain arrays; no module imports a sibling's internals.

## 4. Package structure

```
worldgen/
  LICENSE
  README.md
  SPEC.md
  pyproject.toml
  prompts/                 # saved AI prompts (needed for the report)
  notebooks/
    real_data_comparison.ipynb
  docs/
  worldgen/
    __init__.py            # public API re-exports, __version__
    core.py                # World dataclass, validators, decorators
    noise/
      __init__.py
      perlin.py            # PerlinNoise
      simplex.py           # SimplexNoise
      fractal.py           # fbm(), ridged()
    terrain/
      __init__.py
      heightmap.py         # generate_heightmap(), apply_sea_level()
      shaping.py           # island_mask(), normalize()
    climate/
      __init__.py
      fields.py            # temperature_field(), moisture_field()
      biomes.py            # classify_biomes(), BIOME_LEGEND
    automata/
      __init__.py
      grid.py              # Grid
      rules.py             # Rule, LifeRule, CaveRule, ElementaryRule, ForestFireRule
      simulator.py         # Simulator, step generator
    analysis/
      __init__.py
      dem.py               # load_dem(), crop_resample()
      metrics.py           # elevation_histogram(), slope_distribution(), power_spectrum(), box_counting_dimension(), land_fraction()
      compare.py           # compare_terrains(), fit_noise_params()
    render/
      __init__.py
      colormaps.py         # terrain and biome palettes
      static.py            # render_world(), render_field(), plot_comparison()
      animate.py           # save_gif()
    cli.py                 # `worldgen generate|simulate|compare`
  tests/
```

## 5. Module specifications

### 5.1 noise
- `PerlinNoise(seed: int)` with `sample(x, y)` and `grid(shape, scale) -> ndarray`.
- `SimplexNoise(seed: int)` with the same interface.
- `fbm(noise, shape, scale, octaves=5, persistence=0.5, lacunarity=2.0) -> ndarray`.
- Validation: `shape` positive ints, `scale > 0`, `octaves >= 1`, `0 < persistence <= 1`, `lacunarity >= 1`.
- Noise values are normalised to `[0, 1]`.

### 5.2 terrain
- `generate_heightmap(shape, seed, noise="perlin", **fbm_params) -> ndarray`.
- `apply_sea_level(height, sea_level) -> (water_mask, height)`.
- `island_mask(shape, falloff)` for optional continent shaping.

### 5.3 climate and biomes
- `temperature_field(height, latitude_weight, altitude_weight, noise_amplitude, seed)`: `T = f(latitude) - k * height + small noise`.
- `moisture_field(height, water, seed, ...)`: distance to water plus an independent noise layer.
- `classify_biomes(height, temperature, moisture, water) -> label map` using a Whittaker-style lookup table (ocean, tundra, taiga, forest, grassland, desert, savanna, rainforest, mountain, snow).

### 5.4 automata
- `Grid(shape, boundary="wrap" | "wall")`, supports random fill with a seed.
- Abstract `Rule` with `step(grid) -> Grid`; concrete rules: Conway's Life, cave smoothing (4-5 rule), 1D elementary rules (30, 110), forest-fire (growth probability, lightning probability, wind optional).
- `Simulator(rule).run(grid, steps)` returns the final grid; `Simulator.iter_frames(grid, steps)` is a generator yielding each state.
- Biome-aware forest fire: flammability depends on the biome label map.

### 5.5 analysis
- `load_dem(path, region=None) -> ndarray` (GeoTIFF or `.npy`), `crop_resample(dem, shape)`.
- Metrics: elevation histogram, land fraction, slope distribution, radial power spectrum, box-counting dimension of the coastline.
- `compare_terrains(real, generated) -> pandas.DataFrame` of metric differences.
- `fit_noise_params(real, shape, seed, ...)` grid search or `scipy.optimize` over scale, octaves, persistence to minimise metric distance.

### 5.6 render
- `render_world(world, show=("biome", "height"))`, `plot_comparison(real, generated)` (histograms, spectra, slopes side by side).
- `save_gif(frames, path, fps)`.

### 5.7 CLI
- `worldgen generate --seed 42 --size 512 --out world.png`
- `worldgen simulate --rule forest-fire --steps 100 --out fire.gif`
- `worldgen compare --dem region.tif --out report.png`

## 6. Real-data example (notebook)

`notebooks/real_data_comparison.ipynb` must:
1. load a real DEM of one region and display it;
2. generate a world with default parameters and display both;
3. plot comparison metrics (histograms, slope, spectrum, coastline dimension);
4. fit parameters, regenerate, and show the reduced difference;
5. run biomes and a forest-fire simulation on the fitted world.

## 7. Testing

- Noise: determinism, value range, shape, input validation errors.
- Automata: known Game of Life patterns (blinker, glider), boundary modes.
- Climate: monotonicity (higher altitude gives lower temperature when noise is 0).
- Analysis: metrics on synthetic inputs with known answers (e.g. flat map, linear ramp).
- CLI smoke tests.

## 8. Out of scope (bonus if time remains)

Hydraulic erosion and rivers, 3D surface view, PyPI publication.

## 9. Deliverables

Repository on GitHub/GitLab, `README.md` with a title block (course, topic, team members) followed by English content, LICENSE, API docs, example notebook, saved prompts in `prompts/`, and the report.
