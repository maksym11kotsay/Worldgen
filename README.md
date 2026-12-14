# worldgen — процедурна генерація світів

**Курс:** Системний аналіз
**Тема:** Процедурна генерація світів
**Команда:** Nika Turok, Maksym Kotsay, Artem Malafey

---

`worldgen` is a Python library that invents 2D fantasy-world maps from a single number. Give it a seed such as `42` and
it draws seas, mountains, forests and deserts; another seed gives another world. It can also run cellular automata on the
map (a forest fire spreading through the woods, caves, the Game of Life) and compare generated terrain with **real elevation
data**. All algorithms (Perlin and Simplex noise, climate, biomes, automata, metrics) are written by the authors on top of NumPy.

![A world generated from seed 42: biomes on the left, height on the right](docs/images/world_42.png)

## Features

- **Terrain.** Perlin and Simplex gradient noise, fractal Brownian motion (fBm), ridged mountains, island shaping.
- **Climate and biomes.** Temperature and moisture fields; Whittaker-style classification into ocean, tundra, taiga, forest,
  grassland, desert, savanna, rainforest, mountain and snow.
- **Cellular automata.** Conway's Life, cave generation, elementary 1D rules and a biome-aware forest fire with wind.
- **Real-data analysis.** Load a DEM (`.tif`, `.asc`, `.csv`, `.npy`), compute statistics (histogram, slopes, power spectrum,
  coastline fractal dimension) and fit the generator parameters to the real terrain.
- **Rendering.** Biome maps with relief shading, PNG output, animated GIFs, comparison reports.
- **Deterministic.** The same seed and parameters always give the same result.

## Installation

```bash
git clone <repository-url>
cd Worldgen
pip install -e .            # the library and the `worldgen` command
pip install -e .[dev]       # + pytest, pytest-cov
pip install -e .[dem]       # + tifffile, rasterio (reading GeoTIFF files)
```

Python 3.10 or newer is required.

## Quick start: command line

```bash
worldgen generate --seed 42 --size 256 --out world.png      # a map: biomes + height
worldgen simulate --rule forest-fire --out fire.gif         # a fire spreading through the forests
worldgen simulate --rule caves --seed 7 --out caves.gif     # a cave system growing from noise
worldgen compare --dem data/carpathians_dem.npy --fit --out report.png   # generated vs. real terrain
```

![A forest fire on the generated world](docs/images/fire_42.gif)

Caves grow from random noise in a few steps (`worldgen simulate --rule caves --seed 7 --size 64 --scale 4 --fps 2`):

![A cave system growing from random noise](docs/images/caves_7.gif)

| Command | Main options |
|---|---|
| `generate` | `--seed`, `--size`, `--sea-level`, `--show biome height temperature moisture water`, `--scale`, `--no-shade`, `--out` |
| `simulate` | `--rule forest-fire\|life\|caves`, `--seed`, `--size`, `--steps`, `--spread`, `--fps`, `--scale`, `--out` |
| `compare` | `--dem` (required), `--region ROW0 ROW1 COL0 COL1`, `--seed`, `--size`, `--fit`, `--csv`, `--out` |

Invalid input never produces a traceback: the command prints `error: ...` and exits with code 2.

## Quick start: Python

```python
from worldgen import generate_world
from worldgen.render import render_world, save_image

world = generate_world(seed=42, shape=(160, 160))        # terrain -> climate -> biomes
save_image(render_world(world), "world.png", scale=2)
print(world.biome_fractions())                           # share of each biome
```

Forest fire as an animation (`iter_frames` is a generator, so frames are drawn one by one):

```python
from worldgen.automata import Simulator
from worldgen.pipeline import setup_forest_fire
from worldgen.render import save_gif

grid, rule = setup_forest_fire(world, seed=42)           # trees on flammable biomes, one fire
save_gif(Simulator(rule).iter_frames(grid, 60), "fire.gif", fps=10, scale=3)
```

## How it works

1. **Heights.** Plain random numbers would give noise like a TV without signal. Perlin noise gives smooth, natural-looking
   relief; several octaves (fBm) add detail at every scale. Low values become sea, high values mountains.
2. **Climate and biomes.** Every cell gets a temperature (colder in the north and at altitude) and a moisture value
   (wetter near water). The pair, together with height, selects the biome.
3. **Cellular automata.** Simple local rules on a grid ("a cell with too many live neighbours dies") produce complex
   patterns. Here they build caves and simulate how fire spreads through forests of different flammability.

Details: [noise](docs/noise_theory.md), [terrain](docs/terrain_theory.md), [climate and fire](docs/climate_and_fire.md),
[automata](docs/automata_grid_and_rule.md), [analysis](docs/analysis_theory.md).

## Real-data comparison

[`notebooks/real_data_comparison.ipynb`](notebooks/real_data_comparison.ipynb) compares the generator with a real 30 m elevation
model of the Chornohora massif in the Carpathians ([`data/`](data/README.md)). With default parameters the terrain statistics differ
clearly from the real mountains (terrain distance 0.343). After `fit_noise_params` has tuned `scale`, `octaves`,
`persistence` and `power`, the distance falls to 0.057: the spread of heights, mean slope, spectral exponent and coastline
dimension all match the real data.

![Real terrain vs. fitted generated terrain](docs/images/comparison.png)

## Package structure

```
worldgen/
  core.py           World dataclass, validators, decorators (validate_args, cache_array, requires_layers)
  pipeline.py       generate_world(), setup_forest_fire()
  noise/            PerlinNoise, SimplexNoise, fbm(), ridged()
  terrain/          generate_heightmap(), apply_sea_level(), island_mask()
  climate/          temperature_field(), moisture_field(), classify_biomes(), BIOME_LEGEND
  automata/         Grid, Rule, LifeRule, CaveRule, ElementaryRule, ForestFireRule, Simulator
  analysis/         load_dem(), crop_resample(), metrics, compare_terrains(), fit_noise_params()
  render/           palettes, render_world(), plot_comparison(), save_image(), save_gif()
  cli.py            the `worldgen` command
tests/              pytest test suite
notebooks/          real-data comparison notebook
data/               real DEM used by the notebook
docs/               theory notes and example scripts
prompts/            saved AI prompts (for the report)
SPEC.md             specification of the project
```

Modules exchange data only through the `World` dataclass and plain NumPy arrays.

## Testing

```bash
pytest --cov=worldgen --cov-report=term-missing
```

The test suite covers noise determinism and ranges, validation errors, known Game of Life patterns, climate monotonicity,
metrics on synthetic terrains with known answers, rendering and the command line. Coverage is about 95 % (the target is 80 %).
GitHub Actions runs the tests on Python 3.10, 3.11 and 3.12 for every push.

## Authors

Nika Turok, Maksym Kotsay, Artem Malafey. Course: Systems Analysis (Системний аналіз).

## License

MIT, see [LICENSE](LICENSE).
