# Global Solar Siting from Geospatial Embeddings

Code, model and data access for **a global 10 m map of solar PV siting suitability**, learnt from where solar has
actually been built. A random forest + MLP ensemble reads each 10 m pixel's
[AlphaEarth Foundations](https://deepmind.google/discover/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/)
(AEF) embedding (64 numbers summarising a year of satellite observations) and predicts `P(solar)`: how much the land
resembles land that later became a solar farm, two years before construction.

> 📦 **Dataset:** Global Solar PV Siting Suitability (v1.0), global at 10 m, for 2025–2030:
> DOI [10.82226/543.d.000005](https://doi.org/10.82226/543.d.000005) ·
> [browse the files](https://data.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0) ·
> free and open (CC BY 4.0), held by the UK Energy Data Centre<br>
> 📄 **Paper:** Rehman, Paletta & Song, *Global Solar Siting from Geospatial Embeddings*, Tackling Climate Change with
> Machine Learning workshop, NeurIPS 2026 — [arXiv:2611.08831](https://arxiv.org/abs/2611.08831) ([citation](#citation))

![Global solar suitability](figures/global_suitability_map.png)

*Mean suitability score per 0.1° cell (AEF 2025, linear scale); brighter = more suitable. Preview of the 10 m dataset.*

## Get the data

The full map is 855 GB, but you only need the part for your country or area. No account, sign-up or model download
is needed. Choose one of three routes:

| You want | Route |
|---|---|
| A country or area, cut to its outline, ready for GIS (**recommended**) | [1. One command](#1-a-country-or-area-in-one-command) |
| The original files for a country, without Python | [2. Download the files](#2-a-countrys-files-without-python) |
| To look at the map in QGIS before downloading anything | [3. Stream it in QGIS](#3-look-at-it-in-qgis-without-downloading) |

### 1. A country or area in one command

Install once (about 5 minutes; [Miniforge](https://conda-forge.org/download/) provides `conda`):

```bash
git clone https://github.com/Abdullahr29/Global-Solar-Siting.git
cd Global-Solar-Siting
conda env create -f environment.yml
conda activate global-solar-siting
```

Then ask for any country (name or ISO3 code), box or polygon:

```bash
python scripts/get_dataset.py --country Kenya                    # one country, clipped to its border
python scripts/get_dataset.py --country KEN --percentile         # + within-country percentiles (0-100)
python scripts/get_dataset.py --bbox 23.5 37.8 24.2 38.2         # any box: west south east north, in degrees
python scripts/get_dataset.py --region-file my_area.geojson      # your own area (GeoJSON, shapefile, GeoPackage ...)
python scripts/get_dataset.py --country Kenya --list             # preview: which files, how large
```

Only the pixels inside your region are downloaded. For example, Malta takes about 10 seconds and Kenya a few minutes,
depending on your connection. The results go to `outputs/dataset_<region>/`:

| File | What it is |
|---|---|
| `mosaic_<zone>.vrt` | **open this** in QGIS, ArcGIS or Python: the whole region as one layer (one per UTM zone) |
| `mosaic_<zone>_pct.vrt` | the same as percentiles (with `--percentile`): the share of the country's land each pixel outscores |
| `tiles/<zone>/*.tif` | the underlying Cloud-Optimised GeoTIFFs (10 m, native UTM) |
| `quicklook.png`, `run.json` | a preview image and a record of what was fetched |

Without conda: `pip install -r requirements.txt` in a Python 3.11 environment, then the same commands. A connection
drop is not a problem: re-run the same command and it skips what is already done.

### 2. A country's files, without Python

Every country has a list of its tiles. On macOS, Linux or Windows (Git Bash or WSL), this downloads Kenya's original
files into the current folder:

```bash
BASE=https://dap.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0
curl -s "$BASE/lookup/country_files/KEN.txt" | xargs -I{} curl -fO "$BASE/{}"
```

Replace `KEN` with any ISO3 code. All codes, names and download sizes are listed in
[`country_summary.csv`](https://dap.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0/lookup/country_tables/country_summary.csv).
These are whole archive tiles (about 82 km across), so tiles on a border also contain neighbouring land; route 1 clips
to the border for you. To check a file, compare `sha256sum <file>` with the `sha256` column of
[`index/tiles.csv`](https://dap.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0/index/tiles.csv).

### 3. Look at it in QGIS without downloading

Each country has a ready-made mosaic per UTM zone that QGIS can stream, loading only the part on screen:

1. **Layer ▸ Add Layer ▸ Add Raster Layer…**; set *Source type* to **Protocol: HTTP(S), cloud, etc.**
2. Paste a mosaic URL as the URI, for example Kenya's zone 37N:<br>
   `https://dap.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0/mosaics/KEN_37N.vrt`<br>
   (all mosaics: [`mosaics/`](https://dap.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0/mosaics/);
   `<ISO3>_<zone>.vrt` for scores, `<ISO3>_<zone>_pct.vrt` for within-country percentiles).
3. For the colour scheme used in the paper, load the style
   [`suitability_score.qml`](https://dap.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0/docs/styles/suitability_score.qml)
   (*Layer Properties ▸ Style ▸ Load Style*).

### Reading the values

- Each pixel holds a **suitability score from 0 to 1**: how closely the land resembles land that later became a
  utility-scale solar farm. It ranks land for siting. It is not solar resource, yield, or a forecast that a pixel
  will be built on.
- Files store whole numbers 0–250. **Score = value × 0.004**, and **255 = no data** (sea, outside the land mask). The
  scale is stored in each file, so QGIS shows 0–1 directly. In Python:

  ```python
  import rasterio
  with rasterio.open("outputs/dataset_kenya/mosaic_37N.vrt") as src:
      # a 100 m overview (a full country at 10 m can be billions of pixels)
      codes = src.read(1, masked=True, out_shape=(src.height // 10, src.width // 10))
      score = codes * 0.004                             # 0-1; no-data pixels are masked
  ```

- Scores can be compared across the globe, but some countries' scores fall in a narrow band. For national maps,
  **percentiles** (`--percentile`, or the `_pct.vrt` mosaics) are usually the better view.
- Full description, file layout, land mask and known limitations: [`docs/dataset.md`](docs/dataset.md). Please
  [cite the dataset](#citation) if you use it.

---

**What else you can do with this repository**

| | | |
|---|---|---|
| **Map any region, any year** | country, bounding box or your own polygon; AEF 2017 onwards; runs on a laptop, no Earth Engine | [`scripts/predict.py`](#map-any-region-and-year) |
| **Use the released dataset** | download a country or area of the global map, as raw scores or within-country percentiles | [`scripts/get_dataset.py`](#get-the-data) |
| **Validate a map** | score solar sites built after the map's year against random land | [`scripts/validate.py`](#reproduce-the-paper) |
| **Reproduce the paper** | method benchmark (Table 1), forward validation, MCDA comparison, retraining | [`docs/reproduce.md`](docs/reproduce.md) |

Headline results (paper): validated on solar built *after* the imagery in 13 countries, the ensemble separates
future solar sites from random land with a median ROC-AUC of 0.90, places 66 % of sites in the most-suitable 10 % of
land, and beats published multi-criteria (MCDA) siting by 0.06-0.30 ROC-AUC in every country.

---

## Install

Only needed to map other years or areas, or to reproduce the paper. If you only want the released map, see
[Get the data](#get-the-data): no model download is needed for that.

Works on Linux, macOS (Intel and Apple Silicon) and Windows. CPU only, no GPU needed.

```bash
git clone https://github.com/Abdullahr29/Global-Solar-Siting.git
cd Global-Solar-Siting
conda env create -f environment.yml        # Miniconda / Miniforge: https://conda-forge.org/download/
conda activate global-solar-siting
```

`environment.yml` installs everything from conda-forge (consistent GDAL/PROJ on every OS) and the `solarsiting`
package from `src/`. Without conda: `pip install -r requirements.txt && pip install -e .` (on Windows, prefer conda;
see [platform notes](#platform-notes)).

Then get the released model (~2.1 GB; archived with the dataset):

```bash
python scripts/download_model.py           # -> models/solar_suitability_model_v1.0/ (checksums verified)
python scripts/quickstart.py               # ~30 s: checks the model, AlphaEarth access, maps a small area
```

## Map any region and year

```bash
python scripts/predict.py --country Kenya --year 2024
python scripts/predict.py --country GRC --year 2019 --out outputs/greece_2019        # name or ISO3 code
python scripts/predict.py --bbox 23.5 37.8 24.2 38.2 --year 2025                     # west south east north
python scripts/predict.py --region-file my_area.geojson --year 2022                  # any vector file
python scripts/predict.py --country Malta --year 2025 --lite                         # low-memory variant
```

The script finds the AEF tiles covering the region for that year (from the public tile index), **streams only the
pixels it needs** over HTTPS (Google Cloud public bucket; nothing to sign up for), scores every 10 m pixel inside the
region, and writes to `outputs/<region>_<year>/`:

| Output | |
|---|---|
| `tiles/<utm_zone>/*.tif` | Cloud-Optimised GeoTIFFs in the tile's native UTM projection, 10 m, uint8: **P(solar) = value × 0.004**, 255 = no data (same encoding as the dataset; the scale is stored in the file) |
| `mosaic_<zone>.vrt` | one virtual mosaic per UTM zone: open directly in QGIS, ArcGIS, rasterio, GDAL |
| `mosaic_<zone>_pct.vrt` | the same as **within-region percentiles** (0-100: the share of the region's land each pixel outscores) |
| `percentiles.csv`, `quicklook.png`, `run.json` | lookup table, a lon/lat preview, and run metadata |

Runs are resumable: re-running the same command skips finished tiles. AEF years: 2017-2025 at the time of writing
(`--refresh-index` picks up newly published years). Countries are matched against Natural Earth boundaries; use
`--region-file` for any other definition. Bounding boxes include the sea, which AEF partly covers near coasts;
country runs are clipped to the country outline.

**`--lite`** uses only the MLP half of the ensemble: under half the memory (~3.5 vs ~9 GB) and faster, at a very small accuracy
cost (13-country forward ROC-AUC 0.918 vs 0.920; TZ-SAM 0.891 vs 0.891). Outputs are labelled as the lite variant.
It ranks land almost identically to the full model (rank correlation ~0.98), but its values are not interchangeable
with the released dataset, which uses the full ensemble.

## Use the released dataset

See [Get the data](#get-the-data) at the top of this page. The dataset's format, encoding, percentile layers, tile
index, STAC catalogue and known caveats are described in [`docs/dataset.md`](docs/dataset.md).

## Reproduce the paper

| | Command | Time (laptop) |
|---|---|---|
| Method benchmark (Table 1) | `python scripts/benchmark.py` | ~15 s |
| Retrain the ensemble (release recipe) | `python scripts/train.py --preset sample --out models/my_model` (needs PyTorch) | ~15 s |
| Forward validation (Fig. 2b protocol; the released model has seen the bundled sites, [see why](docs/reproduce.md#forward-validation-predictpy--validatepy)) | `python scripts/predict.py --country Greece --year 2019` then `python scripts/validate.py --run outputs/greece_2019 --sites data/validation/sites_greece.csv` | ~45 min (faster maths library) + seconds |
| MCDA vs ensemble (Fig. 3 / Appendix H) | `python scripts/mcda_example.py` | ~10 s |

[`docs/reproduce.md`](docs/reproduce.md) maps every table and figure to a script, lists what runs from the bundled
data and what needs external downloads, and gives the expected outputs. Bundled data
([`data/README.md`](data/README.md)): a held-out pixel sample of AEF embeddings, solar-site validation points for the
paper's 13 countries, and a ~1 km MCDA example for Greece.

## Requirements

Measured on a laptop (Apple M4 Pro, 12 cores, 24 GB RAM, home broadband), mapping 7,538 km² of northern Greece:

| | Full model | `--lite` |
|---|---|---|
| RAM (peak) | ~9 GB (**16 GB machine recommended**) | ~3.5 GB (8 GB machine is fine) |
| Speed, default install | **~60 s per 1,000 km²** (7.5 min for 7,538 km²) | ~1.5x faster |
| Speed, with a faster maths library ([below](#speed-up-the-maths-library)) | **~25 s per 1,000 km²** (3.2 min for 7,538 km²) | |
| Disk | model 2.1 GB · environment ~2 GB · tile index cache 80 MB · **outputs ~8 MB per 1,000 km²** | model 2 MB (MLP part) |
| Network | ~0.4 GB of AlphaEarth data streamed per 1,000 km² (read on the fly, not stored) | same |

Rough guide at the faster rate (the default install takes about 2.4x longer): a city region (1,000 km²) in under a
minute; Greece (131,000 km²) 46 min (measured); Germany (357,000 km²) ~2.5 hours; the USA, China or Brazil a few days (run
regions in parallel on several machines, or use the [released dataset](#get-the-data) for AEF 2025).
Speed also scales with cores and bandwidth. `--threads` sets CPU threads (default: all), `--io-threads` parallel
downloads (default 8).

### Speed up the maths library

Half of the model (the MLP) is matrix arithmetic, so its speed depends on the BLAS library NumPy uses. The default
conda install uses OpenBLAS; switching is one command and changes results by at most ±1 code on ~1 pixel in a
million:

- **macOS (Apple Silicon or Intel):** `conda install -c conda-forge "libblas=*=*accelerate"` (Apple Accelerate;
  ~2.4x faster overall on an M4 Pro).
- **Linux / Windows on Intel or AMD:** `conda install -c conda-forge "libblas=*=*mkl"` (Intel MKL).

The code measures both of its threading strategies on first use and keeps the faster one, so no settings are needed.

## Platform notes

- **Windows:** use conda (`environment.yml`); GDAL from pip wheels works but is less predictable. All scripts guard
  `if __name__ == "__main__"`, as Windows requires for parallel work. Paths with spaces need quotes.
- **macOS:** works out of the box; see [Speed up the maths library](#speed-up-the-maths-library) for a 2.4x speed-up.
- **PyTorch** is needed only to *retrain* the MLP (`scripts/train.py`). On macOS install it from conda-forge
  (`conda install -c conda-forge pytorch`): the pip wheel bundles its own OpenMP runtime, which crashes alongside
  conda-forge's scikit-learn (`OMP: Error #15`).
- **Reproducibility:** results match the released dataset to within ±1 code (±0.004) on about one pixel in a million;
  the residual comes from floating-point summation order in different CPUs / maths libraries.
- **Behind a firewall / proxy:** the scripts need HTTPS access to `dap.ceda.ac.uk` (the released dataset and
  model), `storage.googleapis.com` (AEF tiles), `data.source.coop` (AEF tile index) and `naciscdn.org` (country
  outlines, first use only). GDAL honours `HTTPS_PROXY`.

## Repository layout

```
scripts/          predict · get_dataset · validate · quickstart · benchmark · train · mcda_example · download_model
src/solarsiting/  model (ensemble, encoding) · aef (AlphaEarth access) · infer (region inference) · regions
data/             px_sample.npz · validation/sites_<country>.csv · mcda_example/ · README.md (sources, licences)
docs/             dataset.md · methods.md · model_card.md · data_sources.md · reproduce.md
```

## Citation

If you use the **dataset**, please cite it and the paper:

> Rehman, A., Paletta, Q. & Song, R. (2026). *Global solar PV siting suitability (v1.0)* [Data set]. UK Energy Data
> Centre. https://doi.org/10.82226/543.d.000005

If you use the code or model, please cite the paper:

```bibtex
@inproceedings{rehman2026globalsolar,
  title     = {Global Solar Siting from Geospatial Embeddings},
  author    = {Rehman, Abdullah and Paletta, Quentin and Song, Rui},
  booktitle = {Tackling Climate Change with Machine Learning workshop at NeurIPS 2026},
  year      = {2026},
  eprint    = {2611.08831},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi       = {10.48550/arXiv.2611.08831},
  url       = {https://arxiv.org/abs/2611.08831}
}

@misc{rehman2026solardataset,
  title     = {Global solar {PV} siting suitability (v1.0)},
  author    = {Rehman, Abdullah and Paletta, Quentin and Song, Rui},
  year      = {2026},
  publisher = {UK Energy Data Centre},
  doi       = {10.82226/543.d.000005},
  url       = {https://doi.org/10.82226/543.d.000005}
}
```

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff). Please also acknowledge the AlphaEarth
Foundations embeddings: *"The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google
DeepMind."*

## Licence and acknowledgements

Code: MIT ([`LICENSE`](LICENSE)). Model and dataset: CC BY 4.0. Bundled third-party data keep their own licences
(see [`data/README.md`](data/README.md)).

This work was funded by the European Space Agency (ESA) Dragon Cooperation Programme (project FUCEO, funding ID 95452)
and used JASMIN, the UK's collaborative data analysis environment. Contact: Abdullah Rehman (Department of Engineering,
King's College London; Department of Physics, University of Oxford), abdullah.rehman@kcl.ac.uk.
