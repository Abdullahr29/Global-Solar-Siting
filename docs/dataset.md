# The dataset: Global Solar PV Siting Suitability (v1.0)

**Global 10 m solar PV siting suitability for development over 2025–2030**, produced with the RF+MLP ensemble in
this repository from the AlphaEarth Foundations 2025 embedding. The map describes land as observed in 2025; the model
learned from land two years before installation and keeps its skill for installations up to seven years after the
imagery (ROC-AUC 0.94 at seven years; [model card](model_card.md)), hence 2025–2030. Land that changes after 2025 is not reflected.
Archived by the UK Energy Data Centre (UKEDC): DOI
[10.82226/543.d.000005](https://doi.org/10.82226/543.d.000005), files at
<https://data.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0> (browsable);
scripts and direct downloads use `https://dap.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0`
as the root (`$BASE` below). Licence: CC BY 4.0.

## What a value means

Each 10 m pixel holds `P(solar)`: the ensemble's probability that the land belongs to the "built solar" class,
judged from its 2025 AlphaEarth embedding, for a model trained on land as it looked **two years before** solar was
built on it, against globally random land. Read it as *how much this land resembles land that later became a
utility-scale solar site*, a relative ranking of siting suitability. It is **not** a measure of solar resource,
yield or economics, and it is not a forecast that a given pixel will be built on.

Values are comparable across the globe (one model, one scale), but some countries' land scores are compressed
into a narrow band (paper, Appendix E). Within-country **percentiles** (below) are the better view for national maps.

## File format

| | |
|---|---|
| Format | Cloud-Optimised GeoTIFF (COG), one file per AlphaEarth tile (~82 km x 82 km) |
| Size | 28,533 map files, 851 GB (855 GB with previews, index, lookups, STAC and model); 1.35 x 10^12 valid pixels (~135 million km²), 250 countries and territories, 114 UTM zones |
| Grid | native UTM (EPSG:326zz / 327zz), 10 m, north-up |
| Band | 1 band, `suitability`, **uint8** |
| Encoding | value = round(P x 250); **P = value x 0.004** (scale 0.004, offset 0, stored in each file); **255 = no data** |
| Compression | DEFLATE level 9 + horizontal predictor; 512 x 512 blocks; internal overviews (2, 4, 8, ...) |
| Tags | product, version, AEF year, model and its SHA-256, encoding, licence, attribution, source AEF tile URL |

The uint8 step (0.004) is far below the model's own uncertainty; the paper's metrics were computed from unrounded
model scores.

## Layout

```
solar_suitability_v1.0/
  README.md  LICENSE  model_card.md  metadata.yaml (archive metadata)
  data/10m/2025/<utm_zone>/solarsuit_v1.0_2025_<zone>_<aef_tile_id>.tif     the map (one file per AEF tile)
                          ..._quicklook.png                                256 px preview of each tile (STAC thumbnail)
  index/     tiles.parquet | tiles.gpkg | tiles.csv     one row per file: footprint (EPSG:4326; split at 180° for
                                                         the 36 tiles that cross it), zone, EPSG,
                                                         bounds, valid fraction, mean suitability, size, SHA-256,
                                                         countries (ISO3, ';'-separated), source AEF tile, n_valid
  lookup/    country_files/<ISO3>.txt       relative file paths for one country (wget / rsync ready)
             country_tables/countries.csv   ISO3, name, continent, number of tiles, UTM zones
             country_tables/country_tiles.csv   ISO3 -> files (long table)
             country_tables/country_summary.csv per country: area, download size, mean / median score, share >= 0.5,
                                            share in the global top 10 % (estimated from the percentile sample)
             percentiles/percentiles_global.csv       code -> global percentile of land
             percentiles/percentiles_by_country.csv   ISO3, code -> within-country percentile
  mosaics/   <ISO3>_<zone>.vrt              per country and UTM zone: a virtual mosaic of the tiles
             <ISO3>_<zone>_pct.vrt          the same as within-country percentiles (Float32, 0-100, no data -1)
             global_<zone>.vrt (+ _pct)     all tiles of a UTM zone, with global percentiles
  stac/      catalog.json + collection + one item per tile (STAC 1.1; projection, raster, file, render extensions;
             a thumbnail per item)
  model/     model.json  rf.joblib  mlp.npz  export_check.json   supporting material: the model that produced the map (model_card.md)
  docs/      QA_REPORT.md  inventory.md  quicklook_tiles.png  preview_global_suitability.png
             styles/suitability_score.qml, styles/suitability_percentile.qml   QGIS colour styles (magma)
```

File names carry the AlphaEarth tile id, so every file traces to its source embedding tile. There are no
country folders: tiles cross borders and countries span several UTM zones; use `index/` or `lookup/`.

## Percentile views

A pixel's **within-country percentile** is the share of the country's land (released pixels) that it outscores;
the **global percentile** is the same against all land. They are monotonic transforms of the score (ROC-AUC is
unchanged) and are stored as lookup tables (`lookup/percentiles/`), applied on the fly by the `_pct.vrt` files, so they take no
extra space. Tables were built from ~49 million pixels sampled uniformly from the released land; countries with
too few samples for a stable table (73 small territories) use the global table (`table` column says which).

## Getting the data

Step-by-step instructions for all three routes are at the top of the [README](../README.md#get-the-data).

- **Part of it:** `python scripts/get_dataset.py --country <name|ISO3> [--percentile]` (or `--bbox`,
  `--region-file`; `--whole-tiles` for unclipped files). Reads only what it needs over HTTPS.
- **A country's files directly:** `lookup/country_files/<ISO3>.txt` lists them as paths relative to the archive
  root. Prepend the root and fetch, e.g.
  `curl -s "$BASE/lookup/country_files/KEN.txt" | xargs -I{} curl -fO "$BASE/{}"` or
  `wget -B "$BASE/" -i KEN.txt`, with `BASE=https://dap.ceda.ac.uk/edc/d1/a329ff0a-54d5-4921-b641-d3a594817feb/data/version_0/solar_suitability_v1.0`.
- **Stream without downloading:** `mosaics/*.vrt` open over HTTPS in QGIS (*Protocol: HTTP(S)*) or GDAL
  (`/vsicurl/$BASE/mosaics/KEN_37N.vrt`); the tiles are Cloud-Optimised GeoTIFFs and the server supports range reads.
- **Everything, or a whole folder:** the archive is 855 GB. Mirror any folder (or the root) with
  `wget -r -np -nH --cut-dirs=5 -R "index.html*" -e robots=off "$BASE/<folder>/"`, which recreates
  `solar_suitability_v1.0/<folder>/` locally.
- **Open in GIS:** any `.tif` or `mosaics/*.vrt` opens in QGIS/ArcGIS; in Python, `rasterio.open(path)`; the
  scale is in the file, so `read(1, masked=True) * 0.004` gives P(solar).

## Land mask and coverage

- **Land:** pixels are kept if they lie within **500 m of land**, where land is the union of OpenStreetMap land
  polygons (2026-10-13) and ESA WorldCover 2021 (every class except permanent water). AlphaEarth also covers
  near-shore sea, which is removed beyond that margin. Inland water bodies that OSM maps as land (lakes) keep scores.
- **Not covered:** Antarctica and land south of 60°S (excluded by design); places with no AlphaEarth data.
- **Tile borders:** AlphaEarth tiles of neighbouring UTM zones overlap slightly; each file keeps its own pixels.

## Known limitations

- Learns from where solar **has** been built: land unlike past deployment (new markets, unusual terrain) may be
  under-scored even if suitable. Read alongside resource, grid and policy information.
- Pixel scores: does not test whether enough contiguous land exists for a plant of a given size; discrimination is
  weaker for the largest (>100 MW) farms (paper, Appendix F).
- One embedding year (2025): land that already hosts solar in 2025 scores high (it looks like solar land; sites
  around Athens built 2017-2022 sit at a median 98th percentile of the area's land). Mask known installations to see only new land.
- National score levels differ (weak-country effect, Appendix E): compare countries on percentiles.
- **Border tiles in the archive's country mosaics:** `mosaics/<ISO3>_<zone>.vrt` include whole tiles, so pixels of a
  neighbouring country inside a border tile also appear (and, in `_pct.vrt`, get this country's percentiles).
  `scripts/get_dataset.py --country` clips to the country outline and avoids this. Countries follow Natural Earth
  1:10m admin-0 (the same boundaries the scripts use).

## Versions

| | |
|---|---|
| v1.0 (2026-10) | AEF 2025; RF+MLP ensemble (`ens_unb_alldata+mlp_b55263de13_x5_w0.5`); land mask v2 (OSM ∪ WorldCover, 500 m) |
