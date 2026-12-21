# Oil Infrastructure Watch · IE421

Group 25. Bora Koyuncuoglu & Chris Wu

Can repeated Sentinel-2 observations distinguish a change in berth occupancy from a change in the number of visible ships? This class project examines the Maasvlakte Olie Terminal area in Rotterdam. It locates large storage tank roofs and vessel-shaped objects at three surveyed water zones. The application is historical oil-market research. The program runs locally and produces observations for review.

A result worth inspecting is **19 May to 23 June 2024**. Two large hulls appear on each date. The pair of occupied zones changes from West and Inner to West and Outer. The same pattern of constant totals and different locations occurs on 12 August and 21 September. The images cannot establish whether the same vessel moved.

## Read the results

[Data sources, attribution and reuse conditions](data/README.md)

**Port activity estimates.** Sources: Kpler; UN Global Platform; IMF PortWatch ([portwatch.imf.org](https://portwatch.imf.org/)).

**[Read the complete IE421 project report](REPORT.md)** with annotated satellite images, methods, performance tables, forecast ledger and references.

![Rotterdam berth occupancy across the nine 2024 development overpasses](figures/timeline.png)

*The timeline shows the 2024 development series. Select **2025–2026 Holdout** in the local dashboard to inspect the 21 later dates.*

The study covers 42 Rotterdam observations and 336 other monthly crops across **14 additional ports**. A supervised occupancy classifier matched 61/80 eligible AI visual reviews versus 58/80 for the shape rule. Without Gothenburg both scored 58/77. Separate whole-image CNN experiments evaluate vessel localization against an imperfect public export. The revised model achieved F1 of 0.699 in Denmark and 0.280 in the US, where recall was 18%. The same evaluation pools were scored in an earlier run with a different original-model comparator. These comparisons are exploratory. No model here verifies tanker type, cargo, vessel identity or infrastructure damage.

**The frozen vessel detector failed to transfer to the Finnish sample.** It matched 0/313 sampled expert boxes from 88 predictions on five 2022 dates, at both IoU 0.50 and 0.75. Adding July 2021 gave 0/437 from 110 predictions. Only 21.74% of each tile was sampled. The annotation policy and unreplicated masks leave the status of unmatched detections uncertain. See [the external validation](data/holdout_optical/README.md). Generic vessel labels cannot verify tanker type.

Historical Brent and EUR/USD forecasts missed both the expanding mean and zero-change benchmarks over 13 matched target months. Only four forecasts were issued after the final development image, three after the end of that month. No eligible panel forecasts remain with 30 additional days of imagery delay. All paper results are illustrative reference-price calculations. The code contains no order or account integration.

## Run locally

Use Python 3.11 with [the tested base versions](requirements.txt). The optional whole-image experiments additionally use [PyTorch and PyArrow](requirements-vision.txt). No accounts, keys or model checkpoints are required. Run from the repository root. The first pass retrieves public data only. The cache and run outputs stay local.

```sh
python -m oilwatch
python -m oilwatch --all
python -m oilwatch --all --offline
python -m oilwatch.summary
python -m pytest -q
```

The first command runs just the three Rotterdam series. The second also builds the cross-port results, the timeline and atlas, the supervised occupancy comparison, PortWatch statistics and both forecast experiments. `python -m oilwatch.summary` prints a compact text summary of the latest `outputs/` (add `--json` for machine-readable output). Four scene workers are the default. Set `--workers 1` through `--workers 8` as needed. Replays use verified local inputs. A missing crop fails in offline mode. Data-dependent tests skip when their inputs are absent. The full cached terminal and port run took about six seconds here, separate from CNN training.

- Open `outputs/report.html` locally. Select any two dates or click the timeline. Toggle original imagery, detections, eligible references, the quality mask and display clipping. The HTML includes all source pixels for these views. Its download links require the other output files.
- The dossier under `outputs/network/` includes `panel.csv`, `observations.json`, `classifier.json`, `activity.json`, `brent.json`, `forecast.json` and `chronology.json`. These include sample exclusions, input hashes, overlapping dates, fit parameters, issued forecasts and matched losses. The [external reference notes](references/network_notes.md) document uncertain cases.
- `outputs/availability.json` and `outputs/stress.json` separate observed structural-alert support and synthetic experiments. Every development tank box intersected display clipping. The strict screen withheld all three adjacent mismatches. No real construction or removal has been validated.

### Rebuild the learned ship experiments and written report

The [ship experiment notes](data/ships/README.md) explain the exact export revision, dependence, unresolved label provenance and usage limits. The following commands retrain from scratch and can take several minutes. The whole-image benchmark is separate from all operational port measurements.

```sh
python -m oilwatch.ship_boxes --threads 5 --save
python -m oilwatch.ship_boxes --threads 1 --save
python -m oilwatch.refined --save
python -m oilwatch.refined --uncapped-development --save
python -m oilwatch.translation
python -m oilwatch.paper
```

Once the datasets are present, add `--offline` to the ship-box and refined commands. Translation and paper rendering always work locally. The default paper command reads the editable [REPORT.md](REPORT.md) and saved metrics. It produces `outputs/REPORT.md`, `outputs/figures/` and **`outputs/written.html`**, a self-contained copy suitable for browser printing. The optional `python -m oilwatch.paper --refresh` updates the repository figures and only the marked table blocks of the source report. Review the surrounding narrative, dates and captions yourself after changing a study. The separate [dashboard template](oilwatch/report.html) can be edited without changing evaluation code.

### Check the frozen detector on the Finnish coast

The [external validation record](data/holdout_optical/README.md) documents the six exact Sentinel-2 products, expert annotations, archived digests, the 2021 version conflict and the replay commands. This experiment tests generic vessel localization on fixed coastal windows. It runs separately from the oil terminal dashboard and the forecasts. The report can render from the published aggregates without exposing the underlying imagery, boxes or weights.

### Extend the experiment

The [external site configurations](data/network/README.md) and [French terminal series](data/ports/README.md) document polygons, compact selection catalogs, native grids, acquisition cutoffs and checksum pins. The [macroeconomic data notes](data/macro/README.md) and [PortWatch notes](data/activity/README.md) specify references and transformations. Baseline runs and the chronology replay deliberately use different training histories. A new provider needs a defensible publication-time mapping and a new version of the label frame.

The 2023 audit has separate IDs, pins and two AI readings. It never contributes to the 2025–2026 box scores. A new study ID may be inspected without a known pixel hash in the Rotterdam viewer. Benchmark **training** refuses to use unpinned data. Site identity, tile, CRS, affine transform and polygon checks prevent accidental reference reuse. Missing, cloudy and unreviewed cases are excluded from scoring. A usable berth can still appear in the reference overlay when a different berth blocks the aggregate count.

## Outputs

The 2024 development series lives under `outputs/`. The later, same-site evaluation lives under `outputs/holdout/`, the earlier audit under `outputs/audit/` and separate port results under `outputs/network/`. Every image is north-up. Each zone name is a local analysis label. The zones are not a count of the terminal operator's official berths.

| Output in each directory | What to inspect |
| --- | --- |
| `before_after.png` and `frames/<scene>.png` | First and last observations and each dated frame, with the same scale, search areas and quality hatching |
| `berth_series.png` | Enlarged views of observed hull positions in the three zones |
| `timeline.png` and `timeline.csv` | Counts, dates and zone coverage. N/A or a blank CSV field means unobserved. Zero means no detection |
| `boxes.csv` | One record per box, native image coordinates, zone and diagnostic score |
| `observations.json` | Source URLs, acquisition times, grid, input hashes, quality counts, detections and first-date comparisons |
| `transitions.json` | Adjacent occupancy differences and spatial tank detection stability, including withheld mismatches |
| `metrics.json` and `holdout/metrics.json` | One-to-one box scores, eligibility, exclusions, count deltas and per-berth endpoint states |

## Measured performance

These are **proxy-label results**. A single OpenStreetMap inventory of 39 numbered tanks supplies the boxes for dates visually checked for visibility. An AI reviewer drew vessel boxes by eye on enlarged raw images. Reviewer blinding and the original timing of the threshold freeze cannot be independently verified. Neither source establishes independently verified human labels for each date. The effective sample is much smaller than the repeated number of roof observations. [Reference provenance and labeling protocol](references/README.md)

| Series and target | Scored dates | TP / FP / FN at IoU ≥ 0.50 | Precision | Recall | Mean matched IoU | Count MAE | F1 at 0.75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024 tanks | 8/9 | 309 / 0 / 3 | 100.0% | 99.0% | 0.713 | 0.38 | 0.0% |
| 2024 large hulls | 8/9 | 12 / 0 / 0 | 100.0% | 100.0% | 0.951 | 0.00 | 100.0% |
| 2025–2026 tanks | 13/21 | 445 / 9 / 62 | 98.0% | 87.8% | 0.708 | 4.08 | 0.0% |
| 2025–2026 large hulls | 8/21 | 8 / 2 / 3 | 80.0% | 72.7% | 0.903 | 0.12 | 76.2% |

**The tank detector locates centers better than boundaries.** Its fixed 10 × 10 pixel boxes surround roughly 8-pixel map footprints. A centered 8 × 8 footprint inside a 10 × 10 box has IoU 0.64. None of the tank matches reaches 0.75. Low-contrast roofs can be missed, and registration, shadows and bright neighboring features can shift or add peaks.

**Eight holdout dates qualified for whole-scene vessel scoring.** Seven contained 11 labeled hulls. The detector matched eight, missed three and produced two unmatched predictions. Outer failed the quality check on 12 May, 16 June and 3 July 2025 and on seven of the 15 added dates. The system still draws candidates in usable zones, but withholds the full vessel count and excludes those dates from full-scene scoring. June 16 2025 has an explicit empty visual review and still fails the quality gate. One eligible empty holdout date, 5 November 2026, passed the quality gate with no false alarm. This small, selected sample cannot establish reliable performance in other terminals, weather or seasons.

| Temporal check | 2024 study | 2025–2026 holdout |
| --- | --- | --- |
| Exact signed tank count delta against the fixed map | 5/6 eligible pairs of 8 | 2/7 eligible pairs of 20 |
| Exact signed vessel count delta | 6/6 eligible pairs of 8 | 2/3 eligible pairs of 20 |
| Correct occupied/vacant state at both ends of a zone pair | 18/18 eligible of 24 | 22/23 eligible of 60 |
| Correct occupancy switches among those pairs | 8/8 | 11/11 |

Only **three of twenty** adjacent holdout comparisons have complete three-zone coverage at both endpoints: 10 August to 1 September 2025, 1 July to 12 August 2026, and 5 November to 17 December 2026. A usable zone can contribute to the separate occupancy score when another zone is missing. The algorithm never bridges an excluded date. Each class must have an explicit positive or empty review at both dates. Asterisks in the report identify detector-only observations outside the reference score.

### Interpretation

- A large hull at an oil berth can motivate a tanker investigation. At 10 m per pixel a hull in this study is often just a few pixels wide. Shape and location alone cannot establish tanker type, cargo, vessel identity, capacity, loading status or a trajectory. The CSV reports unknown type. Tanker classification accuracy is unmeasured.
- The detector compares boxes at the same positions over time. Repeatability is twice the number of spatial matches divided by the sum of the two detection counts. Each unmatched box is a candidate detection difference. A masked or channel-clipped pixel anywhere in that footprint on either date withholds the flag. The review layer compares each frame with the first date. Adjacent diagnostics remain available separately.
- In the 2024 sequence, three adjacent unmatched box instances were withheld, including a loss of contrast near mapped tank 20. A one-box decrease does not establish demolition, and a consistent count can conceal a spatial mismatch. There are no independently verified construction or removal events here. Structural event recall and event false-alarm rates are unmeasured.
- The dominant holdout tank misses involve map IDs 34, 22 and 29, concentrated on the two low-sun winter dates 24 January 2026 and 17 December 2026. On June 16 2025 an unmatched detection made the total correct at the wrong location. The holdout now has one eligible empty date (5 November 2026).
- The 2024 series was chosen for visible examples and a cloudy counterexample. A June pier attachment inflated apparent hull width, so the width rule was refined on that series. The holdout is retrospective. The six April–September 2025 selections exclude the previously explored 21 June scene in favor of 16 June. The 15 additions from October 2025 through December 2026 each had the lowest tile cloud cover among the monthly 31UET candidates found in Earth Search at review. December 2026 was still in progress when [PR #1](https://github.com/BoraBora10/ie421-oil-infrastructure-watch/pull/1) opened on 18 December. Its 17 December scene represents **December month-to-date**. The extension retained the detector and the original six reviews. Selection in advance and reviewer blinding are unverified.

## Data flow and editable inputs

1. **Select scenes.** [data/site.json](data/site.json) holds the study IDs, crop, tank polygon and three berth polygons. [data/holdout.json](data/holdout.json) holds the later IDs. Each list is nonempty. Study and holdout IDs must be unique and strictly increasing together. The earlier audit is ordered separately. The pipeline also validates the actual UTC timestamps. The series are evaluated separately.
2. **Retrieve.** [retrieval.py](oilwatch/retrieval.py) looks up each exact Earth Search STAC item. It checks the STAC and TIFF grids, fetches only intersecting full-resolution Cloud Optimized GeoTIFF blocks by HTTP byte range, reverses DEFLATE horizontal prediction, then crops RGB and SCL. Assets download concurrently with bounded scene workers. Successful crops are cached atomically under `data/cache/`. Public access requires no keys. [AWS archive](https://registry.opendata.aws/sentinel-2-l2a-cogs/) · [Earth Search collection](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a)
3. **Check quality.** [detection.py](oilwatch/detection.py) expands each native 20 m scene classification (SCL) cell to 2 × 2 aligned 10 m pixels. Classes 4, 5 and 6 qualify for locating shapes. Black RGB, no data (0), saturated/defective samples (1), dark or shadow classes (2, 3), unclassified (7), cloud and cirrus (8–10) and snow/ice (11) are excluded. Each region needs 95% support, independently of tile cloud cover. SCL can misclassify bright roofs and vessels. On 5 August 2024 the tile had 9.16% reported cloud cover but usable coverage was 55.6% over the tank field and 5.6% at Outer. [Copernicus processing](https://sentiwiki.copernicus.eu/web/s2-processing)
4. **Detect.** A normalized circular core minus its surrounding ring finds bright roof candidates with local maxima in the field. The core radius is 3.8 px, the ring spans 5.2–6.7 px, the minimum contrast is 0.21 and the suppression window is 17 × 17. Each berth uses brightness relative to its local median, morphological opening and closing, connected components, and principal axes. The central 90% of cross-axis positions estimates bulk width. Candidates need at least 32 pixels, 14–44 px length, 2–10 px core width and aspect ratio ≥ 2.4. The tank score is contrast and the hull score is component fill fraction. Neither score is a calibrated probability. This is a CPU image-processing baseline using SciPy and the supplied SCL product. It uses no pretrained vessel classifier.
5. **Compare and evaluate.** [assessment.py](oilwatch/assessment.py) keeps review eligibility separate from detections. [metrics.py](oilwatch/metrics.py) maximizes the number of one-to-one matches above the inclusive IoU cutoff, then summed overlap per class and date. Metrics pool object counts, while count MAE weights scored dates equally. Undefined ratios are null. Per-berth comparisons require both endpoint states to agree, which distinguishes two occupied observations from two empty ones.
6. **Render.** [visuals.py](oilwatch/visuals.py) verifies the frame counts against every box and zone before drawing. [report.py](oilwatch/report.py) embeds those same detections, raw crops, references, quality masks and metrics in the local HTML report. [pipeline.py](oilwatch/pipeline.py) stages all generated files before publishing the run locally.

### Change dates, source or detector

- To add an acquisition, obtain the item ID from [an example 31UET STAC search](https://earth-search.aws.element84.com/v1/search?collections=sentinel-2-l2a&bbox=4.06,51.965,4.07,51.97&datetime=2024-08-01T00:00:00Z/2024-08-31T23:59:59Z). Insert it in date order and run online once. Unreviewed dates get detections but stay out of accuracy metrics. Review new labels and hashes before using them as a benchmark. Keep development separate from later evaluation.
- [data/checksums.json](data/checksums.json) pins the SHA-256 of row-major uint8 bytes for the native RGB crop (240 × 304 × 3) and SCL crop (120 × 152). These are decoded input windows, not the full remote tiles. New IDs are marked `pinned: false` in observations. To pin a reviewed acquisition, copy its `sha256` object under the exact ID in the checksum file. Investigate a mismatch against the original asset and a fresh cache before changing any pin.
- To change the data provider, replace `fetch_scene` behind the interface in [retrieval.py](oilwatch/retrieval.py). Return 10 m RGB uint8, aligned nearest-expanded 20 m SCL uint8 and the same metadata fields, including acquisition time and affine transform. The current reader is specific to configured MGRS tiles with explicit UTM origins, north-up 8-bit interleaved DEFLATE assets and the named archive host. Other resolutions, spectral mappings or quality masks need a corresponding adapter and a fresh evaluation.
- The crop is `[column, row, width, height]` in native tile pixels. Use even values for SCL alignment. If the window changes, update polygons, reference coordinate frame, checksum pins and report scale together. Polygon vertices are pixel indices. Box coordinates are continuous, half-open pixel edges. The pixel indexed by column 104 and row 111 is centered at (104.5, 111.5). See [the reference guide](references/README.md) for adding dated labels.
- To try a different detector, replace `tanks` or `vessels` and retain records with `kind`, `box`, `score` and, for vessels, `zone` and `type`. Tune only on development images. Changing heuristics after studying the later results makes subsequent comparisons exploratory until evaluated on new data.
- For safe reruns, keep hand-edited files outside `outputs/` and `data/cache/`. Each data pipeline stages its own results. A later failed experiment can leave a mixture of older and newer runs. Check for a successful exit from every command before regenerating the written report. The next successful run replaces generated files and prunes frames recorded in the previous output manifest. Raw crops, generated reports and scratch work are ignored by Git. All source and configuration edits remain local.

### Clipping audit

The 8-bit true-color image is a display product. Any channel equal to 255 is logged as clipped, and all three at 255 are counted separately as white. Bright silhouettes may support localization on otherwise usable SCL pixels. Their clipped intensity cannot quantify a roof or inventory change. True SCL class 1 is always masked. The interactive quality table and JSON show local counts for the crop, tank field and every berth. [Copernicus products](https://sentiwiki.copernicus.eu/web/s2-products)

A separate check used window `[7150,3930,290,304]` on 31UET. Each exploratory crop contained 88,160 display pixels. The following scenes are outside the scored series.

| Scene | Unclassified pixels | Fully white | Any channel clipped |
| --- | ---: | ---: | ---: |
| S2B_31UET_20180807_1_L2A | 932 | 1,981 | 2,508 |
| S2B_31UET_20200922_1_L2A | 172 | 1,570 | 2,122 |
| S2A_31UET_20220719_0_L2A | 572 | 2,107 | 2,698 |
| S2B_31UET_20250621_0_L2A | 4,668 (5.30%) | 2,203 | 2,947 |

Contains modified Copernicus Sentinel data (2022–2026). Map references © OpenStreetMap contributors, ODbL 1.0. The terminal operator describes the facility's crude oil storage and transshipment role. [Royal Vopak](https://www.vopak.com/terminals/maasvlakte-olie-terminal-rotterdam?language_content_entity=en) · [OpenStreetMap attribution](https://www.openstreetmap.org/copyright)
