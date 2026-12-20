# What can a satellite see at an oil terminal?

**IE421 · Oil Infrastructure Watch**

Rotterdam and 14 additional ports · 2023–2026

External vessel localization on the Finnish coast · 2021–2022

By Bora Koyuncuoglu and Chris Wu. Group 25.

## Abstract

Two large hulls were visible at Rotterdam on 19 May 2024. Five weeks later the count was still two, although a different pair of berths was occupied. This distinction motivates the project. Can a satellite reliably show **where activity changes**, and how much does that observation tell us about trade?

The terminal study used 378 Sentinel-2 windows. On 80 usable, visually reviewed berth observations outside Rotterdam, a trained image classifier agreed with 61 AI readings and a shape rule agreed with 58. **Omitting Gothenburg leaves both at 58/77.** Rotterdam tank counts also hid location errors. Every one of 309 development tank detections contained a clipped display pixel, leaving the strict physical-change screen with no usable positive evidence.

A first neural detector matched only 7 of 180 US boxes, and changing CPU thread count reversed its ranking. A revised detector calibrated on separate Danish groups achieved F1 of 0.699 in Denmark and 0.280 in the US at overlap 0.50. Its US recall remained only 18%. **The frozen detector then failed on the Finnish coast.** On five 2022 dates, none of 88 predictions matched the 313 sampled expert boxes at IoU 0.50 or 0.75. Those are generic vessel labels. Tanker recognition remains unvalidated.

> **The price tests were negative.** On 13 matched months, the satellite model's mean absolute error was 445.81 basis points for Brent and 137.72 for EUR/USD. Predicting zero change gave 427.23 and 128.07 respectively. Four forecasts were issued after the final development image, three after its calendar month ended. With 30 extra days of satellite delay, no panel forecast was eligible.

![Two Rotterdam images with candidate boxes on May 19 and June 23](figures/switch.png)

*Figure 1. Two Rotterdam development observations, 19 May and 23 June 2024. Yellow boxes mark two hull candidates in each image. Inner loses a detection and Outer gains one. The images provide no way to identify the same ship on both dates. Green boxes cover all reported tank candidates.*

## 1. Introduction

A refinery can store product while marine activity slows. A berth can be occupied while a vessel waits, loads or unloads. A satellite snapshot samples the visible state of a small area. Converting that state to trade volume requires information on visit duration, cargo, capacity and direction of flow. We test the intermediate steps instead of assuming that conversion.

The work centers on **localizing vessels and infrastructure** and **measuring change across repeated observations**. An economic experiment then asks how much information survives aggregation. Tanker calls are a nearer comparison than oil prices. Brent provides an oil-market reference. EUR/USD is a deliberately less direct macroeconomic target, influenced by many other factors. None of these comparisons identifies a causal economic effect.

### Team, scope and AI use

This IE421 project was developed with coding agents for retrieval, image review, modeling, visualization and testing. The project brief identifies Bora Koyuncuoglu and GitHub collaborator `Kcrhiskls`. No individual contribution percentages or biographies were supplied. The software separates imagery acquisition, reference preparation, prediction and evaluation so another reviewer can reproduce each step. AI visual judgments are identified as such throughout. There is no independent human reference set for the terminal series.

## 2. Data, tools and acquisition

| Evidence | Sample | Intended use |
| --- | --- | --- |
| Rotterdam Sentinel-2 L2A | 9 development dates in 2024, 21 later dates in 2025–2026, 12 earlier dates in 2023 | Box locations, occupancy, repeatability |
| External Sentinel-2 L2A | 14 ports × 24 months, January 2023–December 2024 | Transfer, coverage and economic tests |
| OpenStreetMap and image reviews | 39 mapped tanks, dated visibility checks, AI hull boxes and berth states | Proxy references with explicit exclusions |
| SEN2MS optical export | Separate 128 × 128 patches with single-class vessel boxes | Learned ship localization experiment |
| Finnish coast Sentinel-2 L1C | Six acquisitions over two tiles and separately drawn expert boxes | Frozen detector transfer to a fixed coastal sample |
| Kpler, UN Global Platform and IMF PortWatch | 336 monthly sums of AIS-derived tanker entries | Same-month descriptive cross-check |
| EIA and ECB | 588 Brent prices and 594 exchange rates, January 2023–April 2025 | Later-month reference changes |

**Terminal acquisition.** The client resolves Earth Search STAC item IDs to public cloud-optimized GeoTIFF assets. It checks the asset host, projected grid, size, pixel format and HTTP byte ranges before decoding only the blocks covering each site. The 20 m scene classification layer (SCL) expands by nearest neighbor onto the native 10 m true-color grid. SHA-256 hashes cover the decoded RGB and native SCL windows. Catalog timestamps and checksums allow changes in online assets to be detected. An identical current window cannot establish which version was historically available.

**Geography.** Rotterdam's 304 × 240 pixel window covers 3.04 × 2.40 km on tile 31UET. Each other site has a separate grid, crop and fixed polygons, traced from imagery of jetty faces. The zones cover selected water areas. Some terminals handle multiple products. Official operator descriptions and visible geometry support the site context only. Coordinates, source scenes and selection catalogs accompany the project. Genoa's first polygons fell on land. The corrected geometry was checked against 2022 imagery and the four review dates were reread before the transfer scores were computed.

**Rotterdam sampling.** The 2024 development series includes a deliberately cloudy observation. The retrospective holdout uses one later acquisition per month. The first six cover April–September 2025, with 16 June replacing the previously explored 21 June scene. Each of the 15 additions from October 2025 through December 2026 matched the minimum tile cloud cover among the monthly 31UET candidates found in Earth Search at review. The [extension](https://github.com/BoraBora10/ie421-oil-infrastructure-watch/pull/1) was proposed on 18 December 2026. The 17 December acquisition represents **December month-to-date**. The recorded IDs fix the sample even if the catalog changes.

**Other samples.** The separate 2023 audit picks the minimum tile cloud cover in days 1–15 and 16–end of April through September, breaking ties by item ID. Its labels also supply training examples for the occupancy classifier. It is not a test of that trained classifier. For the 14-port panel, one observation per month wins among catalog candidates dated before the specified decision cutoff. Cloudy selections stay in the denominator.

**Implementation.** Python 3.11, NumPy, Pillow, SciPy and Requests provide the image pipeline. A small PyTorch model and PyArrow reader support the separate ship experiment. Maps and charts use local fonts. All predictions and scores run on CPU. The HTML audit embeds the Rotterdam images, boxes and masks. The written report is editable Markdown with a printable HTML rendition.

![First complete observation at each external port](figures/atlas.png)

*Figure 2. Fourteen equal-scale external views. The rule selects the first complete observation at each site, including apparent negatives. Pier equipment sometimes produces a convincing box. The atlas demonstrates the survey geometry and the variety of backgrounds.*

## 3. Design and methods

### 3.1 Quality precedes counting

Let V(p) be one when a pixel has SCL 4, 5 or 6 and nonzero RGB. For region A, usable coverage is q(A) = Σₚ∈A V(p) / |A|. We require **q ≥ 0.95** separately for the tank area and each berth. We exclude no-data, saturated or defective SCL pixels, dark or shadow pixels, unclassified pixels, cloud, cirrus and snow. A 20 m mask cannot resolve every 10 m boundary.

Display clipping is a separate diagnostic. Any channel at 255 marks a clipped pixel, and white means all three channels are 255. A bright roof may retain a recognizable silhouette despite lost radiometry. We retain that shape for detection and withhold any strict spatial alert touching a masked or clipped pixel at either endpoint. The 21 June 2025 exploratory crop contained 4,668 unclassified pixels out of 88,160 (5.30%). The scored series uses a different crop. On 16 June 2025, **580 of 602 Outer pixels** were unclassified, leaving only 22 usable. Tile-level cloud cover would miss this problem.

If every zone is usable, the site count is the sum of its zone counts. Otherwise it is unavailable. A readable zone can still support an occupancy comparison. Missing, unreviewed and cloudy labels never create a negative. A reviewed empty observation is a genuine zero in the proxy benchmark.

### 3.2 Two shape detectors

For tank centers, convolve mean display brightness with a normalized circular disc minus a normalized surrounding ring. Disc radius is 3.8 pixels and the ring spans 5.2–6.7 pixels. Require combined mask support of 1.96 out of 2, response above 0.21 and a local maximum in a 17 × 17 neighborhood. A peak at row r, column c yields a 10 × 10 box centered at (c + 0.5, r + 0.5). The FFT response peaks at pixel centers. Projected map boxes, displayed rectangles and overlap calculations all use continuous pixel edges.

For a hull candidate, threshold the brightest RGB channel at the usable zone median plus 37. Morphological opening removes thin connections and closing bridges narrow gaps. For each connected component of at least 32 pixels, project its points onto the principal axes. Accept projected length 14–44 pixels, central 90% width 2–10 pixels and length at least 2.4 times this width. Output the component's full axis-aligned rectangle. The width statistic was developed after a June 2024 pier attachment inflated a hull's apparent beam. Scores are shape statistics, without probability calibration.

### 3.3 Spatial and temporal evaluation

For rectangles A and B, **IoU = area(A ∩ B) / area(A ∪ B)**. For each class and eligible date we first maximize the number of one-to-one matches above the inclusive cutoff and then maximize summed IoU. P = TP/(TP+FP), R = TP/(TP+FN) and F1 = 2TP/(2TP+FP+FN). Mean IoU covers matched boxes only. Count MAE averages |predicted count − reference count| over eligible dates. We repeat matching at 0.75.

For each consecutive pair, compare signed count changes and separately score both binary endpoint states for every usable berth. Compare the second state with a simple persistence rule that repeats the **first detection**, even if that detection was wrong. Missing endpoints break a pair. We never bridge gaps or infer identities. For tanks, repeatability = 2 × matched boxes / (earlier boxes + later boxes). An unmatched spatial detection can arise from a missed roof, glare or geometry. No dated construction or removal labels are available.

### 3.4 Supervised berth classification

The learned classifier scans usable RGB within a known berth polygon. Its seven features summarize median-relative brightness and color differences, neighboring-pixel gradients and local 3 × 3 contrast. The scaler uses training means and population standard deviations. We minimize the following loss with an unpenalized intercept.

```text
zᵢ = b + wᵀxᵢ
pᵢ = 1 / (1 + exp(−zᵢ))
L  = Σᵢ [log(1 + exp(zᵢ)) − yᵢ zᵢ] + ½ ||w||²
```

The threshold is 0.5. Training used 25 audited 2023 and 24 development 2024 Rotterdam zone readings, 25 occupied and 24 vacant in total. It excludes all later 2025–2026 scenes. A separate fit using only 2023, including its own scaler, agreed on 24/24 eligible 2024 states. This small same-site check offers little evidence of transfer. The logistic model produces an occupancy score. It cannot place boxes.

## 4. Implementation and checks

```text
Fixed scene catalogs → grid and hash checks → local RGB and SCL cache
   ├─ Rotterdam → shape boxes → spatial assignment → adjacent observations
   │       └─ 2023 and 2024 reviews → trained berth classifier
   └─ External ports → coverage per zone → shape candidates
           ├─ Geographically separate AI review → paired classifier comparison
           ├─ Monthly occupied fractions → PortWatch cross-check
           └─ As-of panel → expanding forecasts → paired losses

Separate labeled ship patches → overlap audit → box learning and evaluation
```

Regression tests cover missing versus explicitly empty reviews, ambiguous geometry, invalid dates, clipping, stale output files, duplicates and aliases, timing cutoffs and unresolved future targets. The August 7 tank-20 test checks the general half-pixel correction. The extension retained the detector, original six scene IDs, pixel hashes and review values. The records do not establish advance selection of the additional dates, reviewer blinding or a pre-evaluation freeze. The 2025–2026 results describe performance at the same site against AI reviews and repeated map footprints.

## 5. Vision results

### 5.1 Rotterdam locations and changes

<!-- boxes -->

| Series | Dates | TP/FP/FN | P | R | F1 | IoU | MAE | F1@.75 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024 tank | 8/9 | 309/0/3 | 1.000 | 0.990 | 0.995 | 0.713 | 0.38 | 0.000 |
| 2024 vessel | 8/9 | 12/0/0 | 1.000 | 1.000 | 1.000 | 0.951 | 0.00 | 1.000 |
| 2025–2026 tank | 13/21 | 445/9/62 | 0.980 | 0.878 | 0.926 | 0.708 | 4.08 | 0.000 |
| 2025–2026 vessel | 8/21 | 8/2/3 | 0.800 | 0.727 | 0.762 | 0.903 | 0.12 | 0.762 |
| 2023 tank | 9/12 | 333/3/18 | 0.991 | 0.949 | 0.969 | 0.698 | 1.67 | 0.000 |
| 2023 vessel | 4/12 | 5/0/0 | 1.000 | 1.000 | 1.000 | 0.928 | 0.00 | 1.000 |

<!-- /boxes -->

*Table 1. Date eligibility and one-to-one object scores at IoU 0.50. The final column uses 0.75. MAE is in objects per date. In this table “vessel” denotes an AI-reviewed large hull, with unknown type.*

The 2025–2026 tank series repeats the same 39 OpenStreetMap identities on 13 eligible dates. The dominant misses involve mapped tanks 34, 22 and 29, and two low-sun winter dates, 24 January 2026 and 17 December 2026, account for most of them. On June 16 2025 an unmatched western detection compensated for the miss of tank 34, so the count was 39 while only 38 locations matched. Matched center error averaged 0.681 pixel. With these footprints a perfectly centered 10 × 10 prediction can reach at most 0.722 IoU. The zero tank F1 at 0.75 follows from geometry. Accurate physical boundaries have not been demonstrated.

Eleven reviewed hulls on seven positive holdout dates entered the box score, alongside two unmatched predictions. **One eligible empty holdout date**, 5 November 2026, supports a whole-scene false alarm estimate: no candidate was detected there. The 2023 and 2024 sets each contribute just one eligible empty date. The 2023 box score compares five hulls on four fully covered dates. The separate reader check also includes individual usable zones on partially covered dates. Two AI readers agreed on 25/25 usable zone states out of 36 possible and paired 13/13 eligible hull boxes at mean IoU 0.967. Shared visual mistakes remain possible.

<!-- transitions -->

| Series | Pairs | Tank Δ | Hull Δ | Zones used | Both correct | Switches correct | Carry correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2024 | 8 | 5/6 | 6/6 | 18/24 | 18 | 8/8 | 10 |
| 2025–2026 | 20 | 2/7 | 2/3 | 23/60 | 22 | 11/11 | 11 |
| 2023 | 11 | 5/6 | 2/2 | 18/33 | 18 | 8/8 | 10 |

<!-- /transitions -->

*Table 2. Correct signed deltas over usable date pairs, then usable zone pairs, both-endpoint matches, correctly captured switches and correct carry-forward predictions of the second state. The current observation agreed with every scored second state in these small cohorts.*

Only **three of twenty** adjacent holdout comparisons have complete vessel coverage at both ends: 10 August to 1 September 2025, 1 July to 12 August 2026, and 5 November to 17 December 2026. West and Inner are visible on May 12 and July 3 2025 despite Outer being unavailable. Their references remain visible in the interactive audit. The 2024 sequence contains two constant-total switches, May 19 to June 23 and August 12 to September 21.

![Rotterdam timeline for nine 2024 development dates](figures/timeline.png)

*Figure 3. Counts and per-berth detections for the nine 2024 development observations. A gap means the observation is unavailable. The dashboard’s 2025–2026 Holdout tab shows the separate 21-date series.*

![Enlarged berth views from the 2024 Rotterdam development series](figures/berth_series.png)

*Figure 4. The same water zones across the nine 2024 development dates. Comparing these crops helps distinguish an occupied location from a fixed jetty. A change of zone cannot establish a vessel trajectory.*

### 5.2 Where structural monitoring fails

Every development tank detection intersected clipping (309/309). All three unmatched detections in six usable adjacent pairs were withheld. **Physical event accuracy and recall are unmeasured.** No emitted alerts here would also be consistent with a screen that has no power.

We investigated a conservative review channel on development data. Require a clear footprint, then at least 75% mutually usable, unclipped support in a 3.5–6.5 pixel annulus with at least half of each quadrant intact. This retained 306/309 single-date neighborhoods and two of three adjacent mismatches for possible review. It does not reinstate alerts or verify physical changes.

A ±3 pixel normalized cross-correlation search on 32-pixel tank-field patches, with texture, peak and consensus checks, estimated relative displacements of 0.094–0.166 pixel on the seven usable comparisons with April 29. This measures local alignment, with no absolute ground control. Moving the **polygons** one pixel west or south changed the tank count on 4/8 dates in either direction. West excluded 5/24 originally usable berth observations and south excluded 1/24. These perturbations measure boundary sensitivity. They do not show that an actual one-pixel displacement occurred.

<!-- stress -->

| Scenario | True events | TP/FP/FN | Correct Δ | Exact spatial | Withheld pairs | Abstained |
| --- | --- | --- | --- | --- | --- | --- |
| stable | 0 | 0/0/0 | 16/16 | 16 | 0 | 0 |
| addition | 16 | 16/0/0 | 16/16 | 16 | 0 | 0 |
| removal | 16 | 16/0/0 | 16/16 | 16 | 0 | 0 |
| swap | 32 | 32/0/0 | 16/16 | 16 | 0 | 0 |
| shift 1px | 0 | 0/0/0 | 16/16 | 16 | 0 | 0 |
| shift 3px | 0 | 0/254/0 | 16/16 | 0 | 0 | 0 |
| lower contrast | 0 | 0/128/0 | 0/16 | 0 | 0 | 0 |
| masked removal | 16 | 0/0/16 | 16/16 | 0 | 16 | 0 |
| clipped removal | 16 | 0/0/16 | 16/16 | 0 | 16 | 0 |
| obscured removal | 16 | 0/0/16 | — | 0 | 0 | 16 |

<!-- /stress -->

*Table 3. Sixteen trials per condition, seed 421. Exact spatial success requires every directional event, no extra events and no withholding. A dash indicates that there was no count denominator.*

The 160 synthetic pairs use eight radius-four discs on a 64 × 64 grid, Gaussian noise with standard deviation 5, and subpixel position jitter. A swap keeps the count unchanged but requires two correct locations. A three-pixel diagonal translation preserves every total and produces 254 spurious events. Reducing disc contrast from 145 to 40 produces 128 apparent removals. These controlled outcomes diagnose failure modes only.

### 5.3 Transfer across ports

**The classifier's three extra correct answers depend on one site.** One AI reader inspected March and September of 2023 and 2024. Of 104 states, 10 were uncertain and 14 more failed quality. Among the remaining 80, the classifier scored 61 correct (27 TP, 13 FP, 34 TN, 6 FN) and the shape rule 58 (26 TP, 15 FP, 32 TN, 7 FN). Their F1 scores were 0.740 and 0.703. Leaving out Gothenburg gives **58/77 for each**. All three Gothenburg cases were empty and all five Fawley cases were occupied. Only 12 ports had both classes.

The test is geographically separate. Training and testing span the same years and share two scored calendar dates, September 27, 2023 and September 21, 2024. Independent human accuracy and joint future-site performance are unknown. The Fos jetty can trigger a box even when no large hull is apparent. A high coverage fraction measures visible pixels, not recognition quality.

<!-- sites -->

| Port | Tile | Usable zones | Months | Scored | Pos. | Learned ✓ | Shape ✓ | Calls r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Le Havre | 30UYV | 44/48 | 22/24 | 8 | 2 | 8 | 8 | 0.133 |
| Fos-sur-Mer | 31TFJ | 64/72 | 18/24 | 11 | 4 | 11 | 10 | 0.249 |
| Augusta | 33SWB | 37/48 | 14/24 | 6 | 1 | 5 | 4 | 0.151 |
| Bilbao | 30TVP | 17/24 | 17/24 | 2 | 1 | 1 | 1 | 0.148 |
| Ceyhan | 36SYF | 20/24 | 20/24 | 4 | 1 | 1 | 2 | -0.567 |
| Fawley | 30UXB | 25/48 | 10/24 | 5 | 5 | 4 | 2 | 0.400 |
| Gdansk | 34UCF | 27/48 | 11/24 | 5 | 3 | 4 | 4 | -0.387 |
| Genoa | 32TMQ | 41/48 | 19/24 | 4 | 2 | 2 | 2 | -0.326 |
| Gothenburg | 33VUE | 19/24 | 19/24 | 3 | 0 | 3 | 0 | 0.446 |
| Huelva | 29SPB | 48/48 | 24/24 | 7 | 4 | 5 | 4 | 0.012 |
| Sines | 29SNC | 62/72 | 18/24 | 8 | 4 | 4 | 6 | -0.417 |
| Tarragona | 31TCF | 19/24 | 19/24 | 4 | 3 | 3 | 3 | 0.523 |
| Trieste | 33TVL | 44/48 | 21/24 | 8 | 2 | 6 | 8 | 0.092 |
| Wilhelmshaven | 32UME | 31/48 | 13/24 | 5 | 1 | 4 | 4 | 0.283 |

<!-- /sites -->

*Table 4. Usable zone observations, complete port-months, scored observations, occupied references, correct classifications and within-port correlation with the daily rate of tanker calls. Counts in each comparison share the same eligibility rules.*

![Occupied-zone share by port and month](figures/panel.png)

*Figure 5. Each cell is the fraction of surveyed zones with at least one shape candidate at one overpass. A missing cell means at least one zone failed quality. It contributes no zero.*

### 5.4 Whole-image learned vessel boxes

The separate [SEN2MS optical export](https://huggingface.co/datasets/jfloresf/sen2ms-optical/tree/878772d858d31d6a491d1ecf459b821b68377351) supplies 128 × 128 five-band patches. We used only RGB for inference. Image-level object counts and presence flags must agree with the annotation table. The original comparison trains on 367 DEN/train patches (451 boxes, 78 explicit empty patches) and evaluates all 119 USA/val patches (180 boxes, 22 empty). Both methods scan whole patches without test boxes as input. The shape method uses the full patch as its search area. Its original berth design makes this a difficult transfer.

The first network has six convolutional stages and a center, subpixel offset and log-size head on a stride-four grid. One training cell had two targets and retained the larger. With seed 421 we ran 32 epochs of AdamW, batches of 32, focal loss and smooth L1 regression. The confidence threshold was 0.50 and suppression IoU 0.30. Neither was tuned against US results.

<!-- ship -->

| Method | Images | TP/FP/FN | P | R | F1 | IoU | F1@.75 | Empty FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN ×5 | 119 | 7/6/173 | 0.5385 | 0.0389 | 0.0725 | 0.6879 | 0.0104 | 0/22 |
| CNN ×1 | 119 | 9/6/171 | 0.6000 | 0.0500 | 0.0923 | 0.7134 | 0.0308 | 0/22 |
| Shape | 119 | 10/68/170 | 0.1282 | 0.0556 | 0.0775 | 0.6975 | 0.0388 | 2/22 |
| CNN ×5 | 111 | 6/6/152 | 0.5000 | 0.0380 | 0.0706 | 0.6918 | 0.0118 | 0/22 |
| CNN ×1 | 111 | 8/5/150 | 0.6154 | 0.0506 | 0.0936 | 0.7164 | 0.0351 | 0/22 |
| Shape | 111 | 10/55/148 | 0.1538 | 0.0633 | 0.0897 | 0.6975 | 0.0448 | 2/22 |

<!-- /ship -->

*Table 5. Export-relative localization. The representative sample uses the lexicographically first patch in each exact-overlap component. The input, seed and epoch count stay fixed between CPU settings.*

**Only 7/180 boxes matched in the original five-thread CNN run, with one match at IoU 0.75.** One CPU thread gave nine matches at 0.50. The F1 ranking against the shape rule reverses. Both repeats at each explicit thread count produced identical JSON on this machine. Numerical reduction order can affect the optimization path. A seed alone is insufficient to make a ranking stable.

We found 85 overlapping pairs within Denmark and eight within the US, with no detected exact cross-split overlap. Every shared pixel was identical in all five bands under the verified translation. The 111 US components retained 158 boxes. Other spatial and time dependence is unknown. Among 97 positive US patches, 90 contain a box center within 16 pixels of the patch center along both axes. Performance on open search areas may differ.

The exact-overlap audit found 15 Danish and five US fully contained projected boxes with no intersecting label in the other patch. The US disagreements occur in pairs 402/413 and 473/477. This establishes inconsistent annotations without adjudicating which is right. The export describes 1,553 YOLO-derived boxes and lists MIT. A [possible upstream record](https://doi.org/10.5281/zenodo.15571607) describes 1,093 boxes and lists CC BY 4.0. We could not establish the lineage. No export pixels, labels, overlays or trained weights are included in the public project.

### 5.5 A second detector with grouped development

**The revised CNN matched 36/60 Danish and 104/578 US vessel boxes.** At IoU 0.50, Danish precision was 83.7% and recall 60.0%. On the larger US sample, precision was 63.4% and recall 18.0%. The model misses most US vessels. It should not be used to count all ships, infer tanker class or measure a port's true throughput.

**Why change the model?** The original full Danish training set had just 450 positive center cells in 375,808, and 186/451 boxes measured at most six pixels on the shorter side. A two-pixel error on a small box can erase a match. We fused features from strides 2, 4 and 8, supervised a Gaussian neighborhood instead of a single center cell and predicted offsets normalized to object size. A focal-weighted binary loss emphasizes hard classifications and a weighted smooth L1 loss trains offsets and log sizes. The model averages outputs across eight rotations and reflections after reversing each transformation.

**Grouped selection.** Both score cutoffs were selected on the Danish calibration set. We connected exact five-band overlaps across the full candidate roster. For each group containing DEN/train, the hash of its smallest development identifier assigns it to fitting or calibration. Fitting used 285 patches in 232 components, 362 boxes and 52 explicit empty patches. Calibration used 82 patches in 72 separate components, 89 boxes and 26 empty patches. Both architectures used exactly those same groups. We independently maximized development F1 at IoU 0.50 over cutoffs 0.15 to 0.80 in steps of 0.05, resolving ties toward the higher cutoff. Neither model was refit after selection.

| Pipeline on the same 82 calibration patches | F1 at 0.50 score | Chosen score | Chosen F1 | Empty alarms at chosen score |
| --- | --- | --- | --- | --- |
| Original architecture, matched training | 0.236 | 0.35 | 0.370 | 3/26 |
| Revised detector | 0.441 | 0.40 | 0.489 | 1/26 |

We bounded Gaussian spread per axis to 1.5–4 source pixels, preserving the full box regression target. Two very large annotations otherwise dominated the center weights. The uncapped version reached 0.397 maximum F1 on the same calibration set, compared with 0.489 under the cap. This is a single-seed development comparison. Both calibrated detectors use suppression IoU 0.30. Suppression can merge close neighbors even when two ships are present. The revised model used 40 epochs, seed 2023 and five CPU threads. The matched original kept 32 epochs, seed 421 and single-view inference. Several training and inference choices changed, so we cannot attribute the difference to architecture alone.

**Evaluation pools and run history.** We excluded every evaluation component touching development, the previously explored USA/val sample or the other evaluation pool. The remaining 74 DEN/val and 401 USA/train patches were reserved for evaluation. The latter name is the exporter's split label. No US image trained either network. This is a repeated, exploratory evaluation. The earlier US failure motivated the redesign. Grouping limits exact overlap but cannot establish independence of acquisitions, countries or underlying scenes.

An earlier run had already scored these same 60 Danish and 578 US boxes. It trained the original comparator on all 367 Danish development patches with a fixed 0.50 cutoff. That comparator scored F1 of 0.286 in Denmark and 0.100 in the US. Its larger training set and different threshold policy made the comparison uneven. Table 5b therefore uses identical training groups and separate development calibration for both models. The original comparator changed. The revised detector used the same fit IDs and 0.40 cutoff and produced identical per-patch scores in both runs. Section 5.6 reports a separate predeclared test on Finnish coastal imagery. Establishing acquisition independence would require traceable source metadata for both datasets.

<!-- refined -->

| Method | Images | TP/FP/FN | P | R | F1 | IoU | F1@.75 | Empty FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DK refined | 74 | 36/7/24 | 0.8372 | 0.6000 | 0.6990 | 0.6873 | 0.2136 | 1/22 |
| DK original | 74 | 27/25/33 | 0.5192 | 0.4500 | 0.4821 | 0.6772 | 0.1607 | 0/22 |
| DK baseline | 74 | 5/6/55 | 0.4545 | 0.0833 | 0.1408 | 0.6071 | 0.0000 | 1/22 |
| US refined | 401 | 104/60/474 | 0.6341 | 0.1799 | 0.2803 | 0.6588 | 0.0674 | 2/78 |
| US original | 401 | 65/126/513 | 0.3403 | 0.1125 | 0.1691 | 0.6616 | 0.0312 | 5/78 |
| US baseline | 401 | 58/216/520 | 0.2117 | 0.1003 | 0.1362 | 0.6600 | 0.0235 | 16/78 |
| US groups refined | 324 | 85/48/306 | 0.6391 | 0.2174 | 0.3244 | 0.6539 | 0.0725 | 2/78 |
| US groups original | 324 | 55/103/336 | 0.3481 | 0.1407 | 0.2004 | 0.6549 | 0.0364 | 5/78 |
| US groups baseline | 324 | 36/146/355 | 0.1978 | 0.0921 | 0.1257 | 0.6496 | 0.0175 | 16/78 |

<!-- /refined -->

*Table 5b. Matched-data comparison at IoU 0.50, with 0.75 F1 and empty-patch false alarms. P and R stand for precision and recall. The final three rows retain one representative per connected US component. The 74 Danish patches were already in distinct components.*

Using one representative for each of the 324 US components retained 391 boxes. Revised F1 was 0.324 versus 0.200 for the matched original. Fully contained overlapping annotations disagreed 22 times in the larger US evaluation sample. Detection agreement with a label export is an imperfect measure of vessel presence.

**Where US recall fell.** The revised model missed a larger share of small, off-center and multiple-vessel examples. Each row below divides the same 578 US reference boxes in two. The rows overlap, so these descriptive differences cannot isolate the effect of any one factor. No exact pixel overlap was detected across retained partitions. Independence of the underlying acquisitions remains unverified.

<!-- us_recall -->

| Reference groups | First group | Second group |
| --- | --- | --- |
| Shorter side ≤6 px vs >6 px | 19/196 (9.7%) | 85/382 (22.3%) |
| Centered vs off-center | 87/343 (25.4%) | 17/235 (7.2%) |
| One vs multiple labeled vessels in patch | 74/192 (38.5%) | 30/386 (7.8%) |

<!-- /us_recall -->

*Table 5c. Matches divided by reference boxes at IoU ≥ 0.50. We assigned detections one-to-one within each full patch before grouping. Centered means the reference center lies within 16 pixels of the patch center on both axes. Each row accounts for all 104 matches.*

**Center bias.** In DEN/train, 267/289 positive patches have a box center within 16 pixels of the image center on both axes. As a development diagnostic, we selected 80 calibration patches where all 83 boxes would remain fully in view, including 26 empty patches. Translating the imagery and labels by 16 pixels horizontally, filling exposed columns with per-channel medians, gave F1 of 0.492 left and 0.500 right versus 0.504 without translation. This checks a modest displacement. It does not simulate unrestricted coastal search.

![Confidence calibration curves and performance by evaluation pool](figures/detectors.png)

*Figure 6. Both score cutoffs come from the same Danish calibration groups. The right panel evaluates the fixed choices. Higher F1 in Denmark than in the US points to a transfer problem. The figure uses aggregate metrics only.*

### 5.6 A frozen search on the Finnish coast

**The detector failed to transfer to this sample.** At IoU 0.50 and 0.75, none of its 88 predictions matched the 313 sampled 2022 references. The US and Danish benchmarks used patches that often put a vessel near the middle. We therefore ran the same detector over a systematic sample of coastal imagery. The Finnish Environment Institute's two experts drew vessel boxes independently of this project. Their labels can include wakes. They used a two-by-two-pixel minimum and left persistent features unmarked. This changes both the size of a target and what counts as a target.

**Selection before label access.** The [May 2024 source](https://doi.org/10.5281/zenodo.10046342) lists six test acquisitions on two tiles. All six product IDs were present on the public mirror. The March 2025 release lists seven test acquisitions, adds 19 June 2022, changes several processing versions and revises one July count. Only one of its exact product IDs was present there. We used only the original release. The 2024 product and count tables disagree on processing baseline N0500 versus N0301 for 14 July 2021. We used N0500 and separated that date from the five-date 2022 primary comparison. Public metadata included aggregate counts. Neither these counts nor box locations determined the grid or model.

**Frozen search.** We reconstructed the previously selected CNN with its 285 Danish fitting patches and hashed the tensors. Each 10,980 × 10,980 image contributed a 5 × 5 grid of disjoint 1,024-pixel squares. We kept windows with at least 95% nonblack pixels. Each retained square required 121 overlapping 128-pixel crops, including end-aligned edges. We applied the original square-root RGB scaling, eight views, score ≥ 0.40 and suppression above IoU 0.30 within and across crops. We used no Finnish data for fitting or model selection and never chose crops from reference locations.

Five dates supplied native 10 m L1C true-color images. For 26 August, the file named as true color was a metadata archive even though its checksum matched. We used the same product's red, green and blue bands under the predeclared fallback. We restored 15-bit samples from their left-aligned 16-bit buffers before subtracting 1,000. A reflectance of 0.25 reaches byte 255 in this conversion. Native L1C true color saturates at 0.3563 and reserves zero for missing pixels. The fallback can clip bright pixels sooner and map dark water to black. This is a source of variation across dates.

<!-- optical_dates -->

| Date | Tile | Windows | Boxes | Pred. | ≥ 0.50 | ≥ 0.75 |
| --- | --- | --- | --- | --- | --- | --- |
| 2021-07-14 | 34VEN | 25/25 | 124/450 | 22 | 0 | 0 |
| 2022-06-17 | 34VER | 25/25 | 11/83 | 12 | 0 | 0 |
| 2022-06-24 | 34VEN | 25/25 | 120/424 | 27 | 0 | 0 |
| 2022-07-12 | 34VER | 25/25 | 40/183 | 12 | 0 | 0 |
| 2022-08-13 | 34VEN | 25/25 | 113/399 | 24 | 0 | 0 |
| 2022-08-26 | 34VER | 25/25 | 29/88 | 13 | 0 | 0 |

<!-- /optical_dates -->

*Table 5d. Windows retained over planned, followed by reference centers retained over v1 layer records, predictions and one-to-one matches at each IoU. The 2021 row is a sensitivity check. The sampled area fraction refers to the tile grid, including land.*

All 150 windows passed the support rule. Each date covers 21.74% of its tile grid. In 2022, 313 of 1,177 reference centers fell inside the sample and 864 lay outside. Including 2021, 437 of 1,627 were sampled and 1,190 lay outside. We kept every eligible window, including 85 of 125 primary windows with no recorded box. Those 85 contributed 51 of the 88 predictions. Across all six dates, 101 such windows contributed 70 of 110 predictions.

<!-- optical_pooled -->

| Set | IoU | Hits | Unpaired pred. | Misses | P′ | Recall | F1′ | Mean IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | 0.50 | 0 | 88 | 313 | 0.0000 | 0.0000 | 0.0000 | — |
| 2022 | 0.75 | 0 | 88 | 313 | 0.0000 | 0.0000 | 0.0000 | — |
| 2021 | 0.50 | 0 | 22 | 124 | 0.0000 | 0.0000 | 0.0000 | — |
| 2021 | 0.75 | 0 | 22 | 124 | 0.0000 | 0.0000 | 0.0000 | — |
| All six | 0.50 | 0 | 110 | 437 | 0.0000 | 0.0000 | 0.0000 | — |
| All six | 0.75 | 0 | 110 | 437 | 0.0000 | 0.0000 | 0.0000 | — |

<!-- /optical_pooled -->

*Table 5e. Agreement with supplied boxes. With M matched pairs, D detections and L sampled reference boxes, P′ = M/D, recall = M/L and F1′ = 2M/(D+L). Mean IoU covers matched pairs only. A dash means an undefined ratio. The five 2022 dates form the primary set. The pooled rows add 2021 to those same dates.*

Including the 2021 revisit left zero matches against 437 references. Precision relative to the annotations, recall and F1 are zero at both cutoffs. Mean matched IoU is undefined.

**Why check the geometry?** A georeferencing mistake could also produce zero matches. An independent check decoded all 1,627 polygons, verified their bounds and repeated the comparison in pixels and projected meters. The upper-left pixel centers lay half a pixel inside the grid edges, as expected. Of 359 possible within-window pairs across the six dates, only one intersected at all, with IoU 0.293584. One-to-one assignment could not have produced a match. In the primary sample, the median shorter side measured 4.15 pixels for references and 7.71 for predictions. This post-score observation shows a scale difference. It cannot isolate the effects of vessel size, wakes, rendering, background or training bias.

**Coverage limits.** The southern 34VEN strip overlapping 34VEM is deliberately unannotated. The last sampled window ends 12.52 km north of the tile's southern edge, clear of that roughly 9.5 km strip. The provider also filtered predictions using Finnish waters and borders, rocks, navigation lights, turbines and object size. We could not reconstruct dated masks from the release. We report raw agreement in the sampled windows with no such filtering. The support screen cannot certify water, cloud clearance or completeness. Unmatched predictions are unresolved. There are **zero documented empty scenes**, so an empty-scene false-alarm rate and true-negative rate are unmeasured. This prevents direct comparison with the authors' filtered benchmark or a claim about whole-scene precision.

**How independent is this test?** The [pre-label receipt](data/holdout_optical/seal.json) binds the six-scene prediction ledger and the ordered window roster to the model, inputs, scorer and overlap audit. It checks local consistency but cannot independently prove access order. The two image passes agreed on every decoded window hash. Across 152,712,150 positions, no exact translation of a nonconstant 16 × 16 block from the 1,061 prior patches was found. The original export lacks source dates and georeferenced tile IDs, and its upstream provenance remains unresolved. Different renderings can hide shared source pixels. This is a geographically external, independently annotated retrospective test. Exact acquisition independence is unverified. The dates revisit two locations and cannot be treated as independent replicates. No result here identifies tankers or establishes that every unmatched detection depicts a non-vessel.

## 6. Activity and price backtests

### 6.1 A direct comparison with shipping activity

Let Zₚ be the fixed number of surveyed berth zones in port p. A port-month is complete only when all Zₚ zones pass the quality gate. Let I denote an indicator. The signal is an occupied **fraction**, so multiple candidates in a single zone contribute one occupied zone.

```text
xₚ,ₘ = Σⱼ I(candidate countₚ,ₘ,ⱼ > 0) / Zₚ
Sₘ   = ports with complete observations and eligible timestamps
xₘ   = Σₚ∈Sₘ xₚ,ₘ / |Sₘ|      when |Sₘ| ≥ 7 of 14
```

The basket of sites is fixed. Its observable members vary. The mean gives a small survey and a large one equal weight, and prevents cloud-obscured locations from entering as zero. Changes in composition can still move the mean. The main series uses **only the shape detector**. It uses neither the CNN nor the fitted logistic classifier. It is a summary of selected locations, with no estimate of ship identity, load or tonnage.

We matched 245 complete port-months to PortWatch's total tanker entries divided by calendar days in that month. The median of 14 within-port Pearson correlations was **0.140**, ranging from −0.567 at Ceyhan to 0.523 at Tarragona. Table 4 reports every site. One optical snapshot and a month of port-wide AIS entries measure different populations. Long stays can increase occupied time without increasing calls. Multiple berths, revisit timing, seasonality and vessel mix further weaken the comparison. PortWatch is used for retrospective context only.

### 6.2 Information available at each forecast

1. In month M select the lowest tile-cloud observation among the month's eligible catalog items for each site, breaking ties by ID. Require acquisition, STAC creation and last update before the decision cutoff. Apply per-zone quality without replacing a cloudy winner.
2. Issue at **00:00 UTC on day 8 of M+1**, after the selection window closes. The sensitivity runs add 7 or 30 days to each selected scene's catalog availability and drop late observations. They do not search for a better substitute.
3. Target the log change from the first to the last published observation **within M+2**. This avoids overlapping target months. January 2024 through February 2025 is the designated evaluation period. The earliest eligible price targets supply training history.
4. Assume ECB daily reference fixes are available by the next month boundary. Allow 45 additional calendar days after month close for EIA Brent labels. Each issue uses only earlier eligible outcomes with assumed release strictly before the origin. Require six such months and refit the intercept and slope at each issue.
5. Compare the fit with zero change and the mean of the same training returns on **identical target months**. Neither using more ports nor reporting two price series multiplies the number of independent calendar outcomes.

This is a retrospective simulation. STAC record timestamps can reflect reprocessing and give no guarantee of actual historical file availability. The current price snapshots do not recreate historical revisions. The port roster, image rules and study design were developed with hindsight. The pricing regression is out of sample in calendar order, but only four issue dates follow the last development image of October 4, 2024. No historical live deployment is implied.

### 6.3 Formula, loss and paper assumptions

For positive first and last reference levels P in target month t, let yₜ = ln(Pₜ,last / Pₜ,first). Using only available earlier pairs, minimize the sum of squared residuals plus the square of the slope. With a fixed unit penalty and an unpenalized intercept, the forecast has a closed form.

```text
β̂ = Σᵢ (xᵢ − x̄)(yᵢ − ȳ) / [1 + Σᵢ (xᵢ − x̄)²]
ŷ = ȳ + β̂ (x − x̄)
MAE  = 10,000 × mean(|y − ŷ|)
RMSE = 10,000 × √mean((y − ŷ)²)
```

The primary loss is mean absolute error in basis points of log change. Lower is better. A separate paper calculation takes direction d = sign(ŷ) for the target interval, resets to flat afterward and scores **10,000 d y − c |d|**. We show mean monthly scores for c = 0, 10 and 50 basis points per active round trip, including each rule's flat months. The long comparator holds a positive sign every eligible month. This is an additive direction score against indicative reference levels. There are no executable fills, futures rolls, financing, leverage, margin, borrow, market impact or realized portfolio returns.

### 6.4 Primary results

<!-- errors -->

| Target | +days | n | MAE fit | Mean | Zero | RMSE fit | Mean | Zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Brent | 0 | 13 | 445.81 | 431.11 | 427.23 | 558.44 | 548.02 | 552.69 |
| Brent | 7 | 13 | 446.85 | 431.11 | 427.23 | 559.18 | 548.02 | 552.69 |
| Brent | 30 | 0 | — | — | — | — | — | — |
| EUR/USD | 0 | 13 | 137.72 | 136.82 | 128.07 | 165.15 | 164.59 | 152.89 |
| EUR/USD | 7 | 13 | 138.02 | 136.82 | 128.07 | 165.33 | 164.59 | 152.89 |
| EUR/USD | 30 | 0 | — | — | — | — | — | — |

<!-- /errors -->

*Table 6. Out-of-sample price errors in basis points. The first Mean and Zero columns are MAE, the second pair RMSE. Added delay applies to satellite metadata. Dashes indicate no eligible evaluation.*

**The satellite fit lost to both baselines on both targets.** It beat zero on 5/13 Brent and 6/13 EUR/USD absolute errors. February 2024 imagery failed panel coverage, leaving April 2024 unscored. Seven more days of assumed availability delay did not change the conclusion. Thirty days left zero forecasts. The two shorter checks below are nested slices of those 13 forecasts. They retain the same historical regression fits.

<!-- cutoffs -->

| Target | Issue after | n | Fit MAE | Mean | Zero |
| --- | --- | --- | --- | --- | --- |
| Brent | Oct 4 | 4 | 145.11 | 142.21 | 166.82 |
| Brent | Oct 31 | 3 | 185.87 | 181.63 | 198.52 |
| EUR/USD | Oct 4 | 4 | 169.26 | 167.36 | 154.04 |
| EUR/USD | Oct 31 | 3 | 107.47 | 104.98 | 104.98 |

<!-- /cutoffs -->

*Four issues follow the October 4 image, from October 8, 2024 through January 8, 2025. Three follow the close of October, from November 8 through January 8. The October 8 issue used September imagery. Neither cutoff certifies when the detector was frozen.*

![Observed and predicted monthly changes for both targets](figures/forecasts.png)

*Figure 7. Actual and predicted reference changes. The two scales differ. The forecast often stays near the historical mean while the observed series moves substantially. The gray slot is excluded from every comparator.*

<!-- paper -->

| Target | Sign rule | Active | 0 bp | 10 bp | 50 bp |
| --- | --- | --- | --- | --- | --- |
| Brent | model | 13 | -10.25 | -20.25 | -60.25 |
| Brent | mean | 13 | 33.48 | 23.48 | -16.52 |
| Brent | zero | 0 | 0.00 | 0.00 | 0.00 |
| Brent | long | 13 | 42.05 | 32.05 | -7.95 |
| EUR/USD | model | 13 | -0.88 | -10.88 | -50.88 |
| EUR/USD | mean | 13 | -0.88 | -10.88 | -50.88 |
| EUR/USD | zero | 0 | 0.00 | 0.00 | 0.00 |
| EUR/USD | long | 13 | -0.88 | -10.88 | -50.88 |

<!-- /paper -->

*Table 7. Average monthly directional scores in basis points over the 13 matched months. The EUR/USD fit was positive every month, making its direction rule identical to the always-long comparator. The Brent rule lost 10.25 bp per month before assumed costs.*

### 6.5 Can learned image features be used without future training labels?

We ran a separate replay. At the start of each image month we refit both the feature scaler and the logistic classifier, requiring both classes, at least one complete intervening calendar month and 14 days of assumed review time after the later of catalog availability and selection close. Two historical Rotterdam records were recreated in 2026 and excluded. The earliest fit used only three eligible zone states. By December 2024 it used 44. Previous signals remain as issued. No external review label or 2025 image enters training. Actual review times are unavailable, so these are simulated availability rules.

<!-- chronology -->

| Target | +days | n | Learned | Shape | Mean | Zero |
| --- | --- | --- | --- | --- | --- | --- |
| BRENT | 0 | 10 | 449.29 | 449.40 | 453.41 | 426.47 |
| BRENT | 7 | 10 | 449.17 | 449.88 | 453.41 | 426.47 |
| BRENT | 30 | 0 | — | — | — | — |
| EURUSD | 0 | 11 | 148.35 | 146.93 | 146.14 | 140.41 |
| EURUSD | 7 | 11 | 148.49 | 147.10 | 146.14 | 140.41 |
| EURUSD | 30 | 0 | — | — | — | — |

<!-- /chronology -->

*Table 8. Matched MAE in basis points. Learned and shape inputs use identical contributing ports, training target months and forecast dates. Warmup delays reduce the sample further.*

The learned signal still lost to zero change on both targets. Its slight Brent difference from the shape input is smaller than the cost scenarios by orders of magnitude. The box CNN has no verified historical training cutoff for these ports. Using its predictions as a historical trading signal would introduce an untested timing assumption.

## 7. Future work

1. **Test on new port imagery.** Preserve the Finnish result and freeze any new model, geometry, thresholds, audit hashes and decision dates before the next observations. Preselect future overpasses at external ports. Have two human readers independently mark dated boxes, empty zones and visibility before revealing predictions. Adjudicate disagreements and report per-port false alarms and localization error.
2. **Verify vessel type separately.** Match timestamped, licensed AIS tracks and vessel registers to imagery with a declared time and position tolerance. Validate on ports and dates absent from training. Include non-tankers, fixed pier structures and no-ship intervals. Cargo, capacity and operating status require additional evidence.
3. **Validate physical events.** Obtain dated construction or removal records and independently mapped footprints, including unchanged controls. Use calibrated reflectance and registration checks around clipped roofs. Score event location, direction, delay and abstention on the same pairs.
4. **Test economics prospectively.** Log observed publication times and price vintages. Use more frequent snapshots and longer non-overlapping periods. Start with berth dwell time or terminal throughput. Any later trading study needs actual instruments, executable timestamps and realistic costs.

## 8. Conclusion

The most defensible finding is spatial. A constant count hid visible changes in berth occupancy, and a correct tank total concealed a missed location. Small samples, clipping, repeated map references and strong differences between ports limit what these detections can establish. The frozen vessel detector matched no expert boxes on the sampled Finnish coast, so its predictions are unsuitable for counting traffic there. The price experiments offer no evidence of a useful trading advantage. A credible next milestone is independent, prospective vessel and infrastructure validation.

## 9. References and data attribution

- Contains modified Copernicus Sentinel data (2022–2026). [Earth Search STAC](https://earth-search.aws.element84.com/v1/api.html) and [Sentinel-2 COG archive](https://registry.opendata.aws/sentinel-2-l2a-cogs/) supply the catalog and image blocks. [Copernicus Sentinel-2 products](https://sentiwiki.copernicus.eu/web/s2-products) describes the product layers.
- © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0. Numbered Rotterdam tank ways and versions are recorded with the reference inventory. [Vopak](https://www.vopak.com/terminals/maasvlakte-olie-terminal-rotterdam?language_content_entity=en), [HAROPA](https://www.haropaport.com/fr/antiferle-havre), [Marseille Fos](https://www.marseille-port.fr/en/les-bassins), [Trieste TAL](https://www.tal-oil.com/en/transalpine-pipeline/trieste) and [Port of Gdańsk](https://www.portgdansk.pl/en/about-port/terminals-and-quays/liquid-fuel-terminal/) describe terminal context.
- Janne Mäyrä and Ari-Pekka Jokinen, Finnish Environment Institute (Syke), [marine vessel annotations, 2024](https://doi.org/10.5281/zenodo.10046342), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We projected, sampled and clipped boxes for aggregate comparisons. [March 2025 catalog](https://doi.org/10.5281/zenodo.15019034) used for revision checks only. Contains modified Copernicus Sentinel data (2021–2022) from [Google Cloud Public Data](https://cloud.google.com/storage/docs/public-datasets/sentinel-2). See the [Sentinel legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice), [true-color definition](https://sentiwiki.copernicus.eu/web/glossary) and [sample decoding](https://github.com/python-pillow/Pillow/blob/12.2.0/src/libImaging/Jpeg2KDecode.c#L135-L176).
- jfloresf, [sen2ms-optical export](https://huggingface.co/datasets/jfloresf/sen2ms-optical), revision `878772d858d31d6a491d1ecf459b821b68377351`. See Section 5.4 for attribution and label uncertainty.
- **Port activity estimates.** Sources: Kpler; UN Global Platform; IMF PortWatch ([portwatch.imf.org](https://portwatch.imf.org/)). See the [PortWatch FAQ](https://portwatch.imf.org/pages/faqs), [daily port data](https://www.arcgis.com/home/item.html?id=83b1bbc7b3354c5fb1f40673bb8f852e) and [port directory](https://www.arcgis.com/home/item.html?id=acc668d199d1472abaaf2467133d4ca4). Monthly aggregates and comparisons are project calculations.
- U.S. Energy Information Administration, [Europe Brent Spot Price FOB](https://www.eia.gov/dnav/pet/hist/RBRTED.htm), daily USD per barrel. European Central Bank, [EXR.D.USD.EUR.SP00.A](https://data.ecb.europa.eu/data/datasets/EXR/EXR.D.USD.EUR.SP00.A), USD per EUR, with [publication and usage notes](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html).

## Appendix A. Forecast ledger

<!-- trials -->

| Target | Issued | Sites | x | Train | Brent | Fit | Mean | FX | Fit | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024-01 | 2023-12-08 | 10 | 0.400 | 7/9 | 847.1 | 18.0 | 74.2 | -109.2 | 48.7 | 45.9 |
| 2024-02 | 2024-01-08 | 11 | 0.470 | 8/10 | 284.2 | -28.4 | 3.3 | 11.1 | 59.5 | 57.2 |
| 2024-03 | 2024-02-08 | 9 | 0.315 | 9/11 | 157.9 | -135.4 | -65.6 | -1.8 | 41.6 | 42.1 |
| 2024-05 | 2024-04-08 | 9 | 0.611 | 11/13 | -508.2 | 17.9 | 11.4 | 142.9 | 37.2 | 36.3 |
| 2024-06 | 2024-05-08 | 10 | 0.633 | 12/13 | 1322.6 | 42.8 | 34.1 | -127.2 | 37.5 | 36.3 |
| 2024-07 | 2024-06-08 | 12 | 0.611 | 13/14 | -617.0 | 49.8 | 43.6 | 76.9 | 45.2 | 44.0 |
| 2024-08 | 2024-07-08 | 10 | 0.683 | 13/15 | -144.8 | 55.6 | 43.6 | 272.5 | 33.3 | 32.5 |
| 2024-09 | 2024-08-08 | 12 | 0.528 | 14/16 | -728.8 | 3.6 | 4.2 | 121.3 | 35.1 | 35.3 |
| 2024-10 | 2024-09-08 | 11 | 0.591 | 15/17 | -276.0 | 98.5 | 92.1 | -185.7 | 50.3 | 49.3 |
| 2024-11 | 2024-10-08 | 11 | 0.561 | 16/18 | 71.7 | 48.9 | 47.8 | -301.2 | 53.4 | 53.3 |
| 2024-12 | 2024-11-08 | 8 | 0.375 | 17/19 | 240.2 | 21.0 | 36.4 | -112.9 | 36.4 | 40.7 |
| 2025-01 | 2024-12-08 | 11 | 0.394 | 18/20 | 126.6 | -22.6 | -6.1 | 69.5 | 19.8 | 23.6 |
| 2025-02 | 2025-01-08 | 8 | 0.354 | 19/21 | -228.8 | -39.6 | -20.3 | 132.5 | 9.1 | 17.1 |

<!-- /trials -->

*Each row gives the UTC issue date, number of eligible ports, mean occupied fraction x and earlier released training outcomes for Brent/FX. Each target's observed change, fitted change and past mean are in basis points. Zero always predicts 0. The full JSON includes contributors, exact reference dates, level endpoints, coefficients, losses and skip reasons.*

### Single-port comparisons

<!-- individual -->

| Port | Oil n | Fit | Mean | Zero | FX n | Fit | Mean | Zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Le Havre | 12 | 392.4 | 389.6 | 392.2 | 12 | 134.1 | 135.1 | 129.6 |
| Fos-sur-Mer | 9 | 438.2 | 431.9 | 458.5 | 9 | 145.7 | 148.6 | 130.1 |
| Augusta | 6 | 307.5 | 278.7 | 324.8 | 6 | 155.3 | 151.3 | 151.0 |
| Bilbao | 9 | 433.8 | 430.5 | 418.8 | 10 | 148.7 | 151.1 | 114.0 |
| Ceyhan | 10 | 484.5 | 425.2 | 432.0 | 10 | 132.3 | 134.1 | 122.5 |
| Fawley | 4 | 493.6 | 509.5 | 386.0 | 4 | 135.6 | 128.3 | 142.3 |
| Gdansk | 5 | 488.0 | 473.8 | 356.9 | 5 | 122.1 | 121.9 | 158.4 |
| Genoa | 11 | 483.5 | 484.1 | 468.4 | 11 | 114.9 | 114.9 | 116.2 |
| Gothenburg | 11 | 467.2 | 484.6 | 472.6 | 11 | 143.9 | 136.5 | 133.0 |
| Huelva | 14 | 422.3 | 410.5 | 401.6 | 14 | 134.6 | 131.9 | 121.0 |
| Sines | 9 | 497.8 | 484.4 | 414.0 | 10 | 127.9 | 127.9 | 100.4 |
| Tarragona | 10 | 419.4 | 417.3 | 374.4 | 11 | 124.9 | 127.3 | 118.0 |
| Trieste | 12 | 409.7 | 444.1 | 435.3 | 12 | 138.1 | 137.4 | 131.6 |
| Wilhelmshaven | 5 | 392.4 | 402.6 | 292.3 | 6 | 204.4 | 198.4 | 178.4 |

<!-- /individual -->

*Each column group gives scored months and MAE in basis points for the separate fitted, historical mean and zero rules. Port samples differ. These are diagnostics of coverage and sensitivity, with shared calendar outcomes. No port was selected for its performance.*

## Appendix B. Reproduction and code map

From the repository root with the documented dependencies available, use the following commands. The first pass downloads public data on cache misses. Append `--offline` to the data commands for local replay. Translation requires the existing verified cache. The written renderer uses local results only.

```sh
python -m oilwatch --all
python -m oilwatch.ship_boxes --threads 5 --save
python -m oilwatch.ship_boxes --threads 1 --save
python -m oilwatch.refined --save
python -m oilwatch.refined --uncapped-development --save
python -m oilwatch.translation
python -m oilwatch.paper
python -m pytest -q
```

| Component | Files under oilwatch/ | Reproduction check |
| --- | --- | --- |
| Imagery | retrieval.py, ports_data.py, network.py | UTC timestamps, grid, candidate catalogs and native pixel hashes |
| Shape detection | detection.py, assessment.py, metrics.py | One-to-one assignment, missingness, order and transitions |
| Failure analysis | diagnostics.py, availability.py, stress.py | Geometry, clipping and controlled perturbations |
| Supervised models | learned.py, ship_boxes.py, refined.py | Training cohorts, label eligibility, split groups, thread count |
| Finnish transfer | optical_freeze.py, optical_source.py, optical.py | Rebuilt tensor hash, SAFE digests and tiled RGB inference |
| Pre-label checks | optical_overlap.py, optical_audit.py, optical_score.py | Ordered eligibility and image hashes, prediction seal, one-to-one agreement |
| Economics | activity.py, forecast.py, chronology.py, brent.py | Source digests, simulated release gates and matched losses |
| Presentation | visuals.py, report.py, plates.py, paper.py | Matching data, image overlays, tables and embedded figures |

The Finnish test is a separate replay. After the refined cache exists, run the following commands from the project root using a fresh output directory. The [reproduction notes](data/holdout_optical/README.md) give the exact recorded runtime and overlap comparison. The report uses the published aggregate JSON. Use the recorded seal unchanged.

```sh
python -m oilwatch.optical_freeze
python -m oilwatch.optical --run outputs/optical/replay
python -m oilwatch.optical_overlap > outputs/optical/replay/overlap.json
cmp data/holdout_optical/overlap.json outputs/optical/replay/overlap.json
python -m oilwatch.optical_audit --run outputs/optical/replay
python -m oilwatch.optical_score --run outputs/optical/replay
```

A first command-line save attempt failed at the final rename because the path class had not been imported. The corrected save path now has regression tests covering replacement of the selected report and preservation of unrelated files. Two complete runs of the matched Danish/US detector comparison in Section 5.5 produced byte-identical results on this machine.

The root README describes the configuration files, source adapters, optional dependencies and safe update workflow. The numerical tables are generated between marked sections of this report. Refreshing tables after a changed experiment requires a corresponding review of the narrative.
