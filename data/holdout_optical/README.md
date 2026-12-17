# External vessel localization along the Finnish coast

This test asks whether a Danish-calibrated detector can find recorded vessels while searching coastal imagery without help from known ship positions. The new source is geographically external and independently annotated. The earlier export lacks dated tile footprints and its relationship to other datasets is unresolved. Exact acquisition independence cannot be established. This is separate from the repeated US experiment and the Rotterdam time series.

**Result.** The detector failed to transfer under the frozen protocol. The five 2022 dates produced zero matches from 88 detections against 313 sampled references. Adding the 2021 revisit gave zero from 110 detections against 437 references. Both IoU cutoffs agree. One of 359 within-window box pairs intersected, with overlap 0.293584. [Section 5.6](../../REPORT.md) reports the denominators and interpretation. The offline replay test in [test_optical.py](../../tests/test_optical.py) checks native image centers and recomputes pairwise IoU in meters after scoring.

## Evidence trail

1. [Protocol](protocol.md), [baseline hashes and settings](freeze.json) and [state tensor digest](weights.sha256) identify the existing model from Git revision `4a20a918f32d023a4983f03fe8b77bf7662c682f`. The earlier run saved metrics, so we reconstructed the trained state from 285 original Danish fitting patches and recorded its digest before external inference. No Finnish labels, locations or counts enter fitting or calibration. We did see the public catalog's aggregate counts during source checks.
2. [Selection](selection.md) and [product manifest](sources.json) cover all six original and seven newer test IDs. The catalog versions are identified by dated record DOIs. The 13 May 2024 release lists 15 products across five locations and six on the test tiles. The 13 March 2025 table lists 18 L1C products and seven test acquisitions, despite an introductory count of 15. The test table totals are 1,627 and 1,694. The extra date and a one-box revision are documented in the selection. The 2021 baseline ambiguity is isolated from the five-date 2022 primary estimate.
3. [SAFE source pins](safe.json) and [pre-label fallback record](fallback.md) explain a malformed true-color object, recovery from the exact same product and a correction for left-aligned sample values. Two superseded scans stopped with input receipts only. Neither produced the committed prediction digest. The corrected model input for 26 August is deliberately different from a native rendering. The [Copernicus glossary](https://sentiwiki.copernicus.eu/web/glossary) specifies L1C saturation at 0.3563 and reserves zero for missing pixels. Our frozen fallback saturates at 0.25, so it clips earlier and can round very dark pixels to black. Keep this date in the prespecified set, with its score visible separately.
4. [Exact-content check](overlap.json) compares the actual RGB bytes to 1,061 pinned Danish and US images. A 16 × 16 rolling hash filter is followed by an exact byte comparison at every translated position. A 31 × 31 aligned intersection contains a full prior grid block. Only nonconstant blocks count. The comparison cannot exclude altered radiometry, small intersections, resampling, unsampled areas or reuse of an acquisition across exports.
5. The [first-use receipt](seal.json) binds the exact prediction ledger and its eligible-window roster to the source files, model, rules, scorer and both audit scripts. Each window contributes its decoded SHA-256, even if excluded. A second digest covers eligible entries in acquisition, row and column order, each encoded as `[tile,date,x,y,nonblack,sha256]`. The two jobs must reproduce both digests and the same eligible count. The audit also rechecks the raw product identities and checksums. Only the audit command can create the receipt, before accessing the GeoPackages. The scorer hashes and parses a single ledger buffer and verifies the receipt before fetching or opening references. This provides a local consistency check. It cannot independently attest the chronology of access.
6. [Published results](results.json) contain scene aggregates, pooled metrics and reference file hashes. The paper reads these statistics and checks against the local verified replay if present. Raw source files, per-object annotations, predictions and model tensors are excluded from Git.

## Product inventory

These are the product-table IDs from the two records. Listed boxes are catalog totals, never inputs to inference. A mirror listing alone does not verify format. In particular, the last selected true-color filename concealed metadata. See the [source exception](fallback.md). The 2024 row for July 2021 uses the product-table ID despite a conflicting ID for its count.

| Catalog | L1C product ID | Listed boxes | Exact mirror ID |
| --- | --- | ---: | --- |
| 2024 | `S2B_MSIL1C_20210714T100029_N0500_R122_T34VEN_20230224T120043` | 450 | Yes |
| 2024 | `S2A_MSIL1C_20220624T100041_N0400_R122_T34VEN_20220624T120211` | 424 | Yes |
| 2024 | `S2A_MSIL1C_20220813T095601_N0400_R122_T34VEN_20220813T120233` | 399 | Yes |
| 2024 | `S2A_MSIL1C_20220617T100611_N0400_R022_T34VER_20220617T135008` | 83 | Yes |
| 2024 | `S2B_MSIL1C_20220712T100559_N0400_R022_T34VER_20220712T121613` | 183 | Yes |
| 2024 | `S2A_MSIL1C_20220826T100611_N0400_R022_T34VER_20220826T135136` | 88 | Yes |
| 2025 | `S2B_MSIL1C_20210714T100029_N0500_R122_T34VEN_20230224T120043` | 450 | Yes |
| 2025 | `S2B_MSIL1C_20220619T100029_N0510_R122_T34VEN_20240627T204751` | 66 | No |
| 2025 | `S2A_MSIL1C_20220624T100041_N0510_R122_T34VEN_20240714T110124` | 424 | No |
| 2025 | `S2A_MSIL1C_20220813T095601_N0510_R122_T34VEN_20240717T115958` | 399 | No |
| 2025 | `S2A_MSIL1C_20220617T100611_N0510_R022_T34VER_20240627T094433` | 83 | No |
| 2025 | `S2B_MSIL1C_20220712T100559_N0510_R022_T34VER_20240718T033027` | 184 | No |
| 2025 | `S2A_MSIL1C_20220826T100611_N0510_R022_T34VER_20240705T062429` | 88 | No |

## Replay without replacing the evidence

Use Python 3.11 and [the tested vision dependencies](../../requirements-vision.txt). The recorded machine used arm64 Python 3.11.15, OpenJPEG 2.5.4 in Pillow 12.2.0 and PyTorch 2.10.0 with five CPU threads. Numerical drift across platforms can change a byte digest. A failed equality check means the frozen result was not reproduced. Do not regenerate pins, replace the receipt or relax tolerances to make a replay pass.

First review the [training export terms](../ships/README.md) and populate the exact prior cache with `python -m oilwatch.refined --save` if needed. Use a new directory for each full prediction pass. The example assumes `outputs/optical/replay` does not already contain a run.

```sh
python -m oilwatch.optical_freeze
python -m oilwatch.optical --run outputs/optical/replay
python -m oilwatch.optical_overlap > outputs/optical/replay/overlap.json
cmp data/holdout_optical/overlap.json outputs/optical/replay/overlap.json
python -m oilwatch.optical_audit --run outputs/optical/replay
python -m oilwatch.optical_score --run outputs/optical/replay
python -c 'import json, pathlib as p; load = lambda x: json.loads(p.Path(x).read_text()); assert load("outputs/optical/replay/metrics.json") == load("data/holdout_optical/results.json")'
```

Run from the repository root and stop at any failure. The image command retrieves 926,218,071 bytes on a cold Finnish cache. Each 10,980 × 10,980 tile exceeds Pillow's default large-image warning threshold. The pipeline checks lengths, checksums, type and dimensions before processing and retains the library's protection. The last command that accesses data is the scorer, which retrieves the two 2024 GeoPackages. Add `--offline` to `optical` and `optical_score` to require local files. The other commands already run offline. The original run used `outputs/optical/verified` and `optical_audit --seal` exactly once. Replays verify the same receipt without this flag.

## Interpretation

Match within disjoint sampled windows only. A center on a right or lower edge is outside. Clip a retained box to its window. Maximize the number of eligible pairs first and their total IoU second. Count at inclusive 0.50 and 0.75. For M matches, D predictions and L sampled labels, the reported quantities are M/D, M/L and 2M/(D+L). Undefined ratios and the empty-scene false-alarm rate are null. The term precision refers strictly to agreement with the available labels. Windows with zero recorded objects still contribute to D. Rejected windows contribute to neither denominator.

The two experts' boxes may include wakes. Their annotation rules exclude small or persistent objects. We omit the known southern overlap and cannot reproduce their dated Finnish-water, border, rock, navigation-light and turbine masks. We do not apply their prediction-size screen. These scores cannot be compared directly with their postprocessed benchmark. The sample does not establish full-scene accuracy, negatives, tanker type, identity, cargo or movement. Dates repeat two footprints and are dependent.

## Attribution

Janne Mäyrä and Ari-Pekka Jokinen, Finnish Environment Institute (Syke), [Dataset for marine vessel detection from Sentinel 2 images in the Finnish coast, 2024](https://doi.org/10.5281/zenodo.10046342), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We sampled and reprojected the box coordinates to image edges, clipped them and computed aggregates. [2025 metadata](https://doi.org/10.5281/zenodo.15019034) informed the revision comparison only. Contains modified Copernicus Sentinel data (2021–2022) from [Google Cloud Public Data](https://cloud.google.com/storage/docs/public-datasets/sentinel-2) under the [Sentinel legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).
