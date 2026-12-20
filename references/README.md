# Maasvlakte tank reference

[`tanks.json`](tanks.json) contains 39 mapped storage-tank footprints, each reduced to a bounding box on the project's 10 m image grid. These fixed references allow a localization check against an independent map. They provide no observations of vessel type, tank contents, operation or the date a structure appeared.

**© OpenStreetMap contributors.** The derived footprint database is available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Retain the attribution and license when redistributing the data. [OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright)

## Source and dates

The [OSM map extract](https://api.openstreetmap.org/api/0.6/map.json?bbox=4.046,51.9645,4.079,51.981) is live. The JSON preserves the source extract's SHA-256, way IDs and versions, and the derived boxes so a later map edit cannot silently change a score.

The 747 distinct polygon vertices in the extract were last edited in three changesets. Their metadata names JOSM as the editor and cites the following imagery sources.

| Last edit | Vertices | Imagery recorded by contributor |
| --- | ---: | --- |
| 2019-07-16 | 18 | [PDOK aerial, 25 cm](https://www.openstreetmap.org/changeset/72311657) |
| 2021-02-02 | 670 | [Maxar Premium Imagery](https://www.openstreetmap.org/changeset/98604872) |
| 2023-11-20 | 59 | [PDOK aerial, 7.5 cm](https://www.openstreetmap.org/changeset/144246495) |

All 39 way records were last edited on 2025-12-19. The [changeset](https://www.openstreetmap.org/changeset/176152171) mentions moving names to reference tags, road alignment and silo edits. Changeset sources cover whole batches of edits. They cannot establish who traced each outline, the acquisition date for each source image, or manual verification on any Sentinel-2 date.

## Reproducing the boxes

1. From the extract, take closed ways tagged `man_made=storage_tank` with `ref` from `1` through `39`. Require one way per reference. This excludes eight unnumbered tanks in the wider area. Resolve each vertex by node ID.
2. Project each WGS84 longitude and latitude into WGS84 / UTM zone 31N (EPSG:32631). The conversion used the [sixth-order Transverse Mercator series](https://proj.org/en/stable/operations/projections/tmerc.html) with a 3° E central meridian and scale 0.9996. A second projection calculation using the Snyder series agreed within 0.5 mm at all 747 nodes. This checks numerical conversion only.
3. The 31UET crop starts at column 7160, row 4020, with width 304 and height 240. Its upper-left **pixel edge** is (571580 E, 5759820 N) metres. Convert projected coordinates to `x = (E - 571580) / 10` and `y = (5759820 - N) / 10`. The y-axis points down.
4. For each polygon take `[min(x), min(y), max(x), max(y)]` over its projected vertices. Round the final values to three decimal places. Use continuous edge coordinates without adding a pixel to the width or height. Sort by numeric reference.

The same footprints recur across dates. Errors in the basemap, image registration, roof position or shadow can shift a small box substantially. A new feature outside the numbered inventory needs its own dated observation. Check the imagery for visibility and coverage before treating any mapped footprint as observable.

## Dated reviews and vessel annotations

All coordinates refer to the unscaled 304 × 240 crop. Each box is `[x1, y1, x2, y2]` with left and top included and right and bottom excluded. The top-left pixel spans [0, 1) in each dimension. A 10 px square centered on pixel index (104, 111) spans [99.5, 109.5) horizontally and [106.5, 116.5) vertically.

- [tank_reviews.json](tank_reviews.json) records which dates received an AI visual check of the mapped field. A string `"reviewed"` reuses the 39 map boxes. A lower-contrast tank can remain visible by its circular outline while its bright-roof detection fails. The inventory is a static reference. It cannot establish that all tanks operated or were unchanged between dates.
- [vessels.json](vessels.json) contains AI proxy labels. The original review used enlarged unmarked images with a coordinate ruler. The 15 added records describe visual checks of raw RGB. The records cannot independently establish advance selection, reviewer blinding or the timing of detector choices. Each eligible scene covers all three surveyed water polygons. Include the full visible hull of a large ship whose center is in exactly one polygon. Exclude wakes, mooring lines, jetty arms, small craft and ships elsewhere. The red/white vessel by the northern jetty on 23 June 2024 and the white hull there on 1 September 2025 fall outside these zones.
- A recorded occupied or empty review is only one condition for scoring. Insufficient image quality overrides it. The simultaneous vessel total requires all three zones. Each zone can still be evaluated separately against a valid complete visual review.

For new independent annotations, open the raw crop before looking at detector predictions. Use the same geometry and keep any disputed or partial class unreviewed. A dated record in either file can explicitly supply boxes instead of the static inventory. For example, the following illustrates the schema with placeholder values.

```json
{
  "SCENE_ID": {
    "status": "reviewed",
    "boxes": [[21, 32, 43, 49]],
    "note": "Record the observer, date, source and any ambiguity here."
  }
}
```

An explicit `"empty"` requires an empty list. Missing keys, `"unlabeled"`, `"unreviewed"` and `"cloudy"` do not contribute negatives. Positive reviews require at least one box. If you replace the bundled references, update the provenance text and publish new measurements with the new sample size. The bundled labels provide no verified examples of construction, removal or vessel type.


## Additional observations

The [historic cohort](../data/audit.json) was sampled separately. The first optical AI reading is fixed as the primary review. [A second reading](audit/second_reader.json) measures agreement only within explicitly reviewed, jointly usable zones. The two agents were directed to use raw imagery and zone geometry. This workflow offers no independently verified blinding or human truth. The narrow feature at Outer on 9 June 2023 was judged too short for a clear large hull. No score was selected based on reader agreement.

[site.json](site.json) identifies the Rotterdam coordinate frame and polygons. [network_geometry.json](network_geometry.json) pins the canonical JSON of slug, grid, window and berths for the [external occupancy review](network_notes.md). A changed site requires a new review. The occupancy classifier trains on 2023 and 2024 observations and excludes the full 2025–2026 holdout. The separate price replay additionally gates the date of each fit.
