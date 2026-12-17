# Monthly jetty surveys

The twelve site files here complement the [two French study areas](../ports/README.md). These twelve 168 × 168 pixel windows are for berth occupancy only. They have no tank field reference. The primary benchmark in Rotterdam keeps separate dates, geometry and references.

## Source and geometry

The source is the public [Earth Search Sentinel-2 L2A catalog](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a). Each JSON identifies an anchor image, its item URL, a geometry revision, MGRS tile, EPSG code, tile origin in metres, 10 m pixel window and fixed berth polygons. Polygon vertices are integer pixel indices. Each zone is an analyst interpretation of a jetty face on a low-cloud 2022 reference. The aim is to test transfer to plausible harbor settings, including mixed-use facilities. These are neither official boundaries nor independently verified oil berths. Genoa revision 2 corrects an initial landward placement. The [review notes](../../references/network_notes.md) explain the reread and the treatment of ambiguous hull centers.

The table gives catalog search centers, not berth coordinates. Search a ±0.001° bounding box with collection `sentinel-2-l2a` and the 2023–24 UTC interval, separately by half-year or by quarter for Gothenburg. Retain the configured tile and unique item IDs, following pagination. The compact CSVs store only item ID, acquisition, creation, update and tile cloud cover. Replays use these saved catalog snapshots, since catalog revisions may change a fresh search. The pinned 2022 source IDs can be inspected on their native grids independently of the selection queries.

| Site | Search lat, lon | Tile | Zones | Candidates | Revision |
| --- | --- | --- | --- | --- | --- |
| [Trieste](trieste.json) | 45.6125, 13.77667 | 33TVL | 2 | 147 | 1 |
| [Gdansk](gdansk.json) | 54.408, 18.724 | 34UCF | 2 | 292 | 1 |
| [Bilbao](bilbao.json) | 43.374, -3.107 | 30TVP | 1 | 305 | 1 |
| [Sines](sines.json) | 37.948, -8.878 | 29SNC | 3 | 152 | 1 |
| [Wilhelmshaven](wilhelmshaven.json) | 53.545, 8.175 | 32UME | 2 | 304 | 1 |
| [Gothenburg](gothenburg.json) | 57.687, 11.807 | 33VUE | 1 | 306 | 1 |
| [Tarragona](tarragona.json) | 41.069, 1.193 | 31TCF | 1 | 301 | 1 |
| [Genoa](genoa.json) | 44.418, 8.805 | 32TMQ | 2 | 152 | 2 |
| [Huelva](huelva.json) | 37.156, -6.909 | 29SPB | 2 | 152 | 1 |
| [Ceyhan](ceyhan.json) | 36.864, 35.932 | 36SYF | 1 | 149 | 1 |
| [Augusta](augusta.json) | 37.177, 15.183 | 33SWB | 2 | 297 | 1 |
| [Fawley](fawley.json) | 50.823, -1.329 | 30UXB | 2 | 154 | 1 |

## Selection and inputs

1. Within each UTC month, reject a catalog timestamp at or after 00:00 UTC on the eighth day of the following month. Choose the minimum tile cloud percentage and break ties lexicographically by item ID. The reselected IDs must exactly match the pinned list. STAC metadata is a timing proxy. Historical asset release times cannot be inferred exactly.
2. [ports_data.py](../../oilwatch/ports_data.py) verifies site geometry, nonoverlap, item metadata and source hashes before detection. [checksums.json](checksums.json) stores native visual and classification pixel digests for the 288 selected windows. Each crop has its own coverage diagnostics. Keep missing cells separate from zero.
3. A site-month requires all its zones. The basket requires at least seven of fourteen sites. The fixed primary forecast uses the shape rule. A separate historical training simulation gates each classifier fit by date.
4. To add a site, supply a new slug with a matching `<slug>_catalog.csv` and configuration. Confirm the grid origin, new crop, reviewed source digests and geometry identity. Recreate or explicitly omit labels for the new site. The reviewed geometry fingerprint in [network_geometry.json](../../references/network_geometry.json) is SHA-256 over sorted-key JSON for slug, grid, window and berths. Update the fixed comparison roster, economic series mapping and report assumptions together for a new experiment. Do not reassign old references to a changed geometry.
