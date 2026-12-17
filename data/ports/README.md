# Two French terminal series

These files support an exploratory transfer of the Rotterdam detector. The areas cover particular pier faces and small tank groups. Counts apply only to the drawn areas.

| Port and local study area | Surveyed water zones | Complete vessel observations |
| --- | --- | ---: |
| [Le Havre](le_havre.json), outer harbor beside Port 2000 | Two faces north of the storage strip | 22 of 24 |
| [Fos-sur-Mer](fos.json), Cavaou | Three faces along the western oil jetty | 18 of 24 |

HAROPA describes the Le Havre oil terminal and distinguishes it from Antifer farther north. Marseille Fos identifies the Cavaou oil terminal and nearby gas facilities. The port authorities establish the industrial context. The zone outlines and names are local interpretations of the imagery. They have no official berth numbering. The Fos tank polygon samples a separate group of circular roofs north of the channel. The eastern LNG jetty lies outside the water zones. [HAROPA](https://www.haropaport.com/fr/antiferle-havre) · [Marseille Fos](https://www.marseille-port.fr/en/les-bassins)

## Selection and timing

Both JSON files record an MGRS tile, CRS, native upper-left corner, even 10 m crop, polygons, source queries and selected scene IDs. Polygon vertices are pixel indices measured right and down from the crop's upper-left corner. The `geometry_scenes` are four raw 2022 images per port, one low-cloud view per quarter, used to trace the pier faces before running the detector. Site choice was retrospective. Early 2023 area overviews were examined to locate the terminals. These polygons are fixed across all dates.

1. Query the public Earth Search Sentinel-2 L2A collection using the two annual URLs in each site file. Restrict to the named tile. The two CSV files retain the candidate metadata fields needed to replay selection locally. The source returned the complete annual results in a single page for each query. Check pagination if repeating the query.
2. Group by UTC acquisition month from January 2023 through December 2024. Require acquisition ≤ STAC creation ≤ last update, with both catalog timestamps strictly earlier than 00:00 UTC on day 8 of the next month. This leaves 275 of 303 candidates at Le Havre and 271 of 306 at Fos. The smallest eligible monthly pool contained nine items. Minimize whole-tile cloud percentage, breaking ties by ascending item ID. Each month has exactly one winner. The code checks those IDs against the site JSON.
3. Verify the selected metadata, both raster grids and the [input hashes](checksums.json). The SHA-256 values cover decoded row-major RGB bytes at 10 m and the original SCL cells at 20 m. A changed timestamp, checksum mismatch or missing cached crop in offline mode stops the replay. Never substitute a different day based on detections or local cloud.
4. Run the unchanged detector. A low-quality zone stays unobserved and withholds the complete vessel total. An observed zero means no candidate passed in that zone. The data preserve both outcomes.

Creation and update times were identical for all 48 selected items. Observed creation delays ranged from about 1.8 to 137.4 hours after acquisition. A monthly winner requires knowledge of the whole selection period. The issue cutoff handles this delay in the simulation. This retrospective catalog snapshot cannot prove what a user could access at the time. Removed or reprocessed products and revised metadata may affect the historical candidate pool.

## Limits visible on inspection

At Fos the detector sometimes boxes part of the fixed offshore jetty head. Examples include January 2023 and August 2024. A green hull-like object at the same location in November 2024 has no box. These are post-run visual checks, with no independent scoring labels. The polygons and predictions were kept fixed. Detector-positive fractions can reflect static structures, surface color, pier shadows and weather. They provide no validated measure of tanker traffic, throughput, cargo or changes in oil supply.

Contains modified Copernicus Sentinel data (2022–2024) for the geometry review and time series. [Archive and Earth Search access](https://registry.opendata.aws/sentinel-2-l2a-cogs/)
