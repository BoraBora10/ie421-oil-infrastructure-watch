# Visual reference for 14 ports

One AI reader visually reviewed 56 Sentinel-2 L2A scenes, one per port for each of four fixed months. The 26 zones yielded 104 readings. Of these, 43 show a large hull, 51 show no qualifying hull, and 10 are uncertain. Keep the uncertain readings separate when scoring.

## How to read the labels

`network.json` uses the port slug, full scene ID and zone name as successive keys. Each value describes one zone at acquisition time.

- `1` means a distinct, elongated hull roughly 14 native pixels or longer has its apparent center inside the zone.
- `0` means the zone is visible and no such hull is present. Small craft, wakes, lines, fixed equipment and hulls centered outside the polygon do not count.
- `null` means visibility, length or center position prevents a confident decision.

The reader used the scene lists, crop windows and berth polygons in the 12 site files under `data/network/` and in `data/ports/fos.json` and `data/ports/le_havre.json`. Only the unmarked `rgb` arrays in the corresponding local `data/cache/{scene_id}_{x}_{y}_{w}_{h}.npz` files supplied image evidence. Nearest-neighbor enlargements, thin polygon outlines and a 14-pixel scale bar helped locate the zones and judge length. The reader also inspected plain RGB enlargements and compared other cached months where needed to distinguish fixed structures from hulls. Each label comes from the specified date. No detector output, masks, quality flags, forecasts or other labels informed the readings.

The initial Genoa polygons covered roofs and roads inland of the piers. After the geometry was corrected, the reader reviewed all four dates again using geometry version 2. Only these revised readings appear in the reference.

## Dates and visual checks

| Port | March 2023 | September 2023 | March 2024 | September 2024 | Observations |
| --- | --- | --- | --- | --- | --- |
| Augusta | 2023-03-13 | 2023-09-16 | 2024-03-19 | 2024-09-28 | A has a separate light hull beside the fixed pier in March 2023. The red hull farther along the other jetty in September 2023 lies outside B. |
| Bilbao | 2023-03-17 | 2023-09-30 | 2024-03-08 | 2024-09-14 | A dark hull is distinguishable beyond the two fixed projections in March 2023. Cloud obscures A in March 2024. |
| Ceyhan | 2023-03-31 | 2023-09-22 | 2024-03-30 | 2024-09-26 | A red hull is visible east of the narrow pier in September 2023. |
| Fawley | 2023-03-02 | 2023-09-23 | 2024-03-06 | 2024-09-17 | Cloud covers B in September 2023. In March 2024 a red hull crosses the northwest end of A with its center just inside. |
| Fos-sur-Mer | 2023-03-05 | 2023-09-09 | 2024-03-07 | 2024-09-15 | September 2023 has distinct hulls at West offshore and East. In March 2024 both western faces are occupied. |
| Gdańsk | 2023-03-03 | 2023-09-12 | 2024-03-07 | 2024-09-06 | In March 2023 the red hull below the lower pier lies outside A. Both pier faces remain visible through thin haze in September 2024. |
| Genoa | 2023-03-22 | 2023-09-08 | 2024-03-16 | 2024-09-27 | The east edge of A runs through the apparent hull center in September 2023 and March 2024. Haze obscures the outline in A in September 2024, while a long green hull remains visible in B. |
| Gothenburg | 2023-03-05 | 2023-09-04 | 2024-03-17 | 2024-09-05 | The green hull in March 2023 is on the opposite side of the jetty, outside A. The red hull in September 2023 is inside. |
| Huelva | 2023-03-02 | 2023-09-23 | 2024-03-01 | 2024-09-02 | The red hull at B in March 2023 is too close to the length cutoff to call. The short objects in both zones in September 2024 fall below the cutoff. |
| Le Havre | 2023-03-02 | 2023-09-15 | 2024-03-06 | 2024-09-19 | The red hull east of Diagonal in March 2023 lies outside the zone. The long white hull at Quay counts. |
| Sines | 2023-03-15 | 2023-09-01 | 2024-03-29 | 2024-09-10 | Cloud obscures all three zones in March 2024. The narrow pier and isolated points in C recur on clear dates. |
| Tarragona | 2023-03-03 | 2023-09-22 | 2024-03-12 | 2024-09-28 | Only the hull on the northeast face counts in March 2024. The green hull across the pier in September 2024 lies outside A. |
| Trieste | 2023-03-16 | 2023-09-27 | 2024-03-25 | 2024-09-21 | In September 2024 the green hull is inside A and the red one is outside. The separated short shapes at B do not form one long hull. |
| Wilhelmshaven | 2023-03-23 | 2023-09-09 | 2024-03-09 | 2024-09-20 | The March 2023 view is dark, but the pier and a hull alongside B are distinguishable. Bright haze obscures part of B in March 2024. The September 2024 hull extends past B with its center inside. |

## Limits

These are visual judgments by one AI reader without independent human or vessel-record verification. A few pixels can change the interpretation of short hulls or objects near a polygon edge. Shadow, thin cloud, alignment differences and features that merge with piers can also affect the readings. Four snapshots per port give limited seasonal coverage. The labels describe visible occupancy only and cannot establish vessel type, cargo, loading activity or the duration of a visit.
