# Monthly tanker entries, January 2023 through December 2024

Sources: Kpler; UN Global Platform; IMF PortWatch ([portwatch.imf.org](https://portwatch.imf.org/)).

The [PortWatch FAQ](https://portwatch.imf.org/pages/faqs) recommends this credit for port activity estimates.
This extract sums the daily `portcalls_tanker` field in `Daily_Ports_Data` by port and month.
PortWatch derives counts from vessel
Automatic Identification System (AIS) signals. The IMF's
[daily port data](https://www.arcgis.com/home/item.html?id=83b1bbc7b3354c5fb1f40673bb8f852e)
define a call as entry into a port boundary, subject to a transit filter.
The data are freely available from PortWatch. Please preserve attribution
and review the [IMF data usage terms](https://www.imf.org/en/about/copyright-and-terms)
before reusing them. This extract is for noncommercial research.

## Geography and transformations

The [source manifest](source.json) contains the exact aggregate query,
response digest, compact file digest, retrieval date, and one-to-one site
mapping with the IMF [port directory](https://www.arcgis.com/home/item.html?id=acc668d199d1472abaaf2467133d4ca4).
Country, port name, and location determine the mapping. Fos and Fawley have
their own records separate from Marseille and Southampton. Göteborg and
Genova correspond to Gothenburg and Genoa. The Ceyhan area uses the Turkish
Botas record, port162, near 36.877° N, 35.919° E. The
[operator's Ceyhan guide, page 8](https://www.botas.gov.tr/uploads/dosyaYoneticisi/116251-port-regulations-and-information-ceyhan.pdf#page=8)
identifies Botaş and Ceyhan under the same harbour authority. The
directory also lists a separate gas terminal far away at 40.996° N,
27.962° E. A port-level geographic match does not establish that every
sampled berth is inside the PortWatch boundary.

The project requested server-side sums of daily `portcalls_tanker` by port,
year and month in UTC. Daily row counts and non-null counts matched the
calendar for all 336 groups. This check does not independently verify
each vessel signal or exclude revisions. The project divides each sum by
calendar days to compare mean daily entry rates across unequal month lengths.

Only one scene with complete site coverage per port and UTC month can enter
the comparison. Zero occupancy is valid. Missing data stay missing. The
project calculates Pearson correlation separately within each port with at
least three matched months and variation in both series. The median gives
each defined port one vote. Small samples and seasonal patterns limit
interpretation. A single berth snapshot can include other vessel types and
miss calls at other times or berths. This check cannot identify individual
ships, validate vessel labels, or measure oil throughput. The revised
historical data never enter the forecasting exercise.

## Reproduce the extract

The analysis uses the local CSV offline. To check the compact file against
the current service, run this optional comparison from the repository root.
It issues one bounded aggregate query, preserves the checked-in files and
reports raw response drift separately from changes in the monthly table.

```sh
python - <<'PY'
import calendar
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

folder = Path("data/activity")
source = json.loads((folder / "source.json").read_text(encoding="utf-8"))
lookup = {p["portid"]: k for k, p in source["ports"].items()}
with urlopen(source["url"], timeout=60) as response:
    raw = response.read()
print("Original response matches", hashlib.sha256(raw).hexdigest() == source["response_sha256"])
data = json.loads(raw)
assert not data.get("exceededTransferLimit")
records = {}
for feature in data["features"]:
    x = feature["attributes"]
    port = lookup[x["portid"]]
    month = f"{x['year']}-{x['month']:02d}"
    assert x["days"] == x["reported"] == calendar.monthrange(x["year"], x["month"])[1]
    assert (port, month) not in records
    assert int(x["tankers"]) == x["tankers"] >= 0
    records[port, month] = f"{port},{month},{x['reported']},{int(x['tankers'])}\n"
assert len(records) == source["port_months"]
csv = ("port,month,reported_days,tanker_calls\n" + "".join(sorted(records.values()))).encode("ascii")
assert hashlib.sha256(csv).hexdigest() == source["sha256"]
assert csv == (folder / source["file"]).read_bytes()
print("All monthly totals match")
PY
```
