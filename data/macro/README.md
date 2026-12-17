# ECB daily reference rates

The [European Central Bank](https://data.ecb.europa.eu/data/datasets/EXR/EXR.D.USD.EUR.SP00.A)
publishes series `EXR.D.USD.EUR.SP00.A` in **US dollars per euro**.
The [reference rate page](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html)
describes publication around 16:00 CET on working days excluding TARGET closing
days. The rates are informational. They do not represent executable quotes.

`eurusd.csv` retains all 594 published observations returned for January 2023
through April 2025. Only the date and rate columns were kept. Dates are in
ascending order and rates are displayed to four decimals. No calendar gaps
were filled. [The source manifest](source.json) records the exact ECB
[API](https://data.ecb.europa.eu/help/api/data) query, retrieval date and
SHA-256 digests for both the response and the compact file.

The project computes `ln(last / first)` from the published observations within
each target month. These derived changes and the forecasts are the project's
calculations. A positive change means the euro appreciated against the dollar
between those two dates. February 2025 is the final outcome used by the fixed
forecast calendar. The extra March and April observations never enter a fit
or score.

The snapshot is retrospective. It cannot verify the original release time or
exclude subsequent revisions. The simulation assumes a completed month's
daily rates were available by the start of the next month. Only labels from
completed months can enter a fit on day 8. The delay scenarios apply to the
satellite catalogue timestamps.

## Reproduce the snapshot

The backtest reads and verifies the checked-in file offline. To independently
compare today's ECB response with that file, run the following optional check
from the repository root. It reports raw response drift separately from changes
to the date and rate values and leaves local files untouched.

```sh
python - <<'PY'
import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

directory = Path("data/macro")
source = json.loads((directory / "source.json").read_text())
with urlopen(source["url"], timeout=45) as response:
    raw = response.read()
print("Original response matches", hashlib.sha256(raw).hexdigest() == source["raw_sha256"])
records = []
for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
    assert row["KEY"] == source["series"] and row["OBS_STATUS"] == "A"
    value = Decimal(row["OBS_VALUE"])
    assert value == Decimal(f"{value:.4f}")
    records.append(f"{row['TIME_PERIOD']},{value:.4f}\n")
assert len(records) == len({line[:10] for line in records}) == source["observations"]
data = ("date,usd_per_eur\n" + "".join(sorted(records))).encode("ascii")
assert hashlib.sha256(data).hexdigest() == source["sha256"]
assert data == (directory / source["file"]).read_bytes()
print("Daily dates and rates match")
PY
```

## Brent reference series

The [US Energy Information Administration](https://www.eia.gov/dnav/pet/hist/RBRTED.htm) publishes Europe Brent spot FOB in USD per barrel. [brent.csv](brent.csv) contains 588 published weekdays between January 2023 and April 2025. [brent.json](brent.json) records the source and digests. From the repository root, `python -m oilwatch.brent` reads the Monday–Friday history table and prints a candidate CSV. Compare its digest with the pinned series before using an update. There is no forward fill. The full history HTML changes as new weeks arrive.

A month enters training only 45 days after the boundary ending that month. This is a simulation assumption. Neither current source series supplies historical vintages. The forecast is a log change in indicative reference levels with no futures settlement, continuous contract, order routing or actual fill. The directional score uses fixed round-trip cost scenarios of 0, 10 or 50 bp per active month. The full analysis is in the [written report](../../REPORT.md).
