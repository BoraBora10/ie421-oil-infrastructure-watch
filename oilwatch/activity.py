"""Compare berth snapshots with contemporaneous port-wide tanker entry rates.

This descriptive check is separate from forecasting. The revised PortWatch
extract is used only for same-month comparisons, regardless of publication
lag. One scene samples a small area at one instant. PortWatch estimates
entries over the whole month and a broader area using vessel signals. Neither
the geographic footprints nor the vessel populations are identical. These
data cannot confirm individual detections, vessel types or cargo quantities.
"""

from __future__ import annotations

import calendar
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import correlation, fmean, median


MONTHS = tuple(f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13))


def _snapshot(root):
    path = Path(root) / "data" / "activity"
    source = json.loads((path / "source.json").read_text(encoding="utf-8"))
    raw = (path / "tanker_calls.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("PortWatch snapshot checksum mismatch")
    calls = {}
    for r in csv.DictReader(raw.decode("ascii").splitlines()):
        key = r["port"], r["month"]
        days = int(r["reported_days"])
        total = int(r["tanker_calls"])
        if key in calls or key[0] not in source["ports"] or key[1] not in MONTHS:
            raise ValueError(f"Unexpected or duplicate PortWatch port-month: {key}")
        if days != calendar.monthrange(*map(int, key[1].split("-")))[1] or total < 0:
            raise ValueError(f"Incomplete or invalid PortWatch port-month: {key}")
        calls[key] = {"days": days, "tanker_calls": total, "daily_tanker_calls": total / days}
    if len(calls) != source["port_months"]:
        raise ValueError("PortWatch row count mismatch")
    return source, calls


def _same_month(observed, month):
    if not isinstance(observed, str):
        return False
    try:
        stamp = datetime.fromisoformat(observed.replace("Z", "+00:00"))
        return stamp.tzinfo is not None and stamp.astimezone(timezone.utc).strftime("%Y-%m") == month
    except (ValueError, OverflowError):
        return False


def _port_summary(port, index, calls):
    pairs, skipped = [], []
    for month in MONTHS:
        key = port, month
        row = index.get(key)
        occupancy = row.get("occupied_fraction") if row else None
        if key not in calls:
            reason = "missing_portwatch"
        elif row is None:
            reason = "missing_scene"
        elif occupancy is None:
            reason = "incomplete_site"
        elif not _same_month(row.get("observed"), month):
            reason = "missing_or_mismatched_observation_date"
        elif (isinstance(occupancy, bool) or not isinstance(occupancy, (int, float))
              or not 0 <= occupancy <= 1):
            reason = "invalid_occupied_fraction"
        else:
            pairs.append({
                "month": month, "observed": row["observed"],
                "occupied_fraction": occupancy, **calls[key],
            })
            continue
        skipped.append({"month": month, "reason": reason})

    x = [p["occupied_fraction"] for p in pairs]
    y = [p["daily_tanker_calls"] for p in pairs]
    reason = None
    if len(pairs) < 3:
        reason = "fewer_than_three_pairs"
    elif len(set(x)) == 1 or len(set(y)) == 1:
        reason = "constant_series"
    return {
        "matched_months": len(pairs),
        "pearson_r": correlation(x, y) if reason is None else None,
        "undefined_reason": reason,
        "mean_daily_tanker_calls": fmean(y) if pairs else None,
        "mean_occupied_fraction": fmean(x) if pairs else None,
        "pairs": pairs,
        "skipped": skipped,
    }


def summarize(rows, root) -> dict:
    """Use all supported 2023–24 site-months. Keep zero occupancy and skip gaps."""
    source, calls = _snapshot(root)
    index = {}
    for row in rows:
        key = row["port"], row["month"]
        if key in index or key[0] not in source["ports"] or key[1] not in MONTHS:
            raise ValueError(f"Unexpected or duplicate satellite port-month: {key}")
        index[key] = row
    ports = {p: _port_summary(p, index, calls) for p in source["ports"]}
    coefficients = [v["pearson_r"] for v in ports.values() if v["pearson_r"] is not None]
    return {
        "source": source,
        "method": (
            "Within each port, compare occupied fraction at one overpass with total tanker "
            "entries divided by days in the same UTC month. Report Pearson r with at least "
            "three pairs and variation in both variables. Equal weight per defined port in the median."
        ),
        "limitations": (
            "Port-wide monthly AIS activity and berth-level snapshots have different time spans, "
            "footprints and vessel populations. No vessel matching or forecast use. Selection, "
            "seasonality, missing scenes and retrospective revisions can affect the comparison."
        ),
        "total_months": len(ports) * len(MONTHS),
        "matched_months": sum(v["matched_months"] for v in ports.values()),
        "matched_ports": sum(bool(v["matched_months"]) for v in ports.values()),
        "estimable_ports": len(coefficients),
        "median_pearson_r": median(coefficients) if coefficients else None,
        "ports": ports,
    }
