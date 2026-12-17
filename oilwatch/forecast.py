"""Retrospective Brent and EUR/USD forecasting exercise using monthly berth occupancy.

For a scene in calendar month M, issue at 00:00 UTC on day 8 of M+1. This
allows the full scene selection month to finish. Require the selected scene's
latest catalogue timestamp strictly before issue, even in the training data.
Predict the natural log change in Brent spot or ECB USD per EUR from the first to the last
published observation in M+2. Brent outcomes enter training 45 days after
month close. ECB fixes are assumed known by month close. Missing months never shorten either lag. The fixed
evaluation window is January 2024 through February 2025. Monthly outcomes
never overlap within a run. Later forecasts may use earlier closed outcomes
from that window, as in an expanding, walk-forward evaluation.

Use each port separately and one equal-weight average of all usable ports
when at least half the fixed roster is usable. These are correlated experiments
per target series. Never select a port by performance or pool its errors
with the panel's. Occupancy measures a single scene in each month.

This is a simulation using retrospective STAC and ECB data. The timestamps
cannot establish historical catalogue completeness, revisions or actual feed
latency. Results describe forecast errors, without causal or trading claims.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean


MONTHS = tuple(f"{year}-{m:02d}" for year in (2023, 2024) for m in range(1, 13))
EVALUATION_START = "2024-01"
DELAYS = (7, 30)
MIN_TRAIN = 6
RIDGE = 1.0
BASELINES = ("mean", "zero")


def _shift(month: str, n: int) -> str:
    year, m = map(int, month.split("-"))
    years, remainder = divmod(m - 1 + n, 12)
    return f"{year + years}-{remainder + 1:02d}"


def _read_targets(root: Path, series="eurusd") -> tuple[dict, dict]:
    folder = root / "data" / "macro"
    if series not in {"eurusd", "brent"}:
        raise ValueError("Unknown reference series")
    oil = series == "brent"
    manifest = "brent.json" if oil else "source.json"
    source = json.loads((folder / manifest).read_text(encoding="utf-8"))
    raw = (folder / (series + ".csv")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("Reference snapshot checksum mismatch")
    grouped = defaultdict(list)
    previous = ""
    for row in csv.DictReader(raw.decode("ascii").splitlines()):
        day = date.fromisoformat(row["date"]).isoformat()
        rate = float(row["usd_per_barrel" if oil else "usd_per_eur"])
        if day <= previous or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Expected unique, ordered dates and positive prices")
        grouped[day[:7]].append((day, rate))
        previous = day
    targets = {}
    for month, fixes in grouped.items():
        if len(fixes) < 2:
            continue
        start, first = fixes[0]
        end, last = fixes[-1]
        next_month = date.fromisoformat(_shift(month, 1) + "-01")
        # A retrospective assumption, not a claim about historical release dates.
        ready = next_month + timedelta(days=45 if oil else 0)
        targets[month] = {
            "first_date": start, "last_date": end, "first_rate": first, "last_rate": last,
            "fixes": len(fixes), "actual": math.log(last / first),
            "closed": ready.isoformat() + "T00:00:00Z",
        }
    return source, targets


def _utc(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return ts.astimezone(timezone.utc) if ts.tzinfo else None
    except (ValueError, OverflowError):
        return None


def _exclude(row, month: str, origin: datetime, delay_days: int) -> str | None:
    if row is None:
        return "missing_row"
    observed = _utc(row.get("observed"))
    available = _utc(row.get("available"))
    if observed is None:
        return "missing_or_invalid_observed"
    if observed.strftime("%Y-%m") != month:
        return "observed_month_mismatch"
    if available is None:
        return "missing_or_invalid_available"
    if available < observed:
        return "available_before_observation"
    if available >= origin:
        return "available_at_or_after_origin"
    if available >= origin - timedelta(days=delay_days):
        return "delayed_to_or_after_origin"
    x = row.get("occupied_fraction")
    if x is None:
        return "incomplete_site"
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1:
        return "invalid_occupied_fraction"
    return None


def _predict(train: list[dict], x: float) -> dict:
    """Minimize sum of squared errors + RIDGE * slope**2, intercept unpenalized."""
    xbar = fmean(t["occupied_fraction"] for t in train)
    ybar = fmean(t["actual"] for t in train)
    dx = [t["occupied_fraction"] - xbar for t in train]
    slope = sum(d * (t["actual"] - ybar) for d, t in zip(dx, train))
    slope /= RIDGE + sum(d * d for d in dx)
    return {
        "train_n": len(train),
        "training_target_months": [t["target_month"] for t in train],
        "slope": slope,
        "intercept": ybar - slope * xbar,
        "model": ybar + slope * (x - xbar),
        "mean": ybar,
        "zero": 0.0,
    }


def _losses(row: dict) -> dict:
    absolute = {k: abs(row[k] - row["actual"]) for k in ("model", *BASELINES)}
    squared = {k: value ** 2 for k, value in absolute.items()}
    return {
        "absolute_error": absolute,
        "squared_error": squared,
        "absolute_delta": {k: absolute["model"] - absolute[k] for k in BASELINES},
        "squared_delta": {k: squared["model"] - squared[k] for k in BASELINES},
    }


def _summarize(predictions: list[dict]) -> tuple[dict, dict]:
    metrics, paired = {}, {}
    for k in ("model", *BASELINES):
        mae = fmean(p["absolute_error"][k] for p in predictions) if predictions else None
        mse = fmean(p["squared_error"][k] for p in predictions) if predictions else None
        metrics[k] = {"mae": mae, "mse": mse, "rmse": math.sqrt(mse) if predictions else None}
    for k in BASELINES:
        diff = [p["absolute_delta"][k] for p in predictions]
        paired[k] = {
            "mae_delta": fmean(diff) if diff else None,
            "mse_delta": fmean(p["squared_delta"][k] for p in predictions) if diff else None,
            "wins": sum(d < 0 for d in diff),
            "ties": sum(d == 0 for d in diff),
            "losses": sum(d > 0 for d in diff),
        }
    return metrics, paired


def _run(index: dict, ports: list[str], minimum: int, targets: dict, delay_days: int) -> dict:
    history, predictions, skipped = [], [], []
    for month in MONTHS:
        selection_closed = datetime.fromisoformat(_shift(month, 1) + "-01T00:00:00+00:00")
        stamp = selection_closed + timedelta(days=7)
        origin = stamp.strftime("%Y-%m-%dT%H:%M:%SZ")
        target = _shift(month, 2)
        reasons = {p: _exclude(index.get((p, month)), month, stamp, delay_days) for p in ports}
        usable = [p for p in ports if reasons[p] is None]
        entry = {
            "month": month, "origin": origin, "target_month": target, "contributors": usable,
        }
        if len(usable) < minimum:
            reason = reasons[ports[0]] if len(ports) == 1 else "insufficient_panel"
            skipped.append({**entry, "reason": reason})
            continue
        x = fmean(index[p, month]["occupied_fraction"] for p in usable)
        entry["occupied_fraction"] = x
        latest = max(_utc(index[p, month]["available"]) for p in usable)
        usable_at = max(selection_closed, latest + timedelta(days=delay_days))
        entry["latest_usable_at"] = usable_at.isoformat().replace("+00:00", "Z")

        # Both timestamps are fixed-width UTC. Even the prior scene's label
        # is still open when there is no missing month between the scenes.
        train = [t for t in history if t["closed"] < origin]
        evaluate = target >= EVALUATION_START
        forecast = _predict(train, x) if evaluate and len(train) >= MIN_TRAIN else None
        if target not in targets:
            skipped.append({**entry, "reason": "missing_target"})
            continue
        record = {**entry, **targets[target]}
        history.append(record)
        if forecast is None:
            reason = "warm_up" if evaluate else "before_evaluation"
            skipped.append({**record, "train_n": len(train), "reason": reason})
            continue
        result = {**record, **forecast}
        result["lead_days"] = (date.fromisoformat(record["first_date"]) - stamp.date()).days
        result["days_to_last"] = (date.fromisoformat(record["last_date"]) - stamp.date()).days
        predictions.append({**result, **_losses(result)})

    metrics, paired = _summarize(predictions)
    return {
        "coverage": {
            "total_months": len(MONTHS),
            "minimum_sites": minimum,
            "eligible_months": len(history),
            "evaluation_months": sum(_shift(m, 2) >= EVALUATION_START for m in MONTHS),
            "eligible_evaluation_months": sum(t["target_month"] >= EVALUATION_START for t in history),
            "scored_months": len(predictions),
            "skip_counts": dict(Counter(s["reason"] for s in skipped)),
            "evaluation_skip_counts": dict(Counter(
                s["reason"] for s in skipped if s["target_month"] >= EVALUATION_START
            )),
        },
        "metrics": metrics,
        "paired": paired,
        "predictions": predictions,
        "skipped": skipped,
    }


def paper_scores(predictions, costs=(0, 10, 50)):
    """Directional log-change diagnostic. Fees apply once per nonflat month."""
    output = {}
    for name in ("model", "mean", "zero", "long"):
        positions = []
        for row in predictions:
            value = 1 if name == "long" else row[name]
            positions.append(int(value > 0) - int(value < 0))
        active = sum(abs(p) for p in positions)
        gross = sum(p * row["actual"] for p, row in zip(positions, predictions))
        output[name] = {
            "n": len(predictions), "active": active, "positions": positions,
            "net_mean_bp": {str(cost): (gross * 10000 - cost * active) / len(positions)
                            if positions else None for cost in costs},
        }
    return output


def run_backtest(rows, root, *, ports=None, series="eurusd") -> dict:
    """Run the fixed calendar offline and return a JSON-serializable audit.

    Each input row has port, month (YYYY-MM), observed, available (the later
    of STAC creation and update, or None), and occupied_fraction (0..1, None
    for incomplete coverage). Timestamps must include a UTC offset. Supply
    the fixed roster via ports if a site could be absent from the input. The
    default assumes every planned port is represented, even if never usable.
    """
    index = {}
    for row in rows:
        key = row["port"], row["month"]
        if key in index or key[1] not in MONTHS:
            raise ValueError(f"Duplicate or out-of-calendar port-month: {key}")
        index[key] = row
    represented = {p for p, _ in index}
    roster = sorted(represented if ports is None else ports)
    if not roster or len(set(roster)) != len(roster) or not represented.issubset(roster):
        raise ValueError("Provide unique planned ports covering all input rows")
    source, targets = _read_targets(Path(root), series)

    def scenario(days):
        panel = _run(index, roster, (len(roster) + 1) // 2, targets, days)
        # The shape heuristic was developed on images through October 2024.
        # This stricter time subset is descriptive and has very little support.
        def subset(cutoff):
            rows = [r for r in panel["predictions"] if r["origin"] >= cutoff]
            return {"first_allowed_issue": cutoff, "n": len(rows),
                    "issue_dates": [r["origin"] for r in rows], "metrics": _summarize(rows)[0]}
        return {
            "after_last_image_day": subset("2024-10-05T00:00:00Z"),
            "after_last_image_month": subset("2024-11-01T00:00:00Z"),
            "delay_days": days,
            "panel": panel, "paper": paper_scores(panel["predictions"]),
            "ports": {p: _run(index, [p], 1, targets, days) for p in roster},
        }

    return {
        "source": source,
        "protocol": {
            "scene_months": [MONTHS[0], MONTHS[-1]],
            "evaluation_target_months": [EVALUATION_START, _shift(MONTHS[-1], 2)],
            "roster": roster,
            "origin": "Day 8 of M+1 at 00:00 UTC. Latest catalogue timestamp must precede issue.",
            "delays": "Add 7 or 30 calendar days to STAC availability before eligibility checks in both training and evaluation.",
            "target": f"ln(last / first {series} reference observation in M+2)",
            "paper": "Sign of forecast times log change, flat between months. Subtract 0, 10 or 50 "
                     "bp per active round trip. Indicative scores only. No executable quotes or fills.",
            "horizon": "One non-overlapping calendar month per forecast. Lead days are measured to the first rate date.",
            "training": "Expand using only eligible targets whose entire month ended before issue.",
            "min_train": MIN_TRAIN,
            "model": "Intercept and one slope on occupied_fraction. Penalize only the slope.",
            "ridge": RIDGE,
            "panel": "Equal weight for each usable port if at least half the fixed roster is usable.",
            "baselines": "Same training labels for the mean. Zero change. Common scoring dates.",
            "paired": "Model loss minus baseline loss. Negative differences favor the model.",
            "scope": "Retrospective simulation. Historical STAC and price revisions and actual publication delays are unknown.",
            "target_availability": ("Assume availability 45 days after month close for Brent."
                                    if series == "brent" else "Assume ECB fixes available by month close."),
        },
        **scenario(0),
        "delays": {str(days): scenario(days) for days in DELAYS},
    }
