"""Retrospective walk-forward transfer with the existing berth classifier.

The original geographic comparison fits one model to all Rotterdam dates.
Here each signal month gets its own fit with earlier Rotterdam labels only.
Previously computed transfer signals stay fixed as the macro fit expands.
External reviews and Rotterdam holdout images are never inputs.

Historical annotation timestamps do not exist. The calendar below simulates
a review service and cannot recreate a live feed. Cohort, architecture,
geometries, coverage rules and the shape comparator were chosen retrospectively.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean

import numpy as np

from . import forecast, learned
from .retrieval import stac_times


REVIEW_DAYS = 14
STAC_ITEMS = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/"

# Earth Search snapshot, 2026-12-17 UTC. Pairs are (datetime, created = updated).
# Original benchmark caches did not retain the latter fields. Reproduce by
# requesting STAC_ITEMS + scene ID and reading its properties. Pin the lookup
# here to leave the benchmark cache untouched and support offline replay.
CATALOG = {
    "S2B_31UET_20230403_0_L2A": ("2023-04-03T11:06:41.049000Z", "2023-04-03T18:21:07.171Z"),
    "S2B_31UET_20230430_0_L2A": ("2023-04-30T10:56:43.467000Z", "2023-04-30T18:47:58.423Z"),
    "S2B_31UET_20230513_0_L2A": ("2023-05-13T11:06:40.922000Z", "2023-05-13T17:02:01.591Z"),
    "S2A_31UET_20230518_0_L2A": ("2023-05-18T11:06:39.522000Z", "2026-08-18T17:54:55.343Z"),
    "S2B_31UET_20230609_0_L2A": ("2023-06-09T10:56:46.349000Z", "2023-06-09T17:38:52.994Z"),
    "S2A_31UET_20230624_0_L2A": ("2023-06-24T10:56:44.558000Z", "2023-06-24T21:40:36.840Z"),
    "S2A_31UET_20230707_0_L2A": ("2023-07-07T11:06:42.926000Z", "2023-07-07T20:08:37.003Z"),
    "S2A_31UET_20230717_0_L2A": ("2023-07-17T11:06:42.249000Z", "2023-07-20T00:06:20.904Z"),
    "S2B_31UET_20230808_0_L2A": ("2023-08-08T10:56:46.715000Z", "2023-08-08T19:12:55.997Z"),
    "S2B_31UET_20230821_0_L2A": ("2023-08-21T11:06:42.475000Z", "2023-08-21T21:09:54.210Z"),
    "S2A_31UET_20230905_0_L2A": ("2023-09-05T11:06:43.075000Z", "2026-08-17T21:23:45.796Z"),
    "S2B_31UET_20230927_0_L2A": ("2023-09-27T10:56:44.344000Z", "2023-09-27T18:02:57.355Z"),
    "S2A_31UET_20240429_0_L2A": ("2024-04-29T10:56:44.065000Z", "2024-04-29T17:24:14.621Z"),
    "S2A_31UET_20240519_0_L2A": ("2024-05-19T10:56:42.709000Z", "2024-05-19T20:32:45.858Z"),
    "S2B_31UET_20240623_0_L2A": ("2024-06-23T10:56:44.241000Z", "2024-06-29T05:53:18.712Z"),
    "S2A_31UET_20240728_0_L2A": ("2024-07-28T10:56:44.004000Z", "2024-07-28T20:02:07.163Z"),
    "S2B_31UET_20240805_0_L2A": ("2024-08-05T11:06:40.102000Z", "2024-08-05T16:19:12.467Z"),
    "S2A_31UET_20240807_0_L2A": ("2024-08-07T10:56:42.545000Z", "2024-08-07T18:51:06.080Z"),
    "S2B_31UET_20240812_0_L2A": ("2024-08-12T10:56:45.707000Z", "2024-08-12T15:59:42.917Z"),
    "S2B_31UET_20240921_0_L2A": ("2024-09-21T10:56:37.633000Z", "2024-09-23T14:42:33.242Z"),
    "S2B_31UET_20241004_0_L2A": ("2024-10-04T11:06:38.658000Z", "2024-10-04T14:58:44.470Z"),
}


def _iso(stamp):
    return stamp.isoformat().replace("+00:00", "Z")


def _start(month):
    return datetime.fromisoformat(month + "-01T00:00:00+00:00")


def _timing(scene):
    sid = scene["id"]
    if sid not in CATALOG:
        raise ValueError(f"Unknown Rotterdam development acquisition: {sid}")
    stamp, published = CATALOG[sid]
    observed, _, latest = stac_times({"datetime": stamp, "created": published, "updated": published})
    if forecast._utc(scene["datetime"]) != observed:
        raise ValueError(f"Acquisition time differs from the frozen catalogue for {sid}")
    if scene.get("created") or scene.get("updated"):
        _, _, local = stac_times(scene)
        latest = max(latest, local)
    month = stamp[:7]
    # The historical audit selected by half-month. For the curated development
    # cohort assume selection no earlier than the end of its acquisition month.
    end = _start(forecast._shift(month, 1))
    if observed.year == 2023 and observed.day <= 15:
        end = _start(month).replace(day=16)
    return {
        "observed": stamp,
        "catalogued": _iso(latest),
        "selection_closed": _iso(end),
        "earliest_signal_month": forecast._shift(month, 2),
    }


def _training(training):
    catalog, examples = {}, {}
    for site, scenes, labels in training:
        if tuple(site["window"]) != learned.TRAIN_WINDOW:
            raise ValueError("Expected Rotterdam training window")
        for scene in scenes:
            sid = scene["id"]
            if sid in catalog:
                raise ValueError("Duplicate Rotterdam training date")
            catalog[sid] = _timing(scene)
            examples[sid] = []
        for sid, _, zone, features, _ in learned._examples(site, scenes):
            if features is not None:
                examples[sid].append((features, labels, zone))
    return catalog, examples


def _models(catalog, examples, delay):
    ready = {}
    for sid, item in catalog.items():
        published = forecast._utc(item["catalogued"]) + timedelta(days=delay)
        close = forecast._utc(item["selection_closed"])
        ready[sid] = max(published, close) + timedelta(days=REVIEW_DAYS)

    fits = {}
    for month in forecast.MONTHS:
        freeze = _start(month)
        x, y, used = [], [], []
        for sid in sorted(catalog, key=lambda s: catalog[s]["observed"]):
            if catalog[sid]["earliest_signal_month"] > month or ready[sid] >= freeze:
                continue
            for features, labels, zone in examples[sid]:
                label = learned._binary(labels.get((sid, zone)))
                if label is not None:
                    x.append(features)
                    y.append(label)
                    used.append(sid)
        # No full-series scaler or coefficients enter this fit.
        model = learned._fit(np.asarray(x), np.asarray(y)) if len(set(y)) == 2 else None
        fits[month] = {
            "freeze": _iso(freeze), "scene_ids": list(dict.fromkeys(used)),
            "latest_review": _iso(max(ready[s] for s in used)) if used else None,
            "train_n": len(y), "positives": sum(y), "model_ready": model is not None,
            "model": model,
        }
    return fits


def _external(ports, rows):
    # The shape output supplies the paired comparator only. _examples derives
    # usable masks from imagery independently of the shape count.
    from .network import panel_rows

    index = {(r["port"], r["month"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate external port-month")
    expected = panel_rows(ports)
    if len(expected) != len(index) or any(index.get((r["port"], r["month"])) != r for r in expected):
        raise ValueError("Mismatched external imagery and panel rows")
    roster, patches, identities = [], {}, set()
    for site, scenes in ports:
        slug = site["slug"]
        tiles = {sid.split("_")[1] for sid in site["scenes"]}
        if len(tiles) != 1 or "31UET" in tiles:
            raise ValueError("Expected a single external tile outside Rotterdam")
        identity = (next(iter(tiles)), tuple(site["window"]))
        if slug in roster or identity in identities:
            raise ValueError("Duplicate external site")
        identities.add(identity)
        roster.append(slug)
        for sid, _, zone, features, _ in learned._examples(site, scenes):
            patches.setdefault((slug, sid), {})[zone] = features
    if not roster:
        raise ValueError("No external ports")
    return sorted(roster), index, patches


def _signals(index, patches, fits, delay):
    signals, shape, learned_rows = [], {}, {}
    for key, row in sorted(index.items()):
        slug, month = key
        origin = _start(forecast._shift(month, 1)) + timedelta(days=7)
        if forecast._utc(row["selection_cutoff"]) != origin:
            raise ValueError("Selection cutoff does not match forecast origin")
        reason = forecast._exclude(row, month, origin, delay)
        model = fits[month]["model"]
        if not reason and model is None:
            reason = "model_unavailable"
        probabilities, fraction = {}, None
        if reason is None:
            for zone, features in patches[slug, row["id"]].items():
                if features is None:
                    raise ValueError("Expected all berth patches for a complete scene")
                probabilities[zone] = float(learned._probability(model, features))
            fraction = fmean(p >= learned.THRESHOLD for p in probabilities.values())
        baseline = row["occupied_fraction"] if reason is None else None
        signals.append({
            "port": slug, "month": month, "id": row["id"], "observed": row["observed"],
            "available": row["available"], "origin": _iso(origin), "skip_reason": reason,
            "probabilities": probabilities, "learned_fraction": fraction, "shape_fraction": baseline,
        })
        # Restrict both the shape fit and score to the learned signal's support.
        shape[key] = {**row, "occupied_fraction": baseline}
        learned_rows[key] = {**row, "occupied_fraction": fraction}
    return signals, shape, learned_rows


def _paired_run(shape, learned_rows, roster, targets, delay, fits):
    """Rerun both expanding macro fits on the same current and past site-months."""
    minimum = (len(roster) + 1) // 2
    runs = {
        name: forecast._run(data, roster, minimum, targets, delay)
        for name, data in (("shape", shape), ("learned", learned_rows))
    }
    a, b = runs["learned"], runs["shape"]
    if a["coverage"] != b["coverage"]:
        raise ValueError("Unpaired training or evaluation support")
    predictions = []
    common = (
        "month", "origin", "target_month", "contributors", "latest_usable_at",
        "first_date", "last_date", "lead_days", "days_to_last", "closed",
        "train_n", "training_target_months", "actual", "mean", "zero",
    )
    for left, right in zip(a["predictions"], b["predictions"]):
        if any(left[k] != right[k] for k in common):
            raise ValueError("Mismatched forecast dates, inputs or training targets")
        row = {k: left[k] for k in common}
        for name, record in (("learned", left), ("shape", right)):
            row[name] = record["model"]
            row[name + "_fraction"] = record["occupied_fraction"]
            row[name + "_slope"] = record["slope"]
            row[name + "_intercept"] = record["intercept"]
        errors = {k: abs(row[k] - row["actual"]) for k in ("learned", "shape", "mean", "zero")}
        row["absolute_error"] = errors
        row["absolute_delta"] = {k: errors["learned"] - errors[k] for k in ("shape", "mean", "zero")}
        predictions.append(row)

    delta = [p["absolute_delta"]["shape"] for p in predictions]
    squared = [p["absolute_error"]["learned"] ** 2 - p["absolute_error"]["shape"] ** 2
               for p in predictions]
    paired = {
        **a["paired"],
        "shape": {
            "mae_delta": fmean(delta) if delta else None,
            "mse_delta": fmean(squared) if squared else None,
            "wins": sum(d < 0 for d in delta),
            "ties": sum(d == 0 for d in delta),
            "losses": sum(d > 0 for d in delta),
        },
    }
    metrics = {name: run["metrics"]["model"] for name, run in runs.items()}
    metrics.update({k: a["metrics"][k] for k in ("mean", "zero")})
    # Both input tables are masked before a fitted classifier exists. Name
    # these months separately so they cannot be mistaken for cloud losses.
    skipped = []
    for r in a["skipped"]:
        reason = r["reason"] if fits[r["month"]]["model_ready"] else "model_unavailable"
        skipped.append({"month": r["month"], "target_month": r["target_month"], "reason": reason})
    coverage = dict(a["coverage"])
    coverage["skip_counts"] = dict(Counter(s["reason"] for s in skipped))
    coverage["evaluation_skip_counts"] = dict(Counter(
        s["reason"] for s in skipped if s["target_month"] >= forecast.EVALUATION_START
    ))
    return {"coverage": coverage, "metrics": metrics, "paired": paired,
            "predictions": predictions, "skipped": skipped}


def replay(root, training, ports, rows):
    """Build the independent replay from Rotterdam and unlabelled transfer images."""
    catalog, examples = _training(training)
    roster, index, patches = _external(ports, rows)
    sources = {k: forecast._read_targets(Path(root), k) for k in ("eurusd", "brent")}
    result = {
        "protocol": {
            "roster": roster, "stac_items": STAC_ITEMS, "snapshot_utc": "2026-12-17",
            "review_days": REVIEW_DAYS, "features": list(learned.FEATURES),
            "l2": learned.L2, "threshold": learned.THRESHOLD,
            "training": (
                "Rotterdam 2023 audit and 2024 development only. Require both classes. "
                "Refit scaler and logistic model at the start of each signal month. "
                "Leave at least one full calendar month after the acquisition month. "
                "Assume review completion 14 days after the later of selection close "
                "and STAC availability. Require completion strictly before model freeze."
            ),
            "selection": "Audit half-month close in 2023. Assumed monthly selection close in 2024.",
            "delays": "Add 7 or 30 days to both training and transfer STAC timestamps.",
            "forecast": (
                "Use fixed historical signals in the existing expanding regressions. "
                "Both regressions use identical complete sites, training labels and scoring dates. "
                "Issue on day 8 of M+1, target M+2. Only price outcomes extend into 2025."
            ),
            "minimum_train": forecast.MIN_TRAIN, "ridge": forecast.RIDGE,
            "evaluation_start": forecast.EVALUATION_START,
            "paired": "Learned loss minus comparator loss. Negative favors the learned signal.",
            "limits": (
                "Retrospective AI annotations have no historical review dates. Timing is simulated. "
                "Roster, regions, shape detector and classifier design were developed with hindsight. "
                "STAC and reference series do not reproduce historical release vintages."
            ),
        },
        "training_catalog": catalog,
        "delay_vision": {},
        **{k: {"source": s, "delays": {}} for k, (s, _) in sources.items()},
    }
    for delay in (0, *forecast.DELAYS):
        fits = _models(catalog, examples, delay)
        signals, shape, learned_rows = _signals(index, patches, fits, delay)
        vision = {"fits": fits, "signals": signals}
        if delay:
            result["delay_vision"][str(delay)] = vision
        else:
            result.update(vision)
        for key, (_, targets) in sources.items():
            runs = {
                "delay_days": delay,
                "panel": _paired_run(shape, learned_rows, roster, targets, delay, fits),
                "ports": {
                    p: _paired_run(shape, learned_rows, [p], targets, delay, fits) for p in roster
                },
            }
            if delay:
                result[key]["delays"][str(delay)] = runs
            else:
                result[key].update(runs)
    return result
