"""Supervised berth occupancy from RGB texture, with a fixed geographic split.

One example is a single berth polygon at one acquisition. Train only at the
Rotterdam development window. External labels enter scoring after fitting.
The score is an uncalibrated logistic output, with no estimate of ship type.
"""

from datetime import datetime, timezone

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.special import expit

from .detection import MIN_COVERAGE, polygon


TRAIN_WINDOW = (7160, 4020, 304, 240)
YEARS = (2023, 2024)
L2 = 1.0
THRESHOLD = 0.5
FEATURES = (
    "color_distance_mean", "color_distance_p90", "color_distance_p98",
    "chroma_residual_p90", "gradient_mean", "gradient_p95", "local_distance_p90",
)


def _features(rgb, mask):
    """Summarize color deviations and texture using only usable polygon pixels."""
    rows, cols = np.nonzero(mask)
    roi = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    pixels = rgb[roi].astype(float) / 255
    valid = mask[roi]
    residual = pixels - np.median(pixels[valid], axis=0)
    distance = np.abs(residual).max(axis=2)
    values = distance[valid]
    chroma = np.ptp(residual[valid], axis=1)
    # Exclude even a single invalid endpoint from horizontal and vertical edges.
    horizontal = valid[:, 1:] & valid[:, :-1]
    vertical = valid[1:] & valid[:-1]
    gradients = np.concatenate([
        np.abs(np.diff(pixels, axis=1)[horizontal]),
        np.abs(np.diff(pixels, axis=0)[vertical]),
    ]).max(axis=1)
    local = uniform_filter(distance * valid, size=3, mode="constant")
    return [
        float(values.mean()), *np.percentile(values, [90, 98]),
        np.percentile(chroma, 90), gradients.mean() if gradients.size else 0,
        np.percentile(gradients, 95) if gradients.size else 0, np.percentile(local[valid], 90),
    ]


def _fit(x, y):
    """Fit a scaler and penalized logistic regression exclusively on the supplied rows."""
    if len(np.unique(y)) != 2:
        raise ValueError("Training requires occupied and empty berth examples")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])

    def objective(weights):
        scores = design @ weights
        penalty = weights.copy()
        penalty[0] = 0  # Unpenalized intercept.
        loss = np.sum(np.logaddexp(0, scores) - y * scores) + L2 / 2 * (penalty @ penalty)
        gradient = design.T @ (expit(scores) - y) + L2 * penalty
        return loss, gradient

    result = minimize(
        objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-8},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Occupancy model fit failed: {result.message}")
    return {
        "mean": mean.tolist(), "scale": scale.tolist(), "coefficients": result.x[1:].tolist(),
        "intercept": float(result.x[0]), "iterations": int(result.nit),
    }


def _probability(model, x):
    standardized = (np.asarray(x) - model["mean"]) / model["scale"]
    return expit(standardized @ model["coefficients"] + model["intercept"])


def _metrics(y, prediction):
    y, prediction = np.asarray(y, dtype=int), np.asarray(prediction, dtype=int)
    tn, fp, fn, tp = np.bincount(2 * y + prediction, minlength=4).tolist()
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / len(y) if len(y) else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "balanced_accuracy": (recall + specificity) / 2 if None not in (recall, specificity) else None,
    }


def _year(scene):
    stamp = datetime.fromisoformat(scene["datetime"].replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Expected a timezone-aware acquisition time")
    stamp = stamp.astimezone(timezone.utc)
    if stamp.year not in YEARS or scene["id"].split("_")[2:3] != [stamp.strftime("%Y%m%d")]:
        raise ValueError(f"Expected a matching 2023–2024 scene ID and date: {scene['id']}")
    return stamp.year


def _examples(site, scenes):
    """Use the same coverage gate for both methods, independently of occupancy."""
    ids = [scene["id"] for scene in scenes]
    if len(set(ids)) != len(ids) or set(ids) != set(site["scenes"]):
        raise ValueError("Expected unique scene IDs matching the designated site roster")
    width, height = site["window"][2:]
    masks = {key: polygon(points, (height, width)) for key, points in site["berths"].items()}
    for scene in scenes:
        sid, year = scene["id"], _year(scene)
        if scene["rgb"].shape != (height, width, 3) or scene["valid"].shape != (height, width):
            raise ValueError(f"Unexpected crop shape for {sid}")
        for zone, area in masks.items():
            count = scene["zones"][zone]
            available = scene["valid"][area].mean() >= MIN_COVERAGE
            if available != (count is not None):
                raise ValueError(f"Coverage disagrees with baseline availability for {sid} {zone}")
            features = _features(scene["rgb"], area & scene["valid"]) if available else None
            yield sid, year, zone, features, int(count > 0) if available else None


def _binary(value):
    if value is None:
        return None
    if value not in (0, 1):
        raise ValueError("Occupancy labels must be 0, 1 or null")
    return int(value)


def _train(training):
    seen, rows = set(), []
    by_year = {
        str(year): {"total": 0, "unavailable": 0, "unlabeled": 0, "scored": 0, "occupied": 0}
        for year in YEARS
    }
    for site, scenes, occupancy in training:
        if tuple(site["window"]) != TRAIN_WINDOW or any(
            sid.split("_")[1:2] != ["31UET"] for sid in site["scenes"]
        ):
            raise ValueError("Training is restricted to the Rotterdam development window")
        if seen.intersection(site["scenes"]):
            raise ValueError("Duplicate Rotterdam training scene")
        seen.update(site["scenes"])
        for sid, zone in occupancy:
            if sid not in site["scenes"] or zone not in site["berths"]:
                raise ValueError("Unknown training scene or zone")
        for sid, year, zone, features, _ in _examples(site, scenes):
            label = _binary(occupancy.get((sid, zone)))
            counts = by_year[str(year)]
            counts["total"] += 1
            if features is None:
                counts["unavailable"] += 1
            elif label is None:
                counts["unlabeled"] += 1
            else:
                counts["scored"] += 1
                counts["occupied"] += label
                rows.append((sid, year, features, label))
    if {r[1] for r in rows} != set(YEARS):
        raise ValueError("Reviewed training examples required in both 2023 and 2024")
    ids, years, x, y = zip(*rows)
    x, y = np.asarray(x), np.asarray(y)
    early = np.asarray(years) == 2023
    # Refit both the scaler and weights before assessing transfer to the later year.
    validation = None
    if len(np.unique(y[early])) == 2:
        earlier_model = _fit(x[early], y[early])
        validation = _metrics(y[~early], _probability(earlier_model, x[~early]) >= THRESHOLD)
    model = _fit(x, y)
    return {
        **model, "model": "L2 logistic regression on RGB berth patches",
        "feature_names": list(FEATURES), "l2": L2, "threshold": THRESHOLD,
        "scene_ids": sorted(set(ids)), "years": list(YEARS), "by_year": by_year,
        "training_tile": "31UET", "training_window": list(TRAIN_WINDOW),
        "sample_count": len(y), "positive_count": int(y.sum()), "negative_count": int((y == 0).sum()),
        "in_sample": _metrics(y, _probability(model, x) >= THRESHOLD),
        "validation_2023_to_2024": validation,
        "scope": "Rotterdam primary AI occupancy reviews only. Uncalibrated berth scores. "
                 "No ship identity, cargo classification or learned bounding boxes.",
    }, seen


def _summary(rows):
    scored = [r for r in rows if r["status"] == "scored"]
    unavailable = [r for r in rows if r["status"] == "unavailable"]
    y = [r["label"] for r in scored]
    return {
        "total": len(rows), "scored": len(scored), "unavailable": len(unavailable),
        "unlabeled": len(rows) - len(scored) - len(unavailable),
        "labeled_unavailable": sum(r["label"] is not None for r in unavailable),
        "learned": _metrics(y, [r["occupied"] for r in scored]),
        "baseline": _metrics(y, [r["baseline"] for r in scored]),
    }


def compare(training, ports, labels):
    """Train at Rotterdam and compare on exactly the same labeled, usable external zones."""
    fit, training_ids = _train(training)
    all_rows, summaries, predictions = [], {}, {}
    identities = set()
    for site, scenes in ports:
        slug = site["slug"]
        if slug in predictions:
            raise ValueError(f"Repeated evaluation port: {slug}")
        tiles = {sid.split("_")[1] for sid in site["scenes"]}
        if len(tiles) != 1 or site.get("grid", {}).get("tile", next(iter(tiles))) not in tiles:
            raise ValueError("Expected a single matching tile per evaluation site")
        identity = (next(iter(tiles)), tuple(site["window"]))
        if identity in identities:
            raise ValueError("Duplicate external site under another alias")
        identities.add(identity)
        for sid, zones in labels.get(slug, {}).items():
            if sid not in site["scenes"] or not set(zones).issubset(site["berths"]):
                raise ValueError("Unknown external scene or zone")
        if training_ids.intersection(site["scenes"]) or any(
            sid.split("_")[1:2] == ["31UET"] and tuple(site["window"]) == TRAIN_WINDOW
            for sid in site["scenes"]
        ):
            raise ValueError("Rotterdam training imagery cannot enter the external comparison")
        rows, by_scene = [], {}
        for sid, _, zone, features, baseline in _examples(site, scenes):
            probability = float(_probability(fit, features)) if features is not None else None
            label = _binary(labels.get(slug, {}).get(sid, {}).get(zone))
            status = "unlabeled" if label is None else "scored"
            if features is None:
                status = "unavailable"
            row = {
                "status": status, "label": label, "baseline": baseline, "probability": probability,
                "occupied": int(probability >= THRESHOLD) if probability is not None else None,
            }
            by_scene.setdefault(sid, {})[zone] = row
            rows.append(row)
        predictions[slug] = by_scene
        summaries[slug] = _summary(rows)
        all_rows.extend(rows)
    if labels.keys() - predictions.keys():
        raise ValueError("Unknown external site")
    external = {sid for dates in predictions.values() for sid, zones in dates.items()
                if any(r["status"] == "scored" for r in zones.values())}
    classified = {slug: [r for zones in dates.values() for r in zones.values()]
                  for slug, dates in predictions.items()}
    overlap = {s.split("_")[2] for s in external} & {s.split("_")[2] for s in fit["scene_ids"]}
    return {
        "fit": fit, "ports": summaries, "overall": _summary(all_rows), "predictions": predictions,
        "training_calendar_overlap": sorted(overlap),
        "without_site": {
            slug: _summary([r for key, rows in classified.items() if slug != key for r in rows])
            for slug in classified
        },
    }
