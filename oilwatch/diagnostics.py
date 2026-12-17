"""Separate tank detection misses, center offsets and box-size limits."""

from collections import Counter, defaultdict
from math import hypot
from statistics import fmean

from .metrics import _ELIGIBLE, _statuses, match_boxes


def _center(box):
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2


def _best_square_iou(box):
    """Largest overlap with an axis-aligned 10-pixel square at any continuous center."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    intersection = min(10, width) * min(10, height)
    return intersection / (100 + width * height - intersection)


def tank_localization(scenes, truth, reviews):
    """Use the same quality-gated reviews and IoU 0.5 assignment as box scoring.

    Bias is predicted center minus reference center in pixels, positive right
    and down, for matched boxes only. Perfect-centering bounds include every
    eligible reference observation, including misses and repeated map IDs.
    """
    labels = defaultdict(list)
    for row in truth:
        if row["kind"] == "tank":
            labels[row["scene"], "tank"].append(row)
    statuses = _statuses([s["id"] for s in scenes], "tank", labels, reviews)
    per_scene = []
    mapped_ids = set()
    misses = Counter()
    offsets = []
    bounds = []
    for scene in scenes:
        sid = scene["id"]
        if statuses[sid] not in _ELIGIBLE:
            continue
        rows = labels[sid, "tank"]
        expected = [r["box"] for r in rows]
        predicted = [d["box"] for d in scene["detections"] if d["kind"] == "tank"]
        matches = match_boxes(expected, predicted, 0.5)
        paired_truth = {i for i, _, _ in matches}
        paired_predictions = {j for _, j, _ in matches}
        for i, j, _ in matches:
            x, y = _center(expected[i])
            px, py = _center(predicted[j])
            offsets.append((px - x, py - y))

        bounds.extend(_best_square_iou(box) for box in expected)
        mapped_ids.update(r["ref"] for r in rows if r.get("ref") is not None)
        # Dated labels can lack a map ID. Keep their misses visible in each frame.
        missed = [r.get("ref") for i, r in enumerate(rows) if i not in paired_truth]
        misses.update(str(ref) for ref in missed if ref is not None)
        per_scene.append({
            "scene": sid,
            "truth": len(expected),
            "predicted": len(predicted),
            "matched": len(matches),
            "missed_refs": missed,
            "unmatched_predictions": [
                box for j, box in enumerate(predicted) if j not in paired_predictions
            ],
        })

    return {
        "per_scene": per_scene,
        "distinct_mapped_ids": len(mapped_ids),
        "misses_by_ref": dict(misses),
        "matched_only": {
            "count": len(offsets),
            "bias_x_px": fmean(x for x, _ in offsets) if offsets else None,
            "bias_y_px": fmean(y for _, y in offsets) if offsets else None,
            "mean_center_error_px": fmean(hypot(x, y) for x, y in offsets) if offsets else None,
        },
        "perfect_center_10px": {
            "count": len(bounds),
            "mean_max_iou": fmean(bounds) if bounds else None,
            "min_max_iou": min(bounds, default=None),
            "max_max_iou": max(bounds, default=None),
            "attainable_at_075": sum(value >= 0.75 for value in bounds),
        },
    }
