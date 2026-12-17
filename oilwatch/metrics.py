"""Evaluate half-open [left, top, right, bottom] boxes in image pixels."""

from collections import defaultdict
from datetime import datetime, timezone
from itertools import pairwise
import re

import numpy as np
from scipy.optimize import linear_sum_assignment


def _boxes(values):
    if len(values) == 0:
        return np.empty((0, 4))
    boxes = np.asarray(values, dtype=float)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Expected four coordinates per box")
    if not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Boxes must be finite and have positive width and height")
    return boxes


def _overlaps(truth, predictions):
    a, b = _boxes(truth), _boxes(predictions)
    start = np.maximum(a[:, None, :2], b[None, :, :2])
    end = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(end - start, 0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return intersection / (area_a[:, None] + area_b[None, :] - intersection)


def iou(a, b):
    """Return the intersection over union of two boxes, from 0 to 1."""
    return float(_overlaps([a], [b])[0, 0])


def match_boxes(truth, predictions, threshold=0.5):
    """Return (truth index, prediction index, IoU) for each one-to-one match.

    Maximize the number of pairs at or above the cutoff, then their total IoU.
    """
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    overlaps = _overlaps(truth, predictions)
    # One extra match outweighs every possible gain in summed IoU.
    bonus = min(overlaps.shape) + 1
    eligible = overlaps >= threshold
    scores = np.where(eligible, bonus + overlaps, 0)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return [
        (int(i), int(j), float(overlaps[i, j]))
        for i, j in zip(rows, cols)
        if eligible[i, j]
    ]


def _group(records):
    by_scene = defaultdict(list)
    for record in records:
        by_scene[record["scene"], record["kind"]].append(record["box"])
    return by_scene


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


_ELIGIBLE = {"reviewed", "empty"}
_EXCLUDED = {"cloudy", "unreviewed", "unlabeled", "insufficient_quality"}


def _statuses(scenes, kind, labels, reviews):
    statuses = {}
    for scene in scenes:
        key = (scene, kind)
        status = reviews.get(key, "unlabeled")
        if status not in _ELIGIBLE and status not in _EXCLUDED:
            raise ValueError(f"Unknown review status for {key}: {status!r}")
        if status == "reviewed" and not labels[key]:
            raise ValueError(f"Reviewed {key} needs at least one box. Use 'empty' for zero.")
        if status == "empty" and labels[key]:
            raise ValueError(f"Empty {key} cannot have labeled boxes")
        statuses[scene] = status
    return statuses


def evaluate(truth, predictions, scene_ids, classes, threshold=0.5, *, reviews):
    """Score only explicitly reviewed positives and explicitly empty negatives.

    reviews maps (scene, kind) to a review status. Missing keys are unlabeled.
    Counts are pooled except for count MAE, which weights each scored scene
    equally. Undefined ratios are None.
    """
    labels, detections = _group(truth), _group(predictions)
    scenes = list(dict.fromkeys(scene_ids))
    results = {}
    for kind in classes:
        per_scene = []
        skipped = []
        total_iou = 0.0
        absolute_error = 0
        for scene, status in _statuses(scenes, kind, labels, reviews).items():
            if status not in _ELIGIBLE:
                skipped.append({"scene": scene, "status": status})
                continue
            expected = labels[scene, kind]
            observed = detections[scene, kind]
            matches = match_boxes(expected, observed, threshold)
            matched_iou = sum(score for _, _, score in matches)
            total_iou += matched_iou
            absolute_error += abs(len(observed) - len(expected))
            per_scene.append({
                "scene": scene,
                "status": status,
                "truth": len(expected),
                "predicted": len(observed),
                "tp": len(matches),
                "fp": len(observed) - len(matches),
                "fn": len(expected) - len(matches),
                "mean_iou": _ratio(matched_iou, len(matches)),
            })
        tp = sum(row["tp"] for row in per_scene)
        fp = sum(row["fp"] for row in per_scene)
        fn = sum(row["fn"] for row in per_scene)
        empty = [row for row in per_scene if row["status"] == "empty"]
        false_alarms = sum(row["predicted"] > 0 for row in empty)
        results[kind] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "mean_iou": _ratio(total_iou, tp),
            "count_mae": _ratio(absolute_error, len(per_scene)),
            "scored_count": len(per_scene),
            "skipped_count": len(skipped),
            "positive_dates": len(per_scene) - len(empty),
            "empty_dates": len(empty),
            "empty_false_alarm_dates": false_alarms,
            "empty_false_alarm_rate": _ratio(false_alarms, len(empty)),
            "per_scene": per_scene,
            "skipped": skipped,
        }
    return results


def _direction(delta):
    return (delta > 0) - (delta < 0)


def check_order(scene_ids, timestamps=None):
    """Reject duplicates and reversed dates, including mixed-platform STAC IDs."""
    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError("Change evaluation needs unique scene IDs in time order")
    if len(scene_ids) < 2:
        return
    dates = []
    for sid in scene_ids:
        if timestamps is not None:
            value = timestamps[sid]
        elif re.fullmatch(r"S2[ABC]_\d{2}[A-Z]{3}_\d{8}_\d+_L2A", sid):
            value = sid.split("_")[2]
        else:
            value = sid
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        dates.append(date if date.tzinfo else date.replace(tzinfo=timezone.utc))
    if any(a >= b for a, b in pairwise(dates)):
        raise ValueError("Observation times must be strictly increasing")


def evaluate_changes(truth, predictions, scene_ids, classes, *, reviews, timestamps=None):
    """Compare signed count deltas between adjacent scenes in the supplied order.

    Both endpoints need explicit review for the class. Skipped dates break the
    sequence. Counts alone cannot establish object identity, motion or damage.
    """
    labels, detections = _group(truth), _group(predictions)
    scenes = list(scene_ids)
    check_order(scenes, timestamps)
    results = {}
    for kind in classes:
        statuses = _statuses(scenes, kind, labels, reviews)
        pairs = []
        skipped = []
        for before, after in zip(scenes, scenes[1:]):
            if statuses[before] not in _ELIGIBLE or statuses[after] not in _ELIGIBLE:
                skipped.append({
                    "before": before,
                    "after": after,
                    "before_status": statuses[before],
                    "after_status": statuses[after],
                })
                continue
            truth_delta = len(labels[after, kind]) - len(labels[before, kind])
            predicted_delta = len(detections[after, kind]) - len(detections[before, kind])
            pairs.append({
                "before": before,
                "after": after,
                "truth_delta": truth_delta,
                "predicted_delta": predicted_delta,
                "absolute_error": abs(truth_delta - predicted_delta),
                "direction_correct": _direction(truth_delta) == _direction(predicted_delta),
            })
        n = len(pairs)
        results[kind] = {
            "pair_count": n,
            "skipped_count": len(skipped),
            "delta_accuracy": _ratio(sum(p["absolute_error"] == 0 for p in pairs), n),
            "delta_mae": _ratio(sum(p["absolute_error"] for p in pairs), n),
            "direction_accuracy": _ratio(sum(p["direction_correct"] for p in pairs), n),
            "pairs": pairs,
            "skipped": skipped,
        }
    return results
