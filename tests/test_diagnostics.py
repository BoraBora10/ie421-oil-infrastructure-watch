import json
from math import sqrt

import pytest

from oilwatch.diagnostics import tank_localization


BOX = [10, 10, 20, 20]
OTHER = [30, 30, 40, 40]


def scene(sid, *boxes):
    return {"id": sid, "detections": [{"kind": "tank", "box": box} for box in boxes]}


def test_only_reviewed_tank_dates_contribute_and_no_support_is_undefined():
    scenes = [scene(sid, BOX) for sid in ("cloud", "untested", "masked", "missing")]
    truth = [{"scene": s["id"], "kind": "tank", "box": BOX, "ref": 99} for s in scenes]
    reviews = {
        ("cloud", "tank"): "cloudy",
        ("untested", "tank"): "unreviewed",
        ("masked", "tank"): "insufficient_quality",
        ("missing", "vessel"): "reviewed",
    }
    report = tank_localization(scenes, truth, reviews)
    assert report["per_scene"] == []
    assert report["distinct_mapped_ids"] == 0
    assert report["misses_by_ref"] == {}
    assert report["matched_only"] == {
        "count": 0, "bias_x_px": None, "bias_y_px": None, "mean_center_error_px": None,
    }
    assert report["perfect_center_10px"] == {
        "count": 0, "mean_max_iou": None, "min_max_iou": None,
        "max_max_iou": None, "attainable_at_075": 0,
    }
    json.dumps(report, allow_nan=False)


def test_equal_counts_can_hide_misses_and_false_positives():
    observed = scene("a", OTHER)
    observed["detections"].append({"kind": "vessel", "box": BOX})
    truth = [{"scene": "a", "kind": "tank", "box": BOX},
             {"scene": "a", "kind": "vessel", "box": OTHER}]
    reviews = {("a", "tank"): "reviewed", ("b", "tank"): "empty"}
    report = tank_localization([observed, scene("b", BOX)], truth, reviews)
    assert report["per_scene"] == [
        {"scene": "a", "truth": 1, "predicted": 1, "matched": 0,
         "missed_refs": [None], "unmatched_predictions": [OTHER]},
        {"scene": "b", "truth": 0, "predicted": 1, "matched": 0,
         "missed_refs": [], "unmatched_predictions": [BOX]},
    ]
    assert report["misses_by_ref"] == {}
    assert report["matched_only"]["mean_center_error_px"] is None


def test_repeat_misses_and_signed_bias_use_matched_pairs_only():
    truth = [
        {"scene": sid, "kind": "tank", "box": box, "ref": ref}
        for sid in ("a", "b") for ref, box in [(1, BOX), (2, OTHER)]
    ]
    scenes = [scene("a", [11, 8, 21, 18]), scene("b", [9, 10, 19, 20])]
    report = tank_localization(scenes, truth, {("a", "tank"): "reviewed", ("b", "tank"): "reviewed"})
    assert report["distinct_mapped_ids"] == 2
    assert report["misses_by_ref"] == {"2": 2}
    assert report["perfect_center_10px"]["count"] == 4
    assert report["matched_only"] == {
        "count": 2, "bias_x_px": 0, "bias_y_px": -1,
        "mean_center_error_px": pytest.approx((sqrt(5) + 1) / 2),
    }
    json.dumps(report, allow_nan=False)


def test_perfect_center_bound_includes_unmatched_and_mixed_aspect_ratios():
    boxes = [[0, 0, 10, 10], [20, 0, 27.5, 10], [0, 30, 20, 50], [30, 30, 35, 50]]
    truth = [{"scene": "a", "kind": "tank", "box": box} for box in boxes]
    report = tank_localization([scene("a")], truth, {("a", "tank"): "reviewed"})
    cap = report["perfect_center_10px"]
    assert cap["count"] == 4
    assert cap["attainable_at_075"] == 2
    assert cap["max_max_iou"] == 1
    assert cap["min_max_iou"] == 0.25
    assert cap["mean_max_iou"] == pytest.approx((1 + 0.75 + 0.25 + 1 / 3) / 4)


def test_match_cutoff_is_inclusive_and_a_duplicate_stays_unmatched():
    truth = [{"scene": "a", "kind": "tank", "box": [10, 10, 15, 20], "ref": 42}]
    result = tank_localization([scene("a", BOX, BOX)], truth, {("a", "tank"): "reviewed"})
    assert result["per_scene"][0]["matched"] == 1
    assert result["per_scene"][0]["unmatched_predictions"] == [BOX]
    assert result["matched_only"]["bias_x_px"] == 2.5
    assert result["misses_by_ref"] == {}
