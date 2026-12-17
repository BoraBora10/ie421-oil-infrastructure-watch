import json

import pytest

from oilwatch.metrics import evaluate, evaluate_changes, iou, match_boxes


BOX = [10, 0, 20, 10]


def record(scene, kind="vessel", box=BOX):
    return {"scene": scene, "kind": kind, "box": box}


def test_half_open_boxes_and_inclusive_iou_cutoff():
    half = [10, 0, 15, 10]
    assert iou(BOX, [20, 0, 25, 10]) == 0
    assert iou(half, BOX) == 0.5
    assert match_boxes([BOX], [half], 0.5) == [(0, 0, 0.5)]
    assert match_boxes([BOX], [half], 0.51) == []


@pytest.mark.parametrize("box", [[1, 1, 1, 2], [2, 0, 1, 1], [0, 0, 1], [0, 0, 1, float("nan")]])
def test_malformed_boxes_rejected_even_without_predictions(box):
    with pytest.raises(ValueError):
        match_boxes([box], [])


@pytest.mark.parametrize("threshold", [0, -0.5, 1.1, float("nan")])
def test_invalid_cutoff_rejected(threshold):
    with pytest.raises(ValueError):
        match_boxes([], [], threshold)


def test_maximum_cardinality_before_overlap():
    # The exact pair would leave the remaining boxes below the cutoff.
    matches = match_boxes([BOX, [14, 0, 24, 10]], [BOX, [6, 0, 16, 10]], 0.4)
    assert [(i, j) for i, j, _ in matches] == [(0, 1), (1, 0)]


def test_maximum_overlap_breaks_cardinality_ties():
    shifted = [11, 0, 21, 10]
    assert match_boxes([BOX, shifted], [shifted, BOX]) == [(0, 1, 1.0), (1, 0, 1.0)]


def test_duplicates_misses_and_empty_date():
    truth = [record("a"), record("b")]
    predictions = [record("a"), record("a"), record("b", box=[31, 0, 41, 10])]
    reviews = {("a", "vessel"): "reviewed", ("b", "vessel"): "reviewed", ("c", "vessel"): "empty"}
    result = evaluate(truth, predictions, ["a", "b", "c"], ["vessel"], reviews=reviews)["vessel"]
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 1)
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == 0.5
    assert result["f1"] == 0.4
    assert result["mean_iou"] == 1
    assert result["count_mae"] == pytest.approx(1 / 3)
    assert result["per_scene"][2] == {
        "scene": "c", "status": "empty", "truth": 0, "predicted": 0,
        "tp": 0, "fp": 0, "fn": 0, "mean_iou": None,
    }
    json.dumps(result, allow_nan=False)


def test_no_cross_class_or_cross_scene_matches_and_scope_filtering():
    truth = [record("a"), record("not_scored")]
    predictions = [record("a", "tank"), record("b"), record("not_scored")]
    reviews = {("a", "vessel"): "reviewed", ("b", "vessel"): "empty", ("a", "tank"): "empty"}
    scores = evaluate(truth, predictions, ["a", "b"], ["vessel", "tank"], reviews=reviews)
    vessels = scores["vessel"]
    assert (vessels["tp"], vessels["fp"], vessels["fn"]) == (0, 1, 1)
    assert vessels["mean_iou"] is None
    assert vessels["count_mae"] == 1
    assert scores["tank"]["precision"] == 0
    assert scores["tank"]["recall"] is None
    assert scores["tank"]["skipped"] == [{"scene": "b", "status": "unlabeled"}]


def test_undefined_ratios_on_missing_predictions_or_empty_class():
    reviews = {("a", "vessel"): "reviewed", ("a", "tank"): "empty"}
    scores = evaluate([record("a")], [], ["a"], ["vessel", "tank"], reviews=reviews)
    assert scores["vessel"]["precision"] is None
    assert scores["vessel"]["recall"] == scores["vessel"]["f1"] == 0
    for key in ["precision", "recall", "f1", "mean_iou"]:
        assert scores["tank"][key] is None
    assert scores["tank"]["count_mae"] == 0
    assert evaluate([], [], [], ["vessel"], reviews={})["vessel"]["count_mae"] is None


def test_only_explicit_empty_is_a_negative():
    scenes = ["empty", "cloudy", "unreviewed", "unlabeled", "missing"]
    reviews = {(scene, "vessel"): scene for scene in scenes[:-1]}
    truth = [record("cloudy"), record("unreviewed"), record("missing")]
    predictions = [record(scene) for scene in scenes]
    result = evaluate(truth, predictions, scenes, ["vessel"], reviews=reviews)["vessel"]
    assert (result["scored_count"], result["skipped_count"]) == (1, 4)
    assert [row["scene"] for row in result["per_scene"]] == ["empty"]
    assert [row["status"] for row in result["skipped"]] == [
        "cloudy", "unreviewed", "unlabeled", "unlabeled",
    ]
    assert (result["tp"], result["fp"], result["fn"]) == (0, 1, 0)
    assert result["count_mae"] == 1


def test_no_review_means_no_score_even_for_predictions():
    result = evaluate([], [record("a")], ["a"], ["vessel"], reviews={})["vessel"]
    assert result["scored_count"] == result["fp"] == 0
    assert result["precision"] is result["count_mae"] is None


@pytest.mark.parametrize("score", [evaluate, evaluate_changes])
@pytest.mark.parametrize("status, truth", [
    ("reviewed", []), ("empty", [record("a")]), ("typo", []),
])
def test_invalid_review_rejected(score, status, truth):
    with pytest.raises(ValueError):
        score(truth, [], ["a"], ["vessel"], reviews={("a", "vessel"): status})


def test_signed_count_changes_in_supplied_order():
    scenes = ["z", "a", "d", "c"]
    truth = [record("a"), record("d")]
    predictions = [record("a"), record("a"), record("d"), record("d"), record("c")]
    reviews = {(scene, "vessel"): "reviewed" if scene in ("a", "d") else "empty" for scene in scenes}
    dates = {s: f"2024-06-0{i}" for i, s in enumerate(scenes, 1)}
    changes = evaluate_changes(truth, predictions, scenes, ["vessel"], reviews=reviews, timestamps=dates)["vessel"]
    assert changes["pair_count"] == 3
    assert [(p["truth_delta"], p["predicted_delta"]) for p in changes["pairs"]] == [
        (1, 2), (0, 0), (-1, -1),
    ]
    assert changes["delta_accuracy"] == pytest.approx(2 / 3)
    assert changes["delta_mae"] == pytest.approx(1 / 3)
    assert changes["direction_accuracy"] == 1
    json.dumps(changes, allow_nan=False)


def test_changes_exclude_gaps_and_penalize_reversed_direction():
    scenes = ["a", "b", "c", "d", "e"]
    truth = [record("a"), record("e")]
    reviews = {
        ("a", "vessel"): "reviewed",
        ("b", "vessel"): "cloudy",
        ("d", "vessel"): "empty",
        ("e", "vessel"): "reviewed",
    }
    dates = {s: f"2024-06-0{i}" for i, s in enumerate(scenes, 1)}
    scores = evaluate_changes(truth, [record("d")], scenes, ["vessel", "tank"], reviews=reviews, timestamps=dates)
    result = scores["vessel"]
    assert (result["pair_count"], result["skipped_count"]) == (1, 3)
    assert result["skipped"][1]["after_status"] == "unlabeled"
    assert result["pairs"][0]["before"] == "d"
    assert result["direction_accuracy"] == result["delta_accuracy"] == 0
    assert result["delta_mae"] == 2
    assert scores["tank"]["pairs"] == []
    for key in ["delta_accuracy", "delta_mae", "direction_accuracy"]:
        assert scores["tank"][key] is None


def test_duplicate_scenes_cannot_form_change_pairs():
    with pytest.raises(ValueError):
        evaluate_changes([], [], ["a", "a"], ["vessel"], reviews={})


def test_empty_date_false_alarm_rate_counts_dates_and_requires_support():
    ids = ["occupied", "vacant", "quiet", "partial", "missing"]
    reviews = {("occupied", "vessel"): "reviewed", ("vacant", "vessel"): "empty",
               ("quiet", "vessel"): "empty", ("partial", "vessel"): "insufficient_quality"}
    predicted = [record("occupied"), record("vacant"), record("vacant"), record("partial")]
    result = evaluate([record("occupied")], predicted, ids, ["vessel"], reviews=reviews)["vessel"]
    assert result["positive_dates"] == 1
    assert result["empty_dates"] == 2
    assert result["empty_false_alarm_dates"] == 1
    assert result["empty_false_alarm_rate"] == 0.5
    limited = evaluate([record("occupied")], predicted, ["occupied", "partial"], ["vessel"],
                       reviews=reviews)["vessel"]
    assert limited["empty_dates"] == 0
    assert limited["empty_false_alarm_rate"] is None
