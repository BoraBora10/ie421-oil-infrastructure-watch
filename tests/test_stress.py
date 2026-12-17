import json

import numpy as np
import pytest

from oilwatch.stress import _score, run_stress


@pytest.fixture(scope="module")
def experiment():
    return run_stress()


@pytest.fixture(scope="module")
def cases(experiment):
    return {row["case"]: row for row in experiment["cases"]}


def test_stress_is_reproducible_and_accounts_for_every_event(experiment):
    assert experiment == run_stress()
    json.dumps(experiment, allow_nan=False)
    for row in experiment["cases"]:
        assert row["pairs"] == experiment["trials_per_case"]
        assert row["count_scored_pairs"] + row["abstained_pairs"] == row["pairs"]
        assert row["tp"] + row["fn"] == row["truth_events"]
        assert row["correct_count_delta_pairs"] <= row["count_scored_pairs"]
        assert row["exact_spatial_pairs"] + row["withheld_pairs"] <= row["count_scored_pairs"]


def test_wrong_direction_cannot_match_even_on_identical_geometry():
    box = [3, 3, 13, 13]
    before = {
        "tank_count": 0, "detections": [],
        "valid": np.ones((16, 16), dtype=bool),
        "clipped": np.zeros((16, 16), dtype=bool),
    }
    after = dict(before, tank_count=1, detections=[{"kind": "tank", "box": box}])
    counts = _score(before, after, [{"kind": "disappeared", "box": box}])
    assert (counts["tp"], counts["fp"], counts["fn"]) == (0, 1, 1)
    assert counts["exact_spatial_pairs"] == counts["correct_count_delta_pairs"] == 0


def test_clean_additions_removals_and_equal_count_exchange(cases):
    for name, changes in [("addition", 1), ("removal", 1), ("swap", 2)]:
        row = cases[name]
        assert row["truth_events"] == changes * row["pairs"]
        assert row["tp"] == row["truth_events"]
        assert row["precision"] == row["recall"] == 1
        assert row["exact_spatial_pairs"] == row["correct_count_delta_pairs"] == row["pairs"]
        assert row["false_alarm_pairs"] is None


def test_registration_and_contrast_can_break_spatial_agreement(cases):
    assert cases["stable"]["false_alarm_pairs"] == 0
    assert cases["stable"]["recall"] is None
    shifted = cases["shift_3px"]
    assert shifted["false_alarm_pairs"] > cases["shift_1px"]["false_alarm_pairs"]
    assert shifted["correct_count_delta_pairs"] > shifted["exact_spatial_pairs"]
    assert cases["lower_contrast"]["false_alarm_pairs"] > 0


def test_local_suppression_and_pair_abstention_are_distinct(cases):
    for key in ["masked_removal", "clipped_removal"]:
        row = cases[key]
        assert row["withheld_events"] == row["withheld_pairs"] == row["fn"] == row["pairs"]
        assert row["abstained_pairs"] == row["exact_spatial_pairs"] == 0
        assert row["precision"] is None
        assert row["recall"] == 0
    obscured = cases["obscured_removal"]
    assert obscured["abstained_pairs"] == obscured["pairs"] == obscured["fn"]
    assert obscured["withheld_events"] == obscured["count_scored_pairs"] == 0
