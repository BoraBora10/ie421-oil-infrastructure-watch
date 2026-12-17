"""Synthetic image tests for the occupancy model. No downloaded scenes needed."""

import json

import numpy as np
import pytest

from oilwatch.learned import TRAIN_WINDOW, _features, compare


def rectangle(y):
    return [[5, y], [34, y], [34, y + 11], [5, y + 11]]


def acquisition(sid, window, zones):
    width, height = window[2:]
    date = sid.split("_")[2]
    return {
        "id": sid, "datetime": f"{date[:4]}-{date[4:6]}-{date[6:]}T10:00:00Z",
        "rgb": np.full((height, width, 3), 40, np.uint8),
        "valid": np.ones((height, width), bool), "zones": zones,
    }


@pytest.fixture
def training():
    groups = []
    for year in (2023, 2024):
        sid = f"S2A_31UET_{year}0401_0_L2A"
        site = {"window": list(TRAIN_WINDOW), "scenes": [sid],
                "berths": {"A": rectangle(5), "B": rectangle(25)}}
        scene = acquisition(sid, TRAIN_WINDOW, {"A": 0, "B": 0})
        scene["rgb"][8:13, 9:30] = [230, 75, 80]
        groups.append((site, [scene], {(sid, "A"): 1, (sid, "B"): 0}))
    return groups


@pytest.fixture
def port():
    sid = "S2B_18TXL_20240910_0_L2A"
    site = {
        "slug": "external", "window": [0, 0, 40, 80], "scenes": [sid],
        "berths": {name: rectangle(i * 20 + 5) for i, name in enumerate("WXYZ")},
    }
    scene = acquisition(sid, site["window"], {"W": 0, "X": 1, "Y": 0, "Z": None})
    scene["rgb"][8:13, 9:30] = [230, 75, 80]
    scene["valid"][65:77] = False
    return site, [scene]


def test_paired_scoring_sparse_labels_and_unavailable_regions(training, port):
    sid = port[1][0]["id"]
    labels = {"external": {sid: {"W": 1, "X": 0, "Y": None, "Z": 1}}}
    report = compare(training, [port], labels)
    summary = report["overall"]
    assert summary == report["ports"]["external"]
    assert (summary["total"], summary["scored"]) == (4, 2)
    assert (summary["unavailable"], summary["unlabeled"]) == (1, 1)
    assert summary["labeled_unavailable"] == 1
    assert summary["learned"]["tp"] == summary["learned"]["tn"] == 1
    assert summary["baseline"]["fp"] == summary["baseline"]["fn"] == 1
    predictions = report["predictions"]["external"][sid]
    assert predictions["Y"]["status"] == "unlabeled" and predictions["Y"]["probability"] is not None
    assert predictions["Z"]["probability"] is predictions["Z"]["occupied"] is None
    assert report["fit"]["sample_count"] == 4
    assert report["fit"]["validation_2023_to_2024"]["accuracy"] == 1
    json.dumps(report, allow_nan=False)


def test_labels_and_detector_outputs_cannot_influence_fitted_features(training, port):
    scene = port[1][0]
    sid = scene["id"]
    initial = compare(training, [port], {})
    training[0][1][0]["zones"].update(A=1, B=5)
    scene["zones"]["W"] = 1
    changed = compare(training, [port], {"external": {sid: {"W": 0}}})
    assert initial["fit"] == changed["fit"]
    row = initial["predictions"]["external"][sid]["W"]
    assert row["probability"] == changed["predictions"]["external"][sid]["W"]["probability"]
    assert initial["overall"]["learned"]["accuracy"] is None
    assert initial["overall"]["scored"] == 0
    assert initial["overall"]["unlabeled"] == 3
    assert changed["overall"]["learned"]["balanced_accuracy"] is None
    scene["rgb"][:] = 42
    revised = compare(training, [port], {})
    assert revised["fit"] == initial["fit"]
    assert revised["predictions"]["external"][sid]["W"]["occupied"] == 0


def test_feature_extraction_ignores_invalid_and_exterior_pixels():
    rgb = np.full((32, 32, 3), 40, np.uint8)
    mask = np.zeros((32, 32), bool)
    mask[5:20, 8:28] = True
    mask[10:13, 15:20] = False
    original = _features(rgb, mask)
    rgb[~mask] = [255, 0, 100]
    assert _features(rgb, mask) == original


def test_rejects_training_leakage_mislabeled_dates_and_duplicate_rows(training, port):
    with pytest.raises(ValueError, match="Duplicate"):
        compare([*training, training[0]], [], {})
    with pytest.raises(ValueError, match="Repeated"):
        compare(training, [port, port], {})
    source_site, source_scenes, _ = training[0]
    with pytest.raises(ValueError, match="external comparison"):
        compare(training, [(dict(source_site, slug="copy"), source_scenes)], {})
    port[1][0]["datetime"] = "2024-04-04T10:00:00Z"
    with pytest.raises(ValueError, match="scene ID"):
        compare(training, [port], {})
    training[0][1][0]["datetime"] = "2025-04-01T10:00:00Z"
    with pytest.raises(ValueError, match="2023"):
        compare(training, [], {})


def test_unreviewed_training_examples_never_become_empty_labels(training):
    training[0][2].pop((training[0][1][0]["id"], "B"))
    fit = compare(training, [], {})["fit"]
    assert fit["sample_count"] == 3 and fit["negative_count"] == 1
    assert fit["by_year"]["2023"]["unlabeled"] == 1
    assert fit["validation_2023_to_2024"] is None
    training[1][2].pop((training[1][1][0]["id"], "B"))
    with pytest.raises(ValueError, match="occupied and empty"):
        compare(training, [], {})


def test_rejects_bad_coverage_label_and_site(training, port):
    site, scenes = port
    sid = scenes[0]["id"]
    with pytest.raises(ValueError, match="0, 1"):
        compare(training, [port], {"external": {sid: {"X": -1}}})
    scenes[0]["zones"]["Z"] = 1
    with pytest.raises(ValueError, match="Coverage"):
        compare(training, [port], {})
    training[0][0]["window"] = site["window"]
    with pytest.raises(ValueError, match="Rotterdam"):
        compare(training, [], {})


def test_alias_and_unmatched_labels_fail_closed(training, port):
    site, scenes = port
    with pytest.raises(ValueError, match="Duplicate external"):
        compare(training, [port, (dict(site, slug="alias"), scenes)], {})
    for labels in ({"external": {scenes[0]["id"]: {"typo": 1}}},
                   {"external": {"wrong_scene": {"X": 0}}}, {"wrong_site": {}}):
        with pytest.raises(ValueError, match="Unknown external"):
            compare(training, [port], labels)
    training[0][2][training[0][1][0]["id"], "typo"] = 1
    with pytest.raises(ValueError, match="Unknown training"):
        compare(training, [port], {})
