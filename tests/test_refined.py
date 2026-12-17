"""Check the new benchmark using synthetic tensors and split metadata only."""

import json
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from oilwatch import refined


def test_component_partition_excludes_direct_and_indirect_leakage():
    pools = {
        "development": ["a", "b", "c"], "previous": ["seen"],
        "denmark": ["d1", "d2", "d3", "d4", "d5"],
        "usa": ["s1", "s2", "s3", "s4"],
    }
    pairs = [("a", "d1"), ("d1", "b"), ("d2", "d1"), ("seen", "s1"),
             ("s2", "s1"), ("s3", "d3"), ("d4", "d5")]
    split = refined._partition(pools, pairs)
    assert split["denmark"] == ["d4", "d5"]
    assert split["usa"] == ["s4"]
    assert set(split["fit"] + split["calibration"]) == {"a", "b", "c"}
    assert ("a" in split["fit"]) == ("b" in split["fit"])
    assert split == refined._partition(pools, reversed(pairs))


def test_gaussian_caps_large_targets_and_keeps_explicit_negatives():
    boxes = {"large": [[4, 4, 124, 124]], "empty": []}
    target = refined._targets(["large", "empty"], boxes)
    other = refined._targets(["large"], boxes, sigma_cap=float("inf"))
    assert target[0, 0].max() == 1
    assert 1 < target[0, 0].count_nonzero() < other[0, 0].count_nonzero()
    assert target[1].count_nonzero() == 0


def test_dense_regression_decodes_subcell_boxes_and_clips_edges():
    expected = [[0, 0.5, 3.5, 11], [77, 43, 98, 48.25]]
    output = refined._targets(["image"], {"image": expected})[0]
    output[0] = torch.logit(output[0].clamp(0.0001, 0.9999))
    decoded = sorted(box for _, box in refined._decode(output))
    assert len(decoded) == len(expected)
    for actual, box in zip(decoded, expected):
        assert actual == pytest.approx(box, abs=1e-5)


def test_calibration_keeps_negatives_and_prefers_higher_threshold_on_ties():
    box = [0, 0, 10, 12]
    ids = ["positive", "empty"]
    labels = {"positive": [box], "empty": [], "reserved": [[1, 1, 3, 3]]}
    proposed = {"positive": [(0.66, box)], "empty": [(0.41, box)]}
    result = refined._calibrate(ids, labels, proposed)
    assert result["threshold"] == 0.65
    assert result["sweep"][0]["f1"] == pytest.approx(2 / 3)
    assert result["at_050"]["tp"] == result["selected"]["tp"] == 1
    labels["reserved"] = []
    assert result == refined._calibrate(ids, labels, proposed)


def test_old_decoder_at_half_matches_original_box_geometry_and_suppression():
    output = torch.zeros((5, 32, 32))
    output[0].fill_(-10)
    output[0, 6, 9] = 0.1
    output[0, 20, 20] = -0.5
    output[0, 0, 31] = 3
    output[1:, 6, 9] = torch.tensor([-0.7, 0.43, -0.29, 0.16])
    scores = refined._decode(output, legacy=True)
    assert len(scores) == 3
    assert refined._filter({"a": scores}, 0.5)["a"] == refined.original._decode(output)


def test_models_fit_exactly_the_same_rows_and_freeze_independent_cutoffs(monkeypatch):
    split = {"fit": ["a"], "calibration": ["b", "c"], "denmark": ["d"], "usa": ["e"]}
    pools = {"development": ["a", "b", "c"], "denmark": ["d"], "usa": ["e"]}
    box = [10, 10, 25, 25]
    labels = {"a": [box], "b": [box], "c": [], "d": [], "e": []}
    calls = []

    def fit(ids, boxes):
        calls.append((ids, set(boxes)))
        return torch.nn.Linear(1, 1)

    def benchmark(ids, boxes, pairs, offsets, old, new, old_threshold, new_threshold):
        assert len(calls) == 2
        assert (old_threshold, new_threshold) == (0.35, 0.65)
        return ids

    monkeypatch.setattr(refined, "_data", lambda offline: (pools, split, labels, {}, {}))
    monkeypatch.setattr(refined, "_fit", fit)
    monkeypatch.setattr(refined.original, "_fit", lambda ids, boxes: (fit(ids, boxes), 1))
    monkeypatch.setattr(refined, "_infer", lambda model, ids: {"b": [(0.66, box)], "c": []})
    monkeypatch.setattr(refined, "_infer_original", lambda model, ids: {"b": [(0.36, box)], "c": []})
    monkeypatch.setattr(refined, "_benchmark", benchmark)
    result = refined._run(True)
    assert calls == [(["a"], {"a"}), (["a"], {"a"})]
    assert result["calibration"]["ids"] == result["original_calibration"]["ids"] == ["b", "c"]
    assert result["original_calibration"]["at_050"]["fn"] == 1
    assert result["original_calibration"]["selected"]["tp"] == 1


@pytest.mark.parametrize("ablation, name", [(False, "metrics.json"), (True, "uncapped_development.json")])
def test_cli_save_replaces_only_its_designated_report(monkeypatch, tmp_path, ablation, name):
    monkeypatch.setattr(refined.original, "ROOT", tmp_path)
    monkeypatch.setattr(refined, "run", lambda **kwargs: kwargs)
    args = ["oilwatch.refined", "--offline", "--save"]
    if ablation:
        args.append("--uncapped-development")
    monkeypatch.setattr(sys, "argv", args)
    path = tmp_path / "outputs/refined" / name
    path.parent.mkdir(parents=True)
    path.write_text("old report")
    refined.main()
    assert json.loads(path.read_text()) == {"offline": True, "uncapped_development": ablation}
    assert list(path.parent.iterdir()) == [path]


def test_translation_uses_median_fill_and_no_wrapping():
    from oilwatch.translation import translate
    data = torch.arange(4.).reshape(1, 1, 1, 4)
    assert translate(data, 1).flatten().tolist() == [1, 0, 1, 2]
    assert translate(data, -1).flatten().tolist() == [1, 2, 3, 1]
    assert data.flatten().tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        translate(data, 4)


def test_reference_groups_assign_once_before_slicing():
    # The same prediction overlaps both boxes at IoU >= 0.50, on opposite
    # sides of both cutoffs. Re-matching within slices would double count it.
    small = [77, 61, 83, 67]
    large = [77, 60, 85, 68]
    truth = {"a": [small, large], "b": [large], "empty": []}
    emitted = {"a": [small], "b": [large], "empty": [large]}
    groups = refined._reference_groups(list(truth), truth, emitted)
    assert groups["short_le_6"] == groups["centered"] == {"matched": 1, "references": 1}
    assert groups["short_gt_6"] == groups["off_center"] == {"matched": 1, "references": 2}
    assert groups["single"] == {"matched": 1, "references": 1}
    assert groups["multiple"] == {"matched": 1, "references": 2}
    assert all(set(row) == {"matched", "references"} for row in groups.values())
