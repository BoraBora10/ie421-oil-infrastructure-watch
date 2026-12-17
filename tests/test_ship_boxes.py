"""Offline contract tests for the external SEN2MS benchmark."""

from hashlib import sha256

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from oilwatch import ship_boxes as ships


def test_split_requires_explicit_negative_and_consistent_counts():
    train = {
        "image_id": "a", "country": "DEN", "split": "train", "num_boxes": 1,
        "has_objects": True, "band_order": "B04,B03,B02,B08,B11",
    }
    test = dict(train, image_id="b", country="USA", split="val", num_boxes=0, has_objects=False)
    box = {
        "image_id": "a", "class_name": "vessel", "x_min": 10, "y_min": 20, "x_max": 30, "y_max": 40,
    }
    hashes = {"a": "train", "b": "test"}
    a, b, boxes = ships._split([train, test], [box], hashes)
    assert (a, b, boxes) == (["a"], ["b"], {"a": [[10, 20, 30, 40]], "b": []})
    with pytest.raises(ValueError, match="labels"):
        ships._split([train, test], [], hashes)
    with pytest.raises(ValueError, match="labels"):
        ships._split([train, dict(test, has_objects=None)], [box], hashes)
    with pytest.raises(ValueError, match="Incomplete"):
        ships._split([train, test], [box], {"a": "same", "b": "same"})


def test_offline_cache_never_uses_missing_or_altered_bytes(monkeypatch, tmp_path):
    monkeypatch.setattr(ships, "CACHE", tmp_path)
    digest = sha256(b"archive").hexdigest()
    with pytest.raises(FileNotFoundError):
        ships._fetch("images/missing.npy", digest, True)
    (tmp_path / "wrong.npy").write_bytes(b"other")
    with pytest.raises(ValueError, match="Corrupt"):
        ships._fetch("images/wrong.npy", digest, True)


def test_target_transform_and_decoding_are_inverse_for_rectangles():
    truth = {"a": [[8.0, 19.0, 26.0, 25.0]]}
    target = ships._targets(["a"], truth)
    rgb = torch.zeros((1, 3, 128, 128))
    for code in range(8):
        _, transformed = ships._augment(rgb, target, code)
        output = transformed[0].clone()
        output[0] = output[0] * 20 - 10
        decoded = ships._decode(output)
        assert len(decoded) == 1
        x1, y1, x2, y2 = truth["a"][0]
        if code & 1:
            x1, x2 = 128 - x2, 128 - x1
        if code & 2:
            y1, y2 = 128 - y2, 128 - y1
        expected = [y1, x1, y2, x2] if code & 4 else [x1, y1, x2, y2]
        assert decoded[0] == pytest.approx(expected)


def test_overlapping_scene_components_use_full_extent_and_all_bands():
    source = np.random.default_rng(421).integers(0, 256, (48, 56, 5), dtype=np.uint8)
    crops = {
        "z": source[7:39, 0:32], "a": source[0:32, 6:38], "b": source[3:35, 12:44],
        "spoof": source[3:35, 12:44].copy(), "flat": np.zeros((32, 32, 5)),
    }
    # Shared windows can propose a match, but a changed NIR/SWIR pixel rules it out.
    crops["spoof"][16, 16, 4] ^= 1
    pairs = ships._overlaps(list(crops), crops.__getitem__)
    assert pairs == {("z", "a"): 25 * 26, ("z", "b"): 28 * 20, ("a", "b"): 29 * 26}
    assert ships._components(crops, pairs) == ["a", "flat", "spoof"]
    assert ships._components(["z", "b", "a"], [("z", "b"), ("b", "a")]) == ["a"]


def test_no_false_links_for_constant_overlap_or_a_shared_small_fragment():
    source = np.zeros((32, 32, 5))
    source[16:, 16:] = np.random.default_rng(9).normal(size=(16, 16, 5))
    data = {"a": source, "b": np.zeros_like(source), "c": np.ones_like(source)}
    data["c"][16:24, 16:24] = data["a"][16:24, 16:24]
    assert ships._overlaps(list(data), data.__getitem__) == {}


def test_empty_and_duplicate_detections_are_scored():
    box = [8, 9, 19, 24]
    result = ships._summary(["a", "b"], {"a": [box], "b": []}, {"a": [box, box], "b": [box]})
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 0)
    assert result["empty_false_alarm_patches"] == result["count_mae"] == 1
    assert result["iou_075"]["precision"] == pytest.approx(1 / 3)


def test_shifted_annotation_consistency_ignores_nonshared_extent():
    a = [[10, 16, 16, 26], [0, 5, 5, 10]]
    b = [[0, 16, 6, 26]]
    assert ships._disagreements(a, b, 10, 0) == 0
    assert ships._disagreements(a, [], 10, 0) == 1
    assert ships._disagreements([], b, 10, 0) == 1


def test_thread_policy_is_explicit_and_scoped(monkeypatch):
    original = ships.torch.get_num_threads()
    monkeypatch.setattr(ships, "_run", lambda offline: {"fit": {}})
    assert ships.run(True)["fit"]["intra_op_threads"] == 5
    assert ships.run(True, 1)["fit"]["intra_op_threads"] == 1
    assert ships.torch.get_num_threads() == original
    with pytest.raises(ValueError):
        ships.run(True, 3)
