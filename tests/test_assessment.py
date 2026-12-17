import json

import numpy as np
import pytest

from oilwatch.assessment import assess, berth_transitions, observations, tank_stability
from oilwatch.metrics import evaluate_changes
from oilwatch.pipeline import publish, source_hashes


def scene(day, west, outer):
    return {
        "id": str(day), "datetime": f"2025-06-{day:02d}T10:00:00Z",
        "zones": {"West": west, "Outer": outer},
        "vessel_count": None if None in (west, outer) else west + outer,
        "tank_count": 0, "detections": [],
        "valid": np.ones((32, 32), bool), "clipped": np.zeros((32, 32), bool),
    }


def test_mismatch_is_spatial_even_when_totals_match():
    before, after = scene(1, 1, 0), scene(2, 0, 1)
    for s, box in [(before, [2.5, 3.5, 12.5, 13.5]), (after, [16.5, 16.5, 26.5, 26.5])]:
        s["tank_count"] = 1
        s["detections"] = [{"kind": "tank", "box": box}]
    change = observations([before, after])[0]
    assert change["vessel_delta"] == 0
    assert change["occupancy_delta"] == {"West": -1, "Outer": 1}
    assert {e["kind"] for e in after["changes"]} == {"appeared", "disappeared"}
    assert change["tank_stability"]["matches"] == 0
    assert change["tank_stability"]["repeatability"] == 0
    before["clipped"][4, 4] = True
    after["valid"][20, 24] = False
    observations([before, after])
    assert after["changes"] == []
    assert all(m["suppressed"] for m in after["baseline_stability"]["unmatched"])
    before["tank_count"] = None
    assert tank_stability(before, after) is None


def test_berth_scoring_gates_both_dates_and_never_bridges_missing():
    scenes = [scene(1, 1, 0), scene(2, 0, 1), scene(3, 0, None), scene(4, 0, 1)]
    truth = {(str(i), zone): value for i, values in enumerate([(1,0),(0,1),(0,1),(1,0)],1)
             for zone, value in zip(("West","Outer"), values)}
    scores = berth_transitions(scenes, truth)
    assert scores["pair_count"] == 4 and scores["skipped_count"] == 2
    assert scores["correct"] == 3 and scores["changed_correct"] == 2
    assert [p["truth_delta"] for p in scores["pairs"][:2]] == [-1, 1]
    del truth["2", "West"]
    assert berth_transitions(scenes, truth)["pair_count"] == 2


def test_partial_hull_observations_cannot_become_totals(tmp_path):
    site = {"window": [0,0,32,32], "berths": {
        "West": [[1,1],[15,1],[15,15],[1,15]], "Outer": [[16,16],[30,16],[30,30],[16,30]]}}
    scenes = [scene(1,1,0),scene(2,1,None),scene(3,1,0)]
    box = [2,2,10,8]
    for s in scenes:
        s["detections"] = [{"kind":"vessel","zone":"West","box":box}]
    (tmp_path / "tanks.json").write_text(json.dumps({"window":site["window"], "footprints":[]}))
    (tmp_path / "tank_reviews.json").write_text(json.dumps({
        "1": {"status":"reviewed", "boxes":[[2.5,3.5,12.5,13.5]]},
    }))
    (tmp_path / "vessels.json").write_text(json.dumps({
        s["id"]: {"status":"reviewed","boxes":[box]} for s in scenes}))
    result = assess(scenes, site, tmp_path)
    assert result["boxes"]["vessel"]["tp"] == 2
    assert result["boxes"]["vessel"]["skipped"] == [{"scene":"2","status":"insufficient_quality"}]
    assert result["counts"]["vessel"]["pair_count"] == 0
    assert result["boxes"]["tank"]["scored_count"] == 1
    assert result["boxes"]["tank"]["fn"] == 1
    assert result["berths"]["pair_count"] == 2
    scenes[1]["vessel_count"] = 1
    with pytest.raises(ValueError, match="total"):
        assess(scenes, site, tmp_path)


@pytest.mark.parametrize("dates", [
    ["S2A_31UET_20240807_0_L2A", "S2B_31UET_20240623_0_L2A"],
    ["2025-02-01", "2025-01-02"],
    ["2025-01-01T04:00:00Z", "2025-01-01T06:00:00+02:00"],
])
def test_temporal_metrics_reject_unordered_or_equal_dates(dates):
    with pytest.raises(ValueError, match="increasing"):
        evaluate_changes([], [], dates, ["vessel"], reviews={})
    with pytest.raises(ValueError, match="increasing"):
        observations([scene(2,0,1),scene(1,1,0)])


def test_native_scl_checksum_and_alignment():
    rgb = np.full((4, 6, 3), 123, np.uint8)
    scl = np.full((4, 6), 4, np.uint8)
    hashes = source_hashes(rgb, scl)
    rgb[0, 0, 1] = 124
    assert hashes["visual"] != source_hashes(rgb, scl)["visual"]
    scl[0, 1] = 1
    with pytest.raises(ValueError, match="aligned"):
        source_hashes(rgb, scl)


def test_publication_removes_only_previous_generated_frames(tmp_path):
    out = tmp_path / "outputs"
    for i in range(2):
        stage = tmp_path / str(i)
        (stage / "frames").mkdir(parents=True)
        (stage / "frames" / f"{i}.png").write_bytes(b"new frame")
        publish(stage, out)
        if i == 0:
            (out / "frames" / "personal.png").write_bytes(b"mine")
    assert sorted(p.name for p in (out / "frames").iterdir()) == ["1.png", "personal.png"]
