"""Replay the real inputs offline once the public crop cache has been populated."""

import csv
import json
from unittest.mock import patch

import pytest
from PIL import Image

from oilwatch import pipeline
from oilwatch.metrics import iou


def test_mismatched_source_is_rejected(monkeypatch):
    import numpy as np
    rgb = np.zeros((4, 4, 3), np.uint8)
    scl = np.zeros((4, 4), np.uint8)
    monkeypatch.setattr(pipeline, "fetch_scene", lambda *args, **kwargs: (rgb, scl, {}))
    with pytest.raises(ValueError, match="Unexpected source pixels"):
        pipeline.load_scene("id", {"window": [0,0,4,4]}, {"id": {}}, offline=True)


def test_frozen_real_sequence_offline(tmp_path, monkeypatch):
    original = pipeline.ROOT
    checks = json.loads((original / "data/checksums.json").read_text())
    checks.update(json.loads((original / "data/audit_checksums.json").read_text()))
    if any(not list(pipeline.CACHE.glob(sid + "_7160_4020_304_240.npz")) for sid in checks):
        pytest.skip("Run python -m oilwatch once to populate the public data cache")
    for folder in ("data", "references"):
        (tmp_path / folder).symlink_to(original / folder, target_is_directory=True)
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    with patch("requests.Session.request", side_effect=AssertionError("unexpected network call")):
        pipeline.run(offline=True)
    out = tmp_path / "outputs"
    html = (out / "report.html").read_text()
    payload = json.loads(html.split('id="payload">', 1)[1].split("</script>", 1)[0])
    for group in payload["series"]:
        folder = out / group["folder"]
        obs = json.loads((folder / "observations.json").read_text())
        with (folder / "timeline.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(obs) == len(rows) == len(group["scenes"])
        assert group["metrics"] == json.loads((folder / "metrics.json").read_text())
        assert group["transitions"] == json.loads((folder / "transitions.json").read_text())
        for s, row, view in zip(obs, rows, group["scenes"], strict=True):
            assert s["id"] == row["id"] == view["id"]
            assert view["boxes"] == s["detections"]
            assert s["sha256"] == checks[s["id"]]
            assert s["zones"] == view["zones"]
            assert row["vessel"] == ("" if s["vessel_count"] is None else str(s["vessel_count"]))
            assert row["tank"] == ("" if s["tank_count"] is None else str(s["tank_count"]))
            with Image.open(folder / "frames" / (s["id"] + ".png")) as im:
                assert im.info["OilWatchScene"] == s["id"]
                im.verify()
    study, holdout, historical = payload["series"]
    assert historical["metrics"]["snapshot_match"] == {"site": True, "detector": True}
    assert payload["stress"] == json.loads((out / "stress.json").read_text())
    availability = json.loads((out / "availability.json").read_text())
    assert availability["support"]["strict"] == 0
    assert availability["support"]["clipped"] == 309
    assert availability["adjacent"]["suppressed"] == 3
    aug7 = next(s for s in study["scenes"] if "20240807" in s["id"])
    inventory = json.loads((original / "references/tanks.json").read_text())
    ref = next(r["box"] for r in inventory["footprints"] if r["ref"] == 20)
    assert max(iou(ref, d["box"]) for d in aug7["boxes"] if d["kind"] == "tank") == pytest.approx(0.5898305363)
    constant = [t for t in study["transitions"] if t["vessel_delta"] == 0
                and any(t["occupancy_delta"].values())]
    assert [t["occupancy_delta"] for t in constant] == [
        {"West": 0, "Inner": -1, "Outer": 1}, {"West": -1, "Inner": 0, "Outer": 1}]
    assert [group["years"] for group in payload["series"]] == ["2024", "2025–2026", "2023"]
    assert "Contains modified Copernicus Sentinel data (2023–2026)" in html
    assert [s["id"] for s in holdout["scenes"]] == json.loads((original / "data/holdout.json").read_text())
    added = [s for s in holdout["scenes"] if s["time"] >= "2025-10-01"]
    assert len(added) == 15
    assert sum(s["zones"]["Outer"] is None for s in added) == 7
    assert sum(s["zones"]["Outer"] is None for s in holdout["scenes"]) == 10
    assert holdout["metrics"]["boxes"]["vessel"]["scored_count"] == 8
    assert holdout["metrics"]["counts"]["vessel"]["pair_count"] == 3
    assert holdout["metrics"]["berths"]["pair_count"] == 23
    assert holdout["metrics"]["structural_event_recall"] is None
    assert holdout["metrics"]["tanker_classification_accuracy"] is None
    assert holdout["metrics"]["physical_infrastructure_change_accuracy"] is None
    assert holdout["metrics"]["boxes"]["vessel"]["empty_dates"] == 1
    assert holdout["metrics"]["boxes"]["vessel"]["empty_false_alarm_rate"] == 0
    assert study["metrics"]["boxes"]["vessel"]["empty_dates"] == 1
    assert study["metrics"]["boxes"]["vessel"]["empty_false_alarm_rate"] == 0

    # The three incomplete dates are excluded from whole-date metrics. Each
    # usable occupancy label must still be inspectable in the HTML overlay.
    by_date = {s["time"][:10]: s for s in holdout["scenes"]}
    for date, west, inner in [("2025-05-12", 1, 1), ("2025-06-16", 0, 0), ("2025-07-03", 1, 0)]:
        view = by_date[date]
        assert view["status"]["vessel"] == "insufficient_quality"
        assert view["referenceZones"] == {"West": west, "Inner": inner, "Outer": None}
        hulls = [r for r in view["refs"] if r["kind"] == "vessel"]
        assert {r["zone"] for r in hulls} == {k for k, n in view["referenceZones"].items() if n}
        assert len(hulls) == west + inner

    for group in (study, holdout, historical):
        views = {s["id"]: s for s in group["scenes"]}
        for pair in group["metrics"]["berths"]["pairs"]:
            for endpoint, value in zip(("before", "after"), pair["truth"], strict=True):
                view = views[pair[endpoint]]
                assert view["referenceZones"][pair["zone"]] == value
                assert any(r.get("zone") == pair["zone"] for r in view["refs"]) == bool(value)
    cloudy = next(s for s in study["scenes"] if "20240805" in s["id"])
    assert cloudy["refs"] == [] and set(cloudy["referenceZones"].values()) == {None}

    audit = holdout["metrics"]["tank_localization"]
    assert audit["distinct_mapped_ids"] == 39
    assert audit["misses_by_ref"] == {
        "34": 7, "2": 2, "6": 2, "9": 2, "10": 1, "14": 2, "16": 2, "20": 2,
        "22": 9, "29": 9, "31": 2, "32": 1, "35": 1, "36": 2, "37": 3, "38": 2,
        "39": 2, "4": 2, "8": 1, "12": 1, "13": 1, "7": 1, "11": 1, "21": 1,
        "24": 1, "25": 1, "27": 1}
    assert audit["perfect_center_10px"]["max_max_iou"] == pytest.approx(0.7219051)
    assert audit["perfect_center_10px"]["attainable_at_075"] == 0
    june = next(r for r in audit["per_scene"] if "20250616" in r["scene"])
    assert june["truth"] == june["predicted"] == 39
    assert june["matched"] == 38 and june["missed_refs"] == [34]
    assert june["unmatched_predictions"] == [[29.5, 76.5, 39.5, 86.5]]
    assert 34 in {r.get("ref") for r in by_date["2025-06-16"]["refs"]}
