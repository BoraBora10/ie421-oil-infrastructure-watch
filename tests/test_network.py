"""Contract checks for geographic transfer, evidence gates and calendar alignment."""

from datetime import date, timedelta
import json
from unittest.mock import patch

import pytest

from oilwatch import activity, forecast, learned, network, pipeline
from oilwatch.assessment import load_reviews, persistence
from oilwatch.metrics import check_order

ROOT = pipeline.ROOT


def test_explicit_timestamps_or_non_rotterdam_ids():
    ids = ["S2B_30UYV_20230702_0_L2A", "S2A_32TMQ_20230710_0_L2A"]
    check_order(ids)
    with pytest.raises(ValueError):
        check_order(ids[::-1])


def test_non_oracle_persistence():
    assert persistence([])["all"]["n"] == 0
    rows = [{"truth": [1, 0], "predicted": [0, 1], "truth_delta": -1},
            {"truth": [0, 0], "predicted": [1, 0], "truth_delta": 0}]
    scores = persistence(rows)
    assert scores["all"] == {"current_correct": 1, "prior_correct": 1, "n": 2}
    assert scores["switch"]["prior_correct"] == 1
    assert scores["stable"]["current_correct"] == 1


def test_training_pins_mandatory(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("site.json", "audit.json"):
        (data / name).write_bytes((ROOT / "data" / name).read_bytes())
    (data / "audit_checksums.json").write_text("{}")
    with pytest.raises(ValueError, match="training pixel"):
        network.training_set(tmp_path)


def test_references_check_tile_crs_and_geometry():
    site = json.loads((ROOT / "data/site.json").read_text())
    with pytest.raises(ValueError, match="geometry"):
        load_reviews([], dict(site, name="same crop elsewhere"), ROOT / "references")
    scene = {"id": "S2B_32TMQ_20230702_0_L2A"}
    with pytest.raises(ValueError, match="grid"):
        load_reviews([scene], site, ROOT / "references")


def test_brent_label_delay_and_directional_costs():
    _, prices = forecast._read_targets(ROOT, "brent")
    assert len(prices) == 28 and sum(m["fixes"] for m in prices.values()) == 588
    assert prices["2023-01"]["first_rate"] == 80.36
    assert prices["2023-01"]["closed"] == "2023-03-18T00:00:00Z"
    scores = forecast.paper_scores([{"actual": -.01, "model": -.1, "mean": .05, "zero": 0}])
    assert scores["model"]["net_mean_bp"]["10"] == 90
    assert scores["zero"]["net_mean_bp"]["50"] == 0
    assert scores["long"]["net_mean_bp"]["10"] == -110
    assert forecast.paper_scores([])["model"]["net_mean_bp"]["0"] is None


def test_real_external_replay():
    if len(list(pipeline.CACHE.glob("*.npz"))) < 363:
        pytest.skip("Populate the pinned inputs with python -m oilwatch --all")
    with patch("requests.Session.request", side_effect=AssertionError("network")):
        ports = network.load_network(ROOT, offline=True)
        training = network.training_set(ROOT)
    labels = json.loads((ROOT / "references/network.json").read_text())
    geometry = json.loads((ROOT / "references/network_geometry.json").read_text())
    assert {s["slug"]: network.geometry(s) for s, _ in ports} == geometry
    assert all(len(scenes) == 24 for _, scenes in ports)
    panel = network.panel_rows(ports)
    assert len(panel) == 336
    assert sum(s["occupied_fraction"] is not None for s in panel) == 245
    assert all((s["occupied_fraction"] is None) == (s["hulls"] is None) for s in panel)
    c = learned.compare(training, ports, labels)
    assert c["training_calendar_overlap"] == ["20230927", "20240921"]
    assert c["overall"]["scored"] == 80 and c["overall"]["total"] == 624
    assert c["fit"]["sample_count"] == 49
    without = c["without_site"]["gothenburg"]
    for key, correct in (("learned", 61), ("baseline", 58)):
        assert c["overall"][key]["accuracy"] == correct / 80
        assert without[key]["accuracy"] == 58 / 77
    assert activity.summarize(panel, ROOT)["matched_months"] == 245
    for series in ("brent", "eurusd"):
        replay = forecast.run_backtest(panel, ROOT, ports=list(geometry), series=series)
        assert replay["delays"]["30"]["panel"]["metrics"]["model"]["mae"] is None
        assert replay["after_last_image_day"]["n"] == 4
        assert replay["after_last_image_day"]["issue_dates"][0].startswith("2024-10-08")
        assert replay["after_last_image_month"]["n"] == 3
        assert replay["after_last_image_month"]["issue_dates"][0].startswith("2024-11-08")
        rows = replay["panel"]["predictions"]
        assert len(rows) == len(set(r["target_month"] for r in rows)) == 13
        assert all(r["target_month"] != "2024-04" for r in rows)
        for r in rows:
            assert r["origin"][:10] < r["first_date"] < r["last_date"]
            for ym in r["training_target_months"]:
                end = date.fromisoformat(forecast._shift(ym, 1) + "-01")
                ready = end + timedelta(days=45 if series == "brent" else 0)
                assert ready.isoformat() < r["origin"][:10]
