"""Offline checks for exploratory terminal selection, timing and cache safety."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from oilwatch import ports_data, retrieval


ROOT = Path(__file__).resolve().parents[1]
PORTS = ROOT / "data" / "ports"
GRID = retrieval.Grid("30UYV", 32630, (699960, 5500020))


def _candidate(day, cloud, updated="2024-01-05T00:00:00Z"):
    return {
        "id": f"S2B_30UYV_202312{day:02d}_0_L2A",
        "datetime": f"2023-12-{day:02d}T12:00:00Z",
        "created": "2024-01-01T02:00:00Z",
        "updated": updated,
        "cloud_cover": cloud,
    }


def test_monthly_minimum_uses_strict_cutoff_both_times_and_id_tie_break():
    winner, = ports_data._select([
        _candidate(1, 0, updated="2024-01-08T00:00:00Z"),
        _candidate(2, 0, updated="2024-01-09T00:00:00Z"),
        _candidate(4, 2.5),
        _candidate(3, 2.5),
        _candidate(5, 3),
    ])
    assert winner["id"] == _candidate(3, 2.5)["id"]
    assert winner["selection_cutoff"] == "2024-01-08T00:00:00Z"
    assert (winner["catalog_candidates"], winner["eligible_candidates"]) == (5, 3)


@pytest.mark.parametrize("timestamp", [None, "invalid", "2023-12-28", "2023-12-29T00:00:00Z"])
def test_missing_naive_or_reversed_metadata_fails_closed(timestamp):
    with pytest.raises(ValueError):
        ports_data._select([_candidate(2, 1, updated=timestamp)])


def test_disjoint_zones_and_complete_pinned_calendar():
    months = [f"{year}-{m:02d}" for year in (2023, 2024) for m in range(1, 13)]
    for slug, n, eligible in (("le_havre", 303, 275), ("fos", 306, 271)):
        site, rows = ports_data._manifest(PORTS, slug)
        assert [row["datetime"][:7] for row in rows] == months
        assert sum(row["catalog_candidates"] for row in rows) == n
        assert sum(row["eligible_candidates"] for row in rows) == eligible
        assert all(s.split("_")[2] < "20230101" for s in site["geometry_scenes"])


def test_different_grid_and_invalid_cache_timing(monkeypatch, tmp_path):
    item = _candidate(6, 0.3)
    sid, window = item["id"], [10, 16, 6, 4]
    meta = {
        **item, "epsg": 32630, "window": window,
        "visual_url": "TCI", "scl_url": "SCL",
        "transform": [10, 0, 700060, 0, -10, 5499860],
    }
    get_meta = MagicMock(return_value=meta)
    monkeypatch.setattr(retrieval, "_metadata", get_meta)
    monkeypatch.setattr(retrieval, "_crop", lambda url, *args: np.zeros(
        (4, 6, 3) if url == "TCI" else (2, 3, 1), dtype="uint8"
    ))
    with pytest.raises(ValueError, match="31UET"):
        retrieval.fetch_scene(sid, window, tmp_path)
    retrieval.fetch_scene(sid, window, tmp_path, grid=GRID)
    with pytest.raises(ValueError, match="Invalid cached crop"):
        bad_grid = retrieval.Grid("30UYV", 32630, (699970, 5500020))
        retrieval.fetch_scene(sid, window, tmp_path, offline=True, grid=bad_grid)
    path, = tmp_path.glob("*.npz")
    with np.load(path, allow_pickle=False) as data:
        rgb, mask = data["rgb"], data["scl"]
        raw_meta = data["meta"].item().replace('"created"', '"old_key"')
    np.savez(path, rgb=rgb, scl=mask, meta=raw_meta)
    with pytest.raises(ValueError, match="Invalid cached crop"):
        retrieval.fetch_scene(sid, window, tmp_path, offline=True, grid=GRID)
    _, _, repaired = retrieval.fetch_scene(sid, window, tmp_path, grid=GRID)
    assert repaired == meta
    assert get_meta.call_count == 2


def test_full_cached_replay_when_present():
    for slug in ("le_havre", "fos"):
        site, _ = ports_data._manifest(PORTS, slug)
        suffix = "_".join(map(str, site["window"]))
        if not all((ROOT / "data" / "cache" / f"{sid}_{suffix}.npz").exists() for sid in site["scenes"]):
            pytest.skip("Fetch both French port series once for the full replay")
    ports = ports_data.load_ports(ROOT, offline=True)
    assert [len(series) for _, series in ports] == [24, 24]
    assert [sum(s["vessel_count"] is not None for s in series) for _, series in ports] == [22, 18]
