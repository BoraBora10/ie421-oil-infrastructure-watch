"""Replay the two French terminal series from frozen Earth Search metadata."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .detection import MIN_COVERAGE, analyze, masks, polygon, quality, vessels
from .retrieval import Grid, fetch_scene, stac_times


def _select(rows):
    """Keep one eligible item per observed month. Never replace a cloudy winner."""
    winners = {}
    totals = Counter()
    eligible = Counter()
    for row in rows:
        observed, _, updated = stac_times(row)
        month = observed.strftime("%Y-%m")
        year = observed.year + int(observed.month == 12)
        cutoff = datetime(year, observed.month % 12 + 1, 8, tzinfo=timezone.utc)
        totals[month] += 1
        if updated >= cutoff:
            continue
        eligible[month] += 1
        cloud = float(row["cloud_cover"])
        if not 0 <= cloud <= 100:
            raise ValueError("Invalid tile cloud percentage")
        key = cloud, row["id"]
        if month not in winners or key < winners[month][0]:
            winners[month] = key, {
                **row,
                "cloud_cover": cloud,
                "selection_cutoff": cutoff.isoformat().replace("+00:00", "Z"),
            }
    return [
        {**winner, "catalog_candidates": totals[month], "eligible_candidates": eligible[month]}
        for month, (_, winner) in sorted(winners.items())
    ]


def _manifest(folder, slug):
    site = json.loads((folder / f"{slug}.json").read_text(encoding="utf-8"))
    tile = site["grid"]["tile"]
    with (folder / f"{slug}_catalog.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len({row["id"] for row in rows}) != len(rows) or any(
        row["id"].split("_")[1] != tile for row in rows
    ):
        raise ValueError(f"Duplicate item or mixed tiles in {slug} catalog")
    selected = _select(rows)
    if [row["id"] for row in selected] != site["scenes"]:
        raise ValueError(f"Pinned scenes disagree with the monthly selection for {slug}")
    width, height = site["window"][2:]
    used = np.zeros((height, width), dtype=bool)
    for name, points in site["berths"].items():
        if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
            raise ValueError(f"{slug} zone {name} extends outside the crop")
        mask = polygon(points, used.shape)
        if (mask & used).any():
            raise ValueError(f"{slug} zone {name} overlaps a previous zone")
        used |= mask
    return site, selected


def _load(site, item, cache, checksums, offline):
    # Imported here because the main pipeline can also call this replay.
    from .pipeline import source_hashes

    sid = item["id"]
    grid = Grid(**site["grid"])
    rgb, scl, meta = fetch_scene(sid, site["window"], cache, offline=offline, grid=grid)
    if stac_times(meta) != stac_times(item) or meta["cloud_cover"] != item["cloud_cover"]:
        raise ValueError(f"Catalog timing or cloud coverage changed for {sid}")
    hashes = source_hashes(rgb, scl)
    if hashes != checksums.get(sid):
        raise ValueError(f"Missing or changed pixel checksum for {sid}")
    info = {**meta, **item, "sha256": hashes, "pinned": True}
    if "tank_area" in site:
        return analyze(rgb, scl, info, site)
    # The smaller windows survey only jetty faces. Do not invent a tank field.
    valid, clipped = masks(rgb, scl)
    stats = {"crop": quality(rgb, scl, valid, clipped, np.ones_like(valid))}
    zones, boxes = {}, []
    for zone, points in site["berths"].items():
        mask = polygon(points, scl.shape)
        stats[zone] = quality(rgb, scl, valid, clipped, mask)
        if stats[zone]["coverage"] < MIN_COVERAGE:
            zones[zone] = None
            continue
        found = vessels(rgb, valid, mask, zone)
        boxes.extend(found)
        zones[zone] = len(found)
    return {**info, "rgb": rgb, "valid": valid, "clipped": clipped,
            "quality": stats, "zones": zones, "detections": boxes,
            "vessel_count": None if None in zones.values() else sum(zones.values())}


def load_ports(root, offline=False, workers=4):
    """Return ordered (site, scenes) pairs. A failed fetch cannot shorten a series."""
    data = Path(root) / "data"
    folder = data / "ports"
    checksums = json.loads((folder / "checksums.json").read_text(encoding="utf-8"))
    ports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for slug in ("le_havre", "fos"):
            site, selected = _manifest(folder, slug)
            jobs = [
                pool.submit(_load, site, item, data / "cache", checksums, offline)
                for item in selected
            ]
            ports.append((site, [job.result() for job in jobs]))
    return ports
