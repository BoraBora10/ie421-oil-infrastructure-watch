"""Verify the pre-label commitment, then score only that run against the v1 layers."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import struct

import numpy as np

from . import optical_audit
from .metrics import match_boxes
from .optical import (AXIS, CACHE, CONFIG, OUT, WINDOW, eligible, fetch, file_sha,
                      pin_inputs, read, write_once)

# Table of counts in the original record. Used only to detect missing/wrong layers.
COUNTS = {("34VEN", "20210714"): 450, ("34VEN", "20220624"): 424,
          ("34VEN", "20220813"): 399, ("34VER", "20220617"): 83,
          ("34VER", "20220712"): 183, ("34VER", "20220826"): 88}
SEAL = CONFIG / "seal.json"
THRESHOLDS = (0.50, 0.75)


def identity(product):
    fields = product.split("_")
    return fields[5][1:], fields[2][:8]


def roster(scenes, products):
    if ([s["product"] for s in scenes] != products or len(products) != len(COUNTS)
            or {identity(k) for k in products} != set(COUNTS)):
        raise ValueError("Incomplete or incorrect acquisition roster")
    entries = []
    for scene in scenes:
        tile, date = identity(scene["product"])
        if scene["grid"] != [499980, 6800040 if tile == "34VEN" else 7100040, 10, -10]:
            raise ValueError("Grid changed")
        if [(w["x"], w["y"]) for w in scene["windows"]] != [(x, y) for y in AXIS for x in AXIS]:
            raise ValueError("Incomplete, duplicated or out-of-order windows")
        for w in scene["windows"]:
            n = w["nonblack"]
            if (type(n) is not int or not 0 <= n <= WINDOW**2
                    or not re.fullmatch("[a-f0-9]{64}", w["sha256"])
                    or (w["predictions"] is not None) != eligible(n)):
                raise ValueError("Invalid window eligibility or hash")
            if eligible(n):
                entries.append([tile, date, w["x"], w["y"], n, w["sha256"]])
                for confidence, box in w["predictions"]:
                    l, t, r, b = box
                    if not (0.40 <= confidence <= 1 and 0 <= l < r <= WINDOW and 0 <= t < b <= WINDOW):
                        raise ValueError("Invalid prediction")
    return entries


def commitment(directory):
    raw = (directory / "predictions.json").read_bytes()
    key = sha256(raw).hexdigest()
    if (directory / "predictions.sha256").read_text().strip() != key:
        raise ValueError("Prediction digest mismatch")
    pins = pin_inputs()
    data = json.loads(raw)
    if pins != data["pins"] or pins != read(directory / "inputs.json"):
        raise ValueError("Prediction inputs changed")
    catalog = read(CONFIG / "sources.json")
    entries = roster(data["scenes"], [v["product"] for v in catalog["images"]])
    manifest = dict(pins=pins, predictions=key, scorer=file_sha(Path(__file__)),
                    eligible_windows=len(entries),
                    roster=sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest())
    manifest.update(optical_audit.evidence(manifest, data["scenes"]))
    return manifest, data["scenes"]


def verified(directory):
    expected = read(SEAL)["sha256"]
    actual, scenes = commitment(directory)
    if actual != expected:
        raise ValueError("Pre-label commitment mismatch. Do not score a changed run.")
    return scenes


def envelope(blob):
    """Decode the GeoPackage standard XY envelope in EPSG:32634, never raster indices."""
    if blob[:3] != b"GP\x00" or blob[3] & 0xf0 or ((blob[3] >> 1) & 7) not in (1, 2, 3, 4):
        raise ValueError("Unsupported or empty GeoPackage geometry")
    crs, west, east, south, north = struct.unpack_from(
        ("<" if blob[3] & 1 else ">") + "i4d", blob, 4)
    if crs != 32634 or not np.isfinite([west, east, south, north]).all() or not (
            west < east and south < north):
        raise ValueError("Invalid projected extent")
    return west, south, east, north


def date_layer(path, tile, date):
    expected = COUNTS[tile, date]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        fields = db.execute("SELECT column_name, geometry_type_name, srs_id "
                            "FROM gpkg_geometry_columns WHERE table_name=?", (date,)).fetchall()
        if len(fields) != 1 or fields[0][1].upper() not in {"POLYGON", "MULTIPOLYGON"} or fields[0][2] != 32634:
            raise ValueError("Missing or incompatible reference layer")
        geom = fields[0][0]
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", geom):
            raise ValueError("Invalid geometry field")
        rows = db.execute(f'SELECT id, "{geom}" FROM "{date}"').fetchall()
        if len(rows) != expected or any(str(name).strip().lower() != "boat" for name, _ in rows):
            raise ValueError(f"Unknown class or incomplete layer {tile} {date}: {len(rows)} records")
        return [envelope(blob) for _, blob in rows]


def pixel_box(box, grid):
    west, south, east, north = box
    x, y, dx, dy = grid
    return [(west-x)/dx, (north-y)/dy, (east-x)/dx, (south-y)/dy]


def local_box(box, window):
    """Own by the unclipped center, with half-open pixel edges."""
    x, y = window["x"], window["y"]
    l, t, r, b = box
    if x <= (l+r)/2 < x+WINDOW and y <= (t+b)/2 < y+WINDOW:
        return [max(0, l-x), max(0, t-y), min(WINDOW, r-x), min(WINDOW, b-y)]
    return None


def assess(scene, projected):
    if not projected:
        raise ValueError("No documented empty layers")
    tile, date = identity(scene["product"])
    truth = [pixel_box(box, scene["grid"]) for box in projected]
    overlaps = {k: [] for k in THRESHOLDS}
    counts = dict(planned=0, eligible=0, layer_boxes=len(truth), references=0,
                  in_rejected=0, predictions=0, windows_without_reference=0,
                  predictions_without_reference=0, nonblack=0)
    for w in scene["windows"]:
        counts["planned"] += 1
        subset = [b for box in truth if (b := local_box(box, w)) is not None]
        if w["predictions"] is None:
            counts["in_rejected"] += len(subset)
            continue
        predictions = [box for _, box in w["predictions"]]
        counts["eligible"] += 1
        counts["nonblack"] += w["nonblack"]
        counts["references"] += len(subset)
        counts["predictions"] += len(predictions)
        if not subset:
            counts["windows_without_reference"] += 1
            counts["predictions_without_reference"] += len(predictions)
        for k in THRESHOLDS:
            overlaps[k].extend(iou for _, _, iou in match_boxes(subset, predictions, k))
    counts["outside_grid"] = len(truth) - counts["references"] - counts["in_rejected"]
    return dict(tile=tile, date=date, counts=counts, overlaps=overlaps)


def ratio(a, b):
    return a / b if b else None


def summary(records):
    c = {key: sum(r["counts"][key] for r in records) for key in records[0]["counts"]}
    refs, preds = c["references"], c["predictions"]
    result = dict(counts=c, sampled_fraction=c["eligible"]*WINDOW**2/(10980**2*len(records)))
    for k in THRESHOLDS:
        hits = [v for r in records for v in r["overlaps"][k]]
        n = len(hits)
        result[f"{k:.2f}"] = dict(matches=n, unmatched_predictions=preds-n,
            unmatched_references=refs-n, label_precision=ratio(n, preds),
            label_recall=ratio(n, refs), label_f1=ratio(2*n, refs+preds),
            mean_matched_iou=ratio(sum(hits), n))
    return result


def score(directory, offline):
    scenes = verified(directory)  # Before even resolving reference files.
    references = read(CONFIG / "sources.json")["references"]
    files = {tile: fetch(CACHE / (tile+".gpkg"), spec, offline)
             for tile, spec in references.items()}
    records = [assess(s, date_layer(files[tile], tile, date)) for s in scenes
               for tile, date in [identity(s["product"])]]
    primary = [r for r in records if r["date"].startswith("2022")]
    return dict(seal_sha256=file_sha(SEAL), reference_sha256={k: file_sha(v) for k, v in files.items()},
                documented_empty_scenes=0, empty_scene_false_alarm_rate=None,
                scenes=[dict(tile=r["tile"], date=r["date"], **summary([r])) for r in records],
                primary=summary(primary), sensitivity_all=summary(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--run", type=Path, default=OUT)
    args = parser.parse_args()
    result = score(args.run, args.offline)
    target = args.run / "metrics.json"
    if target.exists():
        if read(target) != result:
            raise ValueError("Existing result differs, preserving it")
        print("Reproduced", target)
    else:
        print("Aggregate metrics SHA-256", write_once(target, result))
