"""One reproducible run for three Rotterdam sequences."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .assessment import assess, observations, reader_agreement
from .availability import audit_availability
from .stress import run_stress
from .detection import analyze
from .metrics import check_order
from .report import write_report
from .retrieval import fetch_scene
from .visuals import render

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"


def source_hashes(rgb, scl):
    """Hash the decoded, native-resolution input windows, not the NPZ container."""
    native = scl[::2, ::2]
    if not np.array_equal(scl, native.repeat(2, 0).repeat(2, 1)):
        raise ValueError("SCL is not aligned to the native 20 m grid")
    return {"visual": sha256(rgb.tobytes()).hexdigest(), "scl": sha256(native.tobytes()).hexdigest()}


def load_scene(sid, site, expected, offline):
    rgb, scl, meta = fetch_scene(sid, site["window"], CACHE, offline=offline)
    hashes = source_hashes(rgb, scl)
    if sid in expected and hashes != expected[sid]:
        raise ValueError(f"Unexpected source pixels for {sid}. Check the cache and source version.")
    return analyze(rgb, scl, {**meta, "sha256": hashes, "pinned": sid in expected}, site)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_data(out, scenes, changes, metrics):
    public = [{k: v for k, v in s.items() if k not in ("valid", "rgb", "clipped")} for s in scenes]
    write_json(out / "observations.json", public)
    write_json(out / "transitions.json", changes)
    write_json(out / "metrics.json", metrics)
    with (out / "timeline.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        zones = list(scenes[0]["zones"])
        writer.writerow(["id", "datetime_utc", "tank", "vessel", *zones, "tank_coverage",
                         *(name + "_coverage" for name in zones)])
        for s in scenes:
            writer.writerow([s["id"], s["datetime"], s["tank_count"], s["vessel_count"],
                             *s["zones"].values(), s["tank_coverage"],
                             *(s["quality"][name]["coverage"] for name in zones)])
    with (out / "boxes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "kind", "zone", "x1", "y1", "x2", "y2", "score", "vessel_type"])
        for scene in scenes:
            for d in scene["detections"]:
                writer.writerow([scene["id"], d["kind"], d.get("zone"), *d["box"], d["score"], d.get("type")])


def publish(staged, out):
    """Replace only files owned by this tool. Drop artifacts removed since the last run."""
    marker = ".oilwatch-files.json"
    old = out / marker
    previous = json.loads(old.read_text()) if old.exists() else []
    files = sorted(str(p.relative_to(staged)) for p in staged.rglob("*") if p.is_file())
    write_json(staged / marker, files)
    for name in files:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        (staged / name).replace(target)
    for name in set(previous) - set(files):
        target = out / name
        if target.resolve().is_relative_to(out.resolve()) and target.is_file():
            target.unlink()
    (staged / marker).replace(old)


def run(offline=False, workers=4):
    start = perf_counter()
    data = ROOT / "data"
    site = json.loads((data / "site.json").read_text())
    holdout = json.loads((data / "holdout.json").read_text())
    checksums = json.loads((data / "checksums.json").read_text())
    audit = json.loads((data / "audit.json").read_text())
    checksums.update(json.loads((data / "audit_checksums.json").read_text()))
    ids = site["scenes"] + holdout
    if not site["scenes"] or not holdout:
        raise ValueError("Both series need at least one date")
    check_order(ids)
    check_order(audit["scenes"])
    ids += audit["scenes"]
    if not audit["scenes"] or len(set(ids)) != len(ids):
        raise ValueError("Expected a separate historical review cohort")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scenes = list(pool.map(lambda sid: load_scene(sid, site, checksums, offline), ids))
    loaded = perf_counter()
    n = len(site["scenes"])
    runs = [("Study", scenes[:n], "."), ("Holdout", scenes[n:n+len(holdout)], "holdout"),
            ("Audit", scenes[n+len(holdout):], "audit")]
    output = ROOT / "outputs"
    with TemporaryDirectory(dir=ROOT, prefix=".oilwatch-") as temporary:
        staging = Path(temporary)
        reports = []
        stress = run_stress()
        write_json(staging / "stress.json", stress)
        write_json(staging / "availability.json", audit_availability(scenes[:n], site))
        for name, sequence, folder in runs:
            out = staging / folder
            out.mkdir(exist_ok=True)
            transitions = observations(sequence)
            directory = ROOT / "references"
            if folder == "audit":
                directory /= "audit"
            metrics = assess(sequence, site, directory)
            if folder == "audit":
                metrics["reader_agreement"] = reader_agreement(sequence, site, directory)
                metrics["snapshot_match"] = {
                    k: sha256(path.read_bytes()).hexdigest() == audit[k + "_sha256"]
                    for k, path in (("site", data / "site.json"),
                                    ("detector", Path(__file__).with_name("detection.py")))
                }
            render(sequence, site, out)
            export_data(out, sequence, transitions, metrics)
            reports.append((name, sequence, folder, transitions, metrics, directory))
            print(name, {k: (v["tp"], v["fp"], v["fn"]) for k, v in metrics["boxes"].items()})
        write_report(staging / "report.html", reports, site, stress)
        publish(staging, output)
    print(f"{len(ids)} scenes in {perf_counter() - start:.2f}s "
          f"({loaded - start:.2f}s retrieval + detection). Report: {output / 'report.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Require the existing local crop cache")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9), help="Concurrent scenes")
    parser.add_argument("--all", action="store_true", help="Also run the separate multi-port experiments")
    args = parser.parse_args()
    run(args.offline, args.workers)
    if args.all:
        from . import network
        network.run(ROOT, args.offline, args.workers)
