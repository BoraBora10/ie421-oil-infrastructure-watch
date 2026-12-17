"""A separate cross-port study. No Rotterdam holdout dates or labels enter this panel."""

from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path

from . import activity, chronology, forecast, learned
from .assessment import load_reviews
from .ports_data import _load, _manifest, load_ports
from .retrieval import stac_times


def load_network(root, offline=False, workers=4):
    root = Path(root)
    ports = load_ports(root, offline=offline, workers=workers)
    folder = root / "data/network"
    pins = json.loads((folder / "checksums.json").read_text())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path in sorted(folder.glob("*_catalog.csv")):
            site, selected = _manifest(folder, path.name.removesuffix("_catalog.csv"))
            jobs = [pool.submit(_load, site, item, root / "data/cache", pins, offline)
                    for item in selected]
            ports.append((site, [job.result() for job in jobs]))
    return ports


def geometry(site):
    keys = ("slug", "grid", "window", "berths")
    encoded = json.dumps({k: site[k] for k in keys}, sort_keys=True).encode()
    return sha256(encoded).hexdigest()


def panel_rows(ports):
    rows = []
    for site, scenes in ports:
        for s in scenes:
            observed, _, latest = stac_times(s)
            counts = list(s["zones"].values())
            if not counts or set(s["zones"]) != set(site["berths"]):
                raise ValueError("Missing or unrecognized berth")
            complete = None not in counts
            if (sum(counts) if complete else None) != s["vessel_count"]:
                raise ValueError("Inconsistent total")
            rows.append({
                "port": site["slug"], "month": observed.strftime("%Y-%m"), "id": s["id"],
                "observed": s["datetime"], "available": latest.isoformat(),
                "selection_cutoff": s["selection_cutoff"], "zones": len(counts),
                "usable": len(counts) - counts.count(None),
                "hulls": s["vessel_count"],
                "occupied_fraction": sum(c > 0 for c in counts) / len(counts) if complete else None,
            })
    return rows


def training_set(root):
    from .pipeline import load_scene
    site = json.loads((root / "data/site.json").read_text())
    audit = json.loads((root / "data/audit.json").read_text())
    groups = []
    for ids, checksums, labels in [(audit["scenes"], "audit_checksums", "references/audit"),
                                   (site["scenes"], "checksums", "references")]:
        pins = json.loads((root / "data" / (checksums + ".json")).read_text())
        if any(sid not in pins for sid in ids):
            raise ValueError("Missing training pixel checksums")
        scenes = [load_scene(sid, site, pins, True) for sid in ids]
        _, _, occupancy = load_reviews(scenes, site, root / labels)
        groups.append(({**site, "scenes": ids}, scenes, occupancy))
    return groups


def run(root, offline=False, workers=4):
    from tempfile import TemporaryDirectory
    from .pipeline import publish, write_json
    from .plates import render_network

    ports = load_network(root, offline, workers)
    rows = panel_rows(ports)
    identities = json.loads((root / "references/network_geometry.json").read_text())
    if {s["slug"]: geometry(s) for s, _ in ports} != identities:
        raise ValueError("Cross-site review roster or geometry changed. Review references first.")
    labels = json.loads((root / "references/network.json").read_text())
    training = training_set(root)
    comparison = learned.compare(training, ports, labels)
    roster = [s["slug"] for s, _ in ports]
    with TemporaryDirectory(dir=root, prefix=".oilwatch-") as temp:
        out = Path(temp)
        with (out / "panel.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        write_json(out / "classifier.json", comparison)
        write_json(out / "observations.json", {
            site["slug"]: [{k: v for k, v in s.items() if k not in ("rgb", "valid", "clipped")}
                            for s in scenes] for site, scenes in ports
        })
        write_json(out / "forecast.json", forecast.run_backtest(rows, root, ports=roster))
        write_json(out / "brent.json", forecast.run_backtest(rows, root, ports=roster, series="brent"))
        write_json(out / "activity.json", activity.summarize(rows, root))
        write_json(out / "chronology.json", chronology.replay(root, training, ports, rows))
        render_network(ports, out)
        publish(out, root / "outputs/network")
    print("External sites", len(ports), "monthly crops", len(rows),
          "scored zones", comparison["overall"]["scored"])
