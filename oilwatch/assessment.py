"""Keep observations, spatial repeatability and reference-based accuracy separate."""

from collections import Counter
from itertools import pairwise
import json
from math import ceil, floor

from .detection import polygon
from .diagnostics import tank_localization
from .metrics import check_order, evaluate, evaluate_changes, match_boxes

CLASSES = ("tank", "vessel")
REVIEWED = {"reviewed", "empty"}


def tank_stability(before, after):
    """A box can stop matching without a structure having changed."""
    if before["tank_count"] is None or after["tank_count"] is None:
        return None
    first, second = [
        [d["box"] for d in s["detections"] if d["kind"] == "tank"]
        for s in (before, after)
    ]
    matches = match_boxes(first, second)
    unmatched = []
    for side, boxes in enumerate([first, second]):
        paired = {pair[side] for pair in matches}
        for i, box in enumerate(boxes):
            if i in paired:
                continue
            x1, y1, x2, y2 = box
            roi = (slice(floor(y1), ceil(y2)), slice(floor(x1), ceil(x2)))
            clear = all(s["valid"][roi].all() for s in (before, after))
            clipped = any(s["clipped"][roi].any() for s in (before, after))
            unmatched.append({
                "box": box,
                "kind": "disappeared" if side == 0 else "appeared",
                "suppressed": not clear or clipped,
                "masked": not clear,
                "clipped": bool(clipped),
            })
    n = len(first) + len(second)
    return {
        "matches": len(matches),
        "repeatability": 2 * len(matches) / n if n else None,
        "unmatched": unmatched,
    }


def _validate_series(scenes):
    check_order([s["id"] for s in scenes], {s["id"]: s["datetime"] for s in scenes})
    for scene in scenes:
        counts = scene["zones"].values()
        expected = None if None in counts else sum(counts)
        if scene["vessel_count"] != expected:
            raise ValueError("Incomplete or inconsistent vessel total")


def observations(scenes):
    """Compare adjacent snapshots and annotate each frame relative to the first."""
    _validate_series(scenes)
    for scene in scenes:
        baseline = tank_stability(scenes[0], scene)
        scene["baseline_stability"] = baseline
        scene["changes"] = [r for r in baseline["unmatched"] if not r["suppressed"]] if baseline else []
    transitions = []
    for a, b in pairwise(scenes):
        changes = {}
        for zone, before in a["zones"].items():
            after = b["zones"][zone]
            changes[zone] = None if None in (before, after) else int(after > 0) - int(before > 0)
        totals = a["vessel_count"], b["vessel_count"]
        transitions.append({
            "before": a["id"], "after": b["id"],
            "vessel_delta": None if None in totals else totals[1] - totals[0],
            "occupancy_delta": changes,
            "tank_stability": tank_stability(a, b),
        })
    return transitions


def _gate(status, count):
    if status in REVIEWED and count is None:
        return "insufficient_quality"
    return status


def _review_status(status, boxes):
    if status == "reviewed" and not boxes:
        raise ValueError("Positive review without boxes, use 'empty' for a reviewed negative")
    if status == "empty" and boxes:
        raise ValueError("Empty review contains boxes")
    return status


def load_reviews(scenes, site, directory, *, vessel_file="vessels.json"):
    """Load only explicit reviews. Unseen dates never inherit the static inventory."""
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    shared = directory.parent if directory.name == "audit" else directory
    identity = shared / "site.json"
    if identity.exists():
        expected = json.loads(identity.read_text())
        if any(site.get(k) != v for k, v in expected["site"].items()):
            raise ValueError("Reference site geometry does not match this configuration")
        for scene in scenes:
            if (scene["id"].split("_")[1] != expected["tile"]
                    or any(scene[k] != expected[k] for k in ("transform", "epsg"))
                    or scene["window"] != site["window"]):
                raise ValueError("Reference grid does not match this scene")
    inventory = json.loads((shared / "tanks.json").read_text())
    tank_dates = read("tank_reviews.json")
    vessel_dates = read(vessel_file)
    if inventory["window"] != site["window"]:
        raise ValueError("Reference boxes belong to a different crop")
    w, h = site["window"][2:]
    regions = {name: polygon(points, (h, w)) for name, points in site["berths"].items()}
    truth, reviews, occupancy = [], {}, {}
    for scene in scenes:
        sid = scene["id"]
        tank = tank_dates.get(sid, "unlabeled")
        # A dated annotation can replace the fixed map for an individual image.
        if isinstance(tank, dict):
            tank_status = tank["status"]
            tank_boxes = tank["boxes"]
        else:
            tank_status = tank
            tank_boxes = [r["box"] for r in inventory["footprints"]] if tank == "reviewed" else []
        vessel = vessel_dates.get(sid, {})
        vessel_boxes = vessel.get("boxes", [])
        statuses = {"tank": tank_status, "vessel": vessel.get("status", "unlabeled")}
        zone_counts = Counter()
        for kind, boxes in (("tank", tank_boxes), ("vessel", vessel_boxes)):
            status = _review_status(statuses[kind], boxes)
            reviews[sid, kind] = _gate(status, scene[kind + "_count"])
            for index, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                    raise ValueError(f"Bad reference box in {sid}: {box}")
                record = {"scene": sid, "kind": kind, "box": box}
                if kind == "vessel":
                    x, y = floor((x1 + x2) / 2), floor((y1 + y2) / 2)
                    names = [name for name, mask in regions.items() if mask[y, x]]
                    if len(names) != 1:
                        raise ValueError(f"Ambiguous reference zone in {sid}: {box}")
                    record["zone"] = names[0]
                    zone_counts[record["zone"]] += 1
                elif tank == "reviewed":
                    record["ref"] = inventory["footprints"][index]["ref"]
                truth.append(record)
        for name, count in scene["zones"].items():
            if statuses["vessel"] in REVIEWED and count is not None:
                occupancy[sid, name] = int(zone_counts[name] > 0)
    return truth, reviews, occupancy


def berth_transitions(scenes, occupancy):
    """Score occupied vs vacant per zone, without linking ships between dates."""
    _validate_series(scenes)
    pairs = []
    for a, b in pairwise(scenes):
        for zone in a["zones"]:
            reference = [occupancy.get((s["id"], zone)) for s in (a, b)]
            counts = [s["zones"][zone] for s in (a, b)]
            if None in reference or None in counts:
                continue
            predicted = [int(n > 0) for n in counts]
            pairs.append({
                "before": a["id"], "after": b["id"], "zone": zone,
                "truth": reference, "predicted": predicted,
                "truth_delta": reference[1] - reference[0],
                "predicted_delta": predicted[1] - predicted[0],
            })
    n = len(pairs)
    changes = [p for p in pairs if p["truth_delta"] != 0]
    correct = sum(p["truth"] == p["predicted"] for p in pairs)
    return {
        "pairs": pairs, "pair_count": n, "correct": correct,
        "skipped_count": sum(len(s["zones"]) for s in scenes[1:]) - n,
        "exact_state_accuracy": correct / n if n else None,
        "changed": len(changes),
        "changed_correct": sum(p["truth"] == p["predicted"] for p in changes),
        "false_switches": sum(p["truth_delta"] == 0 and p["predicted_delta"] != 0 for p in pairs),
    }


def persistence(pairs):
    """Compare current with previous image on identical adjacent zone pairs."""
    def score(rows):
        return {"n": len(rows), **{
            key: sum(r["predicted"][i] == r["truth"][1] for r in rows)
            for i, key in enumerate(("prior_correct", "current_correct"))
        }}
    return {
        "all": score(pairs),
        "switch": score([r for r in pairs if r["truth_delta"]]),
        "stable": score([r for r in pairs if not r["truth_delta"]]),
    }


def reader_agreement(scenes, site, directory):
    """Compare only zones explicitly reviewed and usable for both readers."""
    a, _, first = load_reviews(scenes, site, directory)
    b, _, second = load_reviews(scenes, site, directory, vessel_file="second_reader.json")
    keys = sorted(first.keys() & second.keys())
    sizes = [0, 0]
    overlaps = []
    for sid, zone in keys:
        boxes = [[r["box"] for r in reader if r["scene"] == sid and r.get("zone") == zone]
                 for reader in (a, b)]
        for i, values in enumerate(boxes):
            sizes[i] += len(values)
        overlaps.extend(v for _, _, v in match_boxes(*boxes))
    return {
        "zones": len(keys), "possible": sum(len(s["zones"]) for s in scenes),
        "agree": sum(first[k] == second[k] for k in keys),
        "boxes": sizes, "matches": len(overlaps),
        "mean_iou": sum(overlaps) / len(overlaps) if overlaps else None,
    }


def assess(scenes, site, directory):
    _validate_series(scenes)
    truth, reviews, occupancy = load_reviews(scenes, site, directory)
    ids = [s["id"] for s in scenes]
    berths = berth_transitions(scenes, occupancy)
    predicted = [dict(d, scene=s["id"]) for s in scenes for d in s["detections"]]
    return {
        "boxes": evaluate(truth, predicted, ids, CLASSES, reviews=reviews),
        "boxes_iou_075": evaluate(truth, predicted, ids, CLASSES, 0.75, reviews=reviews),
        "counts": evaluate_changes(truth, predicted, ids, CLASSES, reviews=reviews,
                                   timestamps={s["id"]: s["datetime"] for s in scenes}),
        "berths": berths,
        "persistence": persistence(berths["pairs"]),
        "tank_localization": tank_localization(scenes, truth, reviews),
        "physical_infrastructure_change_accuracy": None,
        "structural_event_recall": None,
        "tanker_classification_accuracy": None,
        "scope": "Repeated static OSM footprints and AI-reviewed hull proxies at one site. "
                 "Independent blinding and a pre-evaluation detector freeze cannot be verified.",
    }
