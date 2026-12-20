"""Local, server-free report with independent image and reference layers."""

from base64 import b64encode
from html import escape
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from .assessment import load_reviews, REVIEWED


def series_years(scenes):
    """Label both dashboard and paper from the acquisition years in this run."""
    years = [scene["datetime"][:4] for scene in scenes]
    first, last = min(years), max(years)
    return first if first == last else f"{first}–{last}"


def _png(image):
    buf = BytesIO()
    Image.fromarray(image).save(buf, format="PNG", compress_level=2)
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")


def _view(scene, truth, reviews, occupancy):
    sid = scene["id"]
    # A zone can support an occupancy comparison even if the whole-scene
    # vessel total is unavailable. Preserve explicit zeros as reviewed empty.
    zone_refs = {zone: occupancy.get((sid, zone)) for zone in scene["zones"]}
    refs = []
    for record in truth:
        if record["scene"] != sid:
            continue
        if record["kind"] == "vessel":
            if zone_refs[record["zone"]] is not None:
                refs.append(record)
        elif reviews[sid, record["kind"]] in REVIEWED:
            refs.append(record)
    return {
        "id": sid, "time": scene["datetime"],
        "rgb": _png(scene["rgb"]), "invalid": _png(~scene["valid"]),
        "clipped": _png(scene["clipped"]),
        "boxes": scene["detections"], "refs": refs, "referenceZones": zone_refs,
        "status": {k: reviews[sid, k] for k in ("tank", "vessel")},
        "tanks": scene["tank_count"], "vessels": scene["vessel_count"],
        "zones": scene["zones"], "quality": scene["quality"], "tileCloud": scene["cloud_cover"],
    }


def write_report(path, reports, site, stress):
    series = []
    all_scenes = []
    for name, scenes, folder, transitions, metrics, directory in reports:
        truth, reviews, occupancy = load_reviews(scenes, site, directory)
        all_scenes.extend(scenes)
        series.append({
            "name": name, "years": series_years(scenes), "folder": folder,
            "metrics": metrics, "transitions": transitions,
            "scenes": [_view(s, truth, reviews, occupancy) for s in scenes],
        })
    data = json.dumps({"series": series, "site": site, "stress": stress}, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    years = series_years(all_scenes)
    path.write_text(template.replace("@@YEARS@@", escape(years)).replace("@@SITE@@", escape(site["name"]))
                    .replace("@@LOCATION@@", escape(site["location"])).replace("@@JSON@@", data),
                    encoding="utf-8")
