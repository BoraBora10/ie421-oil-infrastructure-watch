"""Publication figures on the native, north-up Sentinel-2 crop.

All boxes use half-open pixel coordinates. Only the display is enlarged.
"""

from collections import Counter
from datetime import datetime
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo


PAPER = "#F7F7F2"
INK = "#122F39"
MUTED = "#425C64"
TEAL = "#00695E"
RULE = "#B9CAC7"
TANK = "#60FFD2"
VESSEL = "#FFCB52"
REVIEW = "#FA8DCA"
HALO = "#10292E"
MARGIN = 56
LIMITS = "Large hulls only. Type, cargo, identity and capacity unknown."


def _check_counts(scene, site):
    """No map or time series may report a value that contradicts its boxes."""
    detections = scene["detections"]
    height, width = scene["rgb"].shape[:2]
    boxes = [tuple(item["box"]) for item in detections]
    if len(set(boxes)) != len(boxes):
        raise ValueError(f"{scene['id']}: duplicate boxes cannot be distinguished on the map")
    if any(not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height) for x1, y1, x2, y2 in boxes):
        raise ValueError(f"{scene['id']}: detection outside the crop")
    if any(d["kind"] not in {"tank", "vessel"} for d in detections):
        raise ValueError(f"{scene['id']}: unexpected detection class")
    tanks = sum(d["kind"] == "tank" for d in detections)
    if tanks != (scene["tank_count"] if scene["tank_count"] is not None else 0):
        raise ValueError(f"{scene['id']}: tank boxes and count disagree")
    zones = scene["zones"]
    if zones.keys() != site["berths"].keys():
        raise ValueError(f"{scene['id']}: counts must cover every berth zone")
    vessels = Counter(d["zone"] for d in detections if d["kind"] == "vessel")
    observed = {name: n for name, n in zones.items() if n is not None}
    if vessels != Counter(observed):
        raise ValueError(f"{scene['id']}: vessel boxes and berth counts disagree")
    expected = sum(observed.values()) if len(observed) == len(zones) else None
    if scene["vessel_count"] != expected:
        raise ValueError(f"{scene['id']}: vessel total must agree with all berth zones")


@lru_cache(maxsize=None)
def _font(size, bold):
    # Read font resources directly without initializing a plotting backend.
    package = find_spec("matplotlib")
    if package and package.origin:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        path = Path(package.origin).parent / "mpl-data" / "fonts" / "ttf" / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def _text(draw, x, y, label, size=24, color=INK, bold=False, anchor="lm"):
    draw.text((x, y), str(label), fill=color, font=_font(size, bold), anchor=anchor)


def _time(scene):
    return datetime.fromisoformat(scene["datetime"].replace("Z", "+00:00"))


def _source(draw, width, y, scenes):
    years = ", ".join(str(y) for y in sorted({_time(s).year for s in scenes}))
    _text(draw, MARGIN, y, f"Contains modified Copernicus Sentinel data ({years})", 19, MUTED)
    _text(draw, width - MARGIN, y, "Sentinel-2 L2A   /   True color   /   10 m per pixel", 19, MUTED, anchor="rm")


def _dashed_outline(draw, points):
    """Outline the analysis zones with a dashed stroke that survives bright roofs."""
    for a, b in zip(points, points[1:] + points[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max(1.0, np.hypot(dx, dy))
        for start in range(0, int(length), 17):
            segment = [(a[0] + dx * t / length, a[1] + dy * t / length)
                       for t in (start, min(start + 10, length))]
            draw.line(segment, HALO, width=4)
            draw.line(segment, "white", width=2)


def _berth_labels(draw, zones, height, counts=None):
    """Use fixed leaders in the open water below the three search polygons."""
    if not zones:
        return
    anchors = {name: max(points, key=lambda p: p[1]) for name, points in zones.items()}
    baseline = (max(y for x, y in anchors.values()) + height) // 2
    for name, (x, y) in anchors.items():
        label = name
        if counts is not None:
            value = counts[name] if counts[name] is not None else "N/A"
            label = f"{name}  {value}"
        half = round(_font(19, True).getlength(label) / 2) + 9
        draw.line((x, y, x, baseline), HALO, width=4)
        draw.line((x, y, x, baseline), "white", width=2)
        draw.rounded_rectangle((x - half, baseline - 17, x + half, baseline + 17),
                               4, HALO, "white", width=1)
        _text(draw, x, baseline, label, 19, "white", True, "mm")


def _map(scene, site, width, height, berth_crop=None, *, show_zone_counts=False):
    rgb = scene["rgb"]
    valid = scene["valid"]
    left, top = 0, 0
    if berth_crop:
        left, top, right, bottom = berth_crop
        rgb = rgb[top:bottom, left:right]
        valid = valid[top:bottom, left:right]
    sx, sy = width / rgb.shape[1], height / rgb.shape[0]
    image = Image.fromarray(rgb).resize((width, height), Image.Resampling.NEAREST)
    if not np.all(valid):
        mask = Image.fromarray(~valid).resize(image.size, Image.Resampling.NEAREST)
        hatch = Image.blend(image, Image.new("RGB", image.size, HALO), 0.55)
        pattern = ImageDraw.Draw(hatch, "RGBA")
        for x in range(-height, width, 14):
            pattern.line((x, height, x + height, 0), (255, 255, 255, 110), width=2)
        image.paste(hatch, mask=mask)
    draw = ImageDraw.Draw(image)

    def project(points):
        return [(round((x - left) * sx), round((y - top) * sy)) for x, y in points]

    def bounds(record):
        x1, y1, x2, y2 = record["box"]
        (x1, y1), (x2, y2) = project([(x1, y1), (x2, y2)])
        return x1, y1, x2 - 1, y2 - 1

    def region_outline(points):
        # Regions are traced through pixel indices, unlike box boundaries.
        return project([(x + 0.5, y + 0.5) for x, y in points])

    if not berth_crop:
        _dashed_outline(draw, region_outline(site["tank_area"]))
    zones = {name: region_outline(points) for name, points in site["berths"].items()}
    for points in zones.values():
        _dashed_outline(draw, points)
    for detection in scene["detections"]:
        if berth_crop and detection["kind"] != "vessel":
            continue
        box = bounds(detection)
        x1, y1, x2, y2 = box
        color = TANK if detection["kind"] == "tank" else VESSEL
        stroke = 2 if detection["kind"] == "tank" else 3
        draw.rectangle((x1 - 1, y1 - 1, x2 + 1, y2 + 1), outline=HALO, width=stroke + 2)
        draw.rectangle(box, outline=color, width=stroke)
    counts = scene["zones"] if berth_crop or show_zone_counts else None
    _berth_labels(draw, zones, height, counts)
    if berth_crop:
        return image
    for change in scene["changes"]:
        x1, y1, x2, y2 = bounds(change)
        box = (x1 - 5, y1 - 5, x2 + 5, y2 + 5)
        draw.rectangle(box, outline=HALO, width=4)
        draw.rectangle((x1 - 4, y1 - 4, x2 + 4, y2 + 4), outline=REVIEW, width=2)
        if change["kind"] != "appearance":
            sign = "+" if change["kind"] == "appeared" else "-"
            draw.text(((x1 + x2) // 2, (y1 + y2) // 2), sign, fill=REVIEW,
                      font=_font(22, True), anchor="mm", stroke_width=2, stroke_fill=HALO)
    return image


def _key(draw, x, y, label, style):
    box = (x, y - 12, x + 33, y + 12)
    draw.rectangle(box, HALO)
    if style == "zones":
        draw.line((x + 4, y, x + 13, y), "white", 2)
        draw.line((x + 20, y, x + 29, y), "white", 2)
    elif style == "mask":
        for i in range(4, 29, 8):
            draw.line((x + i - 4, y + 9, x + i + 4, y - 9), RULE, 2)
    else:
        draw.rectangle((x + 5, y - 7, x + 28, y + 7), outline=style, width=2)
    _text(draw, x + 46, y, label, 22)
    return x + 46 + round(_font(22, False).getlength(label)) + 41


def _counts(scene):
    def display(total, noun):
        if total is None:
            return f"{noun} total unavailable"
        return f"{total} {noun} candidate" + ("" if total == 1 else "s")

    if scene["tank_count"] is None and scene["vessel_count"] is None:
        return "Insufficient clear pixels for totals"
    return display(scene["tank_count"], "tank") + "   /   " + display(scene["vessel_count"], "vessel")


def _comparison(scenes, site, baseline):
    """Use identical scale, orientation and RGB mapping for every date."""
    pair = len(scenes) == 2
    panel = 1080 if pair else 1700
    gap = 32
    width = MARGIN * 2 + (panel * 2 + gap if pair else panel)
    h, w = scenes[0]["rgb"].shape[:2]
    height = round(panel * h / w)
    map_y = 277
    bottom = map_y + height
    changes = {change["kind"] for scene in scenes for change in scene["changes"]}
    canvas = Image.new("RGB", (width, bottom + (199 if changes else 158)), PAPER)
    draw = ImageDraw.Draw(canvas)

    _text(draw, MARGIN, 54, f"SENTINEL-2    /    {site['location'].upper()}", 22, TEAL, True)
    _text(draw, MARGIN - 2, 116, site["name"], 50, INK, True)
    # Draw the scale outside the crop so it cannot obscure a detection.
    end = width - MARGIN - 104
    meters = next((d for d in [1000, 500, 200, 100, 50, 20, 10] if d <= w * 2), 10)
    start = end - round(meters * panel / (w * 10))
    draw.line((start, 121, start, 134, end, 134, end, 121), INK, width=3)
    _text(draw, (start + end) // 2, 103, f"{meters} m", 21, INK, True, "mm")
    north_x = width - MARGIN - 20
    _text(draw, north_x, 81, "N", 20, INK, True, "mm")
    draw.polygon([(north_x, 99), (north_x - 12, 135), (north_x, 128), (north_x + 12, 135)], fill=INK)
    draw.line((MARGIN, 166, width - MARGIN, 166), RULE, width=2)
    for i, scene in enumerate(scenes):
        left = MARGIN + i * (panel + gap)
        when = _time(scene)
        role = ["BEFORE", "AFTER"][i] if pair else "ACQUISITION"
        _text(draw, left, 196, f"{role}   /   {when:%H:%M} UTC", 19, TEAL, True)
        _text(draw, left, 237, when.strftime("%d %b %Y"), 34, INK, True)
        _text(draw, left + panel, 237, _counts(scene), 25, INK, anchor="rm")
        canvas.paste(_map(scene, site, panel, height, show_zone_counts=not pair), (left, map_y))

    x = MARGIN
    for label, style in [("Tank candidate", TANK), ("Large vessel candidate", VESSEL),
                         ("Search area", "zones"), ("Masked pixels", "mask")]:
        x = _key(draw, x, bottom + 43, label, style)
    if changes:
        note = f"Detection mismatch vs. {baseline:%d %b %Y}   /   + new,  - missing. Physical change unconfirmed."
        _key(draw, MARGIN, bottom + 88, note, REVIEW)
    _text(draw, width - MARGIN, bottom + 43, LIMITS, 19, MUTED, anchor="rm")
    draw.line((MARGIN, canvas.height - 78, width - MARGIN, canvas.height - 78), RULE, width=2)
    _source(draw, width, canvas.height - 40, scenes)
    return canvas


def _timeline(scenes, site):
    """Map actual observation instants to readable count columns using leader lines."""
    times = [_time(s) for s in scenes]
    duration = (times[-1] - times[0]).total_seconds()
    left = 370
    width = max(1600, left + MARGIN + len(times) * 144)
    step = (width - MARGIN - left) / len(times)
    centers = [round(left + (i + 0.5) * step) for i in range(len(times))]
    zones = list(site["berths"])
    bottom = 589 + 81 * len(zones)
    canvas = Image.new("RGB", (width, bottom + 179), PAPER)
    draw = ImageDraw.Draw(canvas)
    _text(draw, MARGIN, 55, f"{site['name'].upper()}    /    {site['location'].upper()}", 21, TEAL, True)
    _text(draw, MARGIN - 2, 118, "Tank and vessel detections", 48, INK, True)
    _text(draw, width - MARGIN, 118, f"{len(times)} observations", 26, MUTED, anchor="rm")
    draw.line((MARGIN, 167, width - MARGIN, 167), RULE, width=2)

    # An elapsed-time ruler shows sparse sampling. The matrix below retains
    # the exact dates and leaves room for scenes only a few hours apart.
    _text(draw, MARGIN, 228, "Observation time", 23, INK, True)
    _text(draw, MARGIN, 263, "UTC", 20, MUTED)
    draw.line((centers[0], 228, centers[-1], 228), MUTED, width=2)
    for x, when in zip(centers, times):
        fraction = (when - times[0]).total_seconds() / duration if duration else 0
        tick = round(centers[0] + fraction * (centers[-1] - centers[0]))
        draw.line((tick, 228, tick, 243, x, 298, x, 306), RULE, width=2)
        draw.ellipse((tick - 7, 221, tick + 7, 235), TEAL)
        _text(draw, x, 332, when.strftime("%d %b"), 24, INK, True, "mm")
        _text(draw, x, 367, when.year, 20, MUTED, anchor="mm")

    rows = [("Tank candidates", [s["tank_count"] for s in scenes]),
            ("Vessel candidates", [s["vessel_count"] for s in scenes])]
    rows.extend((f"{name} zone", [s["zones"][name] for s in scenes]) for name in zones)
    for i, (name, counts) in enumerate(rows):
        y = 444 + i * 92 if i < 2 else 625 + (i - 2) * 81
        _text(draw, MARGIN if i < 2 else MARGIN + 26, y, name, 24 if i < 2 else 22, INK, i < 2)
        for x, n in zip(centers, counts):
            x1, x2 = round(x - step / 2) + 4, round(x + step / 2) - 4
            fill = "#CFEBE1" if i == 0 else ("#FFD983" if i == 1 else "#FFEDC1")
            if n is None or n == 0:
                fill = "#DFE5E5" if n is None else "#EBEFEC"
            draw.rectangle((x1, y - 36, x2, y + 36), fill)
            _text(draw, x, y, n if n is not None else "N/A", 30 if i < 2 else 25,
                  INK if n is not None else MUTED, i < 2, "mm")
    draw.line((MARGIN, bottom + 18, width - MARGIN, bottom + 18), RULE, width=2)
    _text(draw, MARGIN, bottom + 59, "0 = no detection     N/A = insufficient clear pixels", 22, INK, True)
    _text(draw, width - MARGIN, bottom + 59, LIMITS, 21, MUTED, anchor="rm")
    _source(draw, width, bottom + 123, scenes)
    return canvas


def _berth_series(scenes, site):
    """Show only observed positions in identical crops across the sequence."""
    h, w = scenes[0]["rgb"].shape[:2]
    xs, ys = zip(*(p for points in site["berths"].values() for p in points))
    crop = (max(0, min(xs) - 17), max(0, min(ys) - 13),
            min(w, max(xs) + 17), min(h, max(ys) + 24))
    columns = min(3, len(scenes))
    rows = (len(scenes) + columns - 1) // columns
    panel = {1: 1480, 2: 840, 3: 680}[columns]
    height = round(panel * (crop[3] - crop[1]) / (crop[2] - crop[0]))
    gap = 30
    width = 2 * MARGIN + columns * panel + (columns - 1) * gap
    bottom = 174 + rows * (height + 90)
    canvas = Image.new("RGB", (width, bottom + 157), PAPER)
    draw = ImageDraw.Draw(canvas)
    _text(draw, MARGIN, 54, f"{site['name'].upper()}    /    {site['location'].upper()}", 22, TEAL, True)
    _text(draw, MARGIN - 2, 116, "Berth zones over time", 48, INK, True)
    _text(draw, width - MARGIN, 116, LIMITS, 23, MUTED, anchor="rm")
    draw.line((MARGIN, 166, width - MARGIN, 166), RULE, width=2)
    for i, scene in enumerate(scenes):
        row, col = divmod(i, columns)
        left = MARGIN + col * (panel + gap)
        top = 174 + row * (height + 90)
        when = _time(scene)
        _text(draw, left, top + 43, when.strftime("%d %b %Y"), 29, INK, True)
        _text(draw, left + panel, top + 43, when.strftime("%H:%M UTC"), 22, MUTED, anchor="rm")
        canvas.paste(_map(scene, site, panel, height, crop), (left, top + 78))
    x = MARGIN
    for label, style in [("Large vessel candidate", VESSEL), ("Berth zone", "zones"), ("Masked pixels", "mask")]:
        x = _key(draw, x, bottom + 42, label, style)
    _text(draw, width - MARGIN, bottom + 42, "0 = no detection     N/A = insufficient clear pixels", 22, INK, True, "rm")
    draw.line((MARGIN, bottom + 79, width - MARGIN, bottom + 79), RULE, width=2)
    _source(draw, width, bottom + 118, scenes)
    return canvas


def _remove_stale_frames(frames, active_ids):
    """Only prune our own tagged output, never arbitrary PNGs in a shared folder."""
    for path in frames.glob("S2*_L2A.png"):
        if path.stem in active_ids or path.is_symlink() or not path.is_file():
            continue
        if not re.fullmatch(r"S2[ABC]_31UET_\d{8}_\d+_L2A", path.stem):
            continue
        try:
            with Image.open(path, formats=["PNG"]) as image:
                generated = image.info.get("OilWatchScene") == path.stem
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            continue
        if generated:
            path.unlink(missing_ok=True)


def render(scenes, site, out_dir):
    """Write the comparison, count timeline, berth series and annotated frames."""
    if not scenes:
        raise ValueError("No scenes to render")
    for scene in scenes:
        _check_counts(scene, site)
    frames = Path(out_dir) / "frames"
    if frames.is_symlink():
        raise ValueError("The frame directory must not be a symbolic link")
    frames.mkdir(parents=True, exist_ok=True)
    baseline = _time(scenes[0])
    for scene in scenes:
        meta = PngInfo()
        meta.add_text("OilWatchScene", scene["id"])
        frame = _comparison([scene], site, baseline)
        frame.save(frames / f"{scene['id']}.png", pnginfo=meta, compress_level=3)
    pair = [scenes[0], scenes[-1]] if len(scenes) > 1 else scenes
    _comparison(pair, site, baseline).save(Path(out_dir) / "before_after.png", compress_level=3)
    _timeline(scenes, site).save(Path(out_dir) / "timeline.png", compress_level=3)
    _berth_series(scenes, site).save(Path(out_dir) / "berth_series.png", compress_level=3)
    _remove_stale_frames(frames, {scene["id"] for scene in scenes})
