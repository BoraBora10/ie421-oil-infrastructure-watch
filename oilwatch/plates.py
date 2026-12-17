"""Print figures for the monthly port panel. Only measured zones contribute."""

from collections import Counter
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

from .visuals import HALO, INK, MUTED, PAPER, RULE, TEAL, VESSEL, _dashed_outline, _text


WIDTH = 1800
MARGIN = 36
MONTHS = tuple(f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13))
MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
# The survey covers one, two or three water polygons per port.
COLORS = {0: "#FAFCF9", 1/3: "#B2E3CF", 1/2: "#67C2A9", 2/3: "#187F76", 1: "#0F4350"}


def _observed(scene):
    stamp = datetime.fromisoformat(scene["datetime"].replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("The port atlas needs timezone-aware observations")
    return stamp.astimezone(timezone.utc)


def _positive(site, scene):
    """Count zones containing a box, withholding the whole site if any zone is missing."""
    zones = scene["zones"]
    if zones.keys() != site["berths"].keys() or not 1 <= len(zones) <= 3:
        raise ValueError(f"{site['name']} needs one to three matching zones")
    boxes = Counter(d["zone"] for d in scene["detections"] if d["kind"] == "vessel")
    if boxes != Counter({key: n for key, n in zones.items() if n is not None}):
        raise ValueError(f"{scene['id']}: vessel boxes disagree with zone counts")
    return None if None in zones.values() else sum(n > 0 for n in zones.values())


def _tile(site, scene):
    """Keep 160 × 100 native pixels in every crop, at 3.5 output pixels per input pixel."""
    frame = Image.fromarray(scene["rgb"])
    columns, rows = zip(*(p for zone in site["berths"].values() for p in zone))

    def start(values, length, available):
        pos = round((min(values) + max(values) + 1 - length) / 2)
        pos = max(0, min(pos, available - length))
        if length > available or min(values) < pos or max(values) >= pos + length:
            raise ValueError(f"{site['name']} zones do not fit the fixed atlas scale")
        return pos

    left = start(columns, 160, frame.width)
    top = start(rows, 100, frame.height)
    view = frame.crop((left, top, left + 160, top + 100))
    view = view.resize((560, 350), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(view)

    def project(x, y):
        return round((x - left) * 3.5), round((y - top) * 3.5)

    for zone in site["berths"].values():
        # Zone vertices are pixel indices; detection boxes are pixel edges.
        _dashed_outline(draw, [project(x + 0.5, y + 0.5) for x, y in zone])
    for item in scene["detections"]:
        if item["kind"] != "vessel":
            continue
        x1, y1, x2, y2 = item["box"]
        x, y = project(x1, y1)
        right, bottom = project(x2, y2)
        if not (0 <= x < right <= view.width and 0 <= y < bottom <= view.height):
            raise ValueError(f"{scene['id']}: vessel candidate outside the atlas frame")
        draw.rectangle((x - 1, y - 1, right, bottom), outline=HALO, width=6)
        draw.rectangle((x, y, right - 1, bottom - 1), outline=VESSEL, width=4)
    return view


def _atlas(ports, positives):
    height = ceil((len(ports) + 1) / 3) * 418 + 200
    page = Image.new("RGB", (WIDTH, height), PAPER)
    pen = ImageDraw.Draw(page)
    _text(pen, MARGIN, 48, f"Berth observations at {len(ports)} ports", 48, INK, True)
    _text(pen, WIDTH - MARGIN, 48, "Sentinel-2 L2A   /   10 m pixels", 26, TEAL, True, "rm")
    _text(pen, MARGIN, 105,
          "Each view uses the first sampled date with usable imagery in every surveyed zone at that port.",
          27, MUTED)
    pen.line((MARGIN, 143, WIDTH - MARGIN, 143), RULE, 2)
    sources = []
    years = set()

    def position(i):
        row, col = divmod(i, 3)
        return MARGIN + col * 584, 182 + row * 418

    for i, (site, scenes) in enumerate(ports):
        x, y = position(i)
        _text(pen, x, y, site["name"], 29, INK, True)
        scene = next((s for s, n in zip(scenes, positives[i]) if n is not None), None)
        if scene is None:
            _text(pen, x + 280, y + 195, "No complete observation", 26, MUTED, anchor="mm")
            continue
        day = _observed(scene)
        years.add(day.year)
        stamp = f"{day.day} {MONTH_NAMES[day.month - 1]} {day.year}"
        _text(pen, x + 560, y, stamp, 25, MUTED, anchor="rm")
        page.paste(_tile(site, scene), (x, y + 29))
        sources.append(f"{site['name']} {scene['id']}")

    x, y = position(len(ports))
    _text(pen, x, y, "Map key", 29, INK, True)
    y += 29
    pen.rectangle((x, y, x + 559, y + 349), INK)
    _dashed_outline(pen, [(x + 32, y + 46), (x + 104, y + 46), (x + 104, y + 84), (x + 32, y + 84)])
    _text(pen, x + 136, y + 65, "Surveyed berth zone", 27, "white")
    pen.rectangle((x + 32, y + 117, x + 104, y + 155), outline=VESSEL, width=4)
    _text(pen, x + 136, y + 136, "Vessel candidate", 27, "white")
    pen.line((x + 32, y + 197, x + 528, y + 197), MUTED, width=2)
    pen.line([(x + 32, y + 235), (x + 32, y + 248), (x + 207, y + 248), (x + 207, y + 235)], "white", width=4)
    _text(pen, x + 230, y + 242, "500 m", 26, "white")
    _text(pen, x + 528, y + 242, "North up", 26, "white", anchor="rm")
    _text(pen, x + 32, y + 305, "Each crop spans 1.60 × 1.00 km.", 26, "#C8E3DF")
    _text(pen, MARGIN, height - 30, "Fixed structures can trigger boxes. Vessel type and cargo are unknown.", 23, MUTED)
    credit = "Contains modified Copernicus Sentinel data (" + ", ".join(map(str, sorted(years))) + ")"
    if years:
        _text(pen, WIDTH - MARGIN, height - 30, credit, 23, MUTED, anchor="rm")
    return page, sources


def _cell(draw, x, y, width, height, fraction):
    if fraction is None:
        draw.rectangle((x, y, x + width, y + height), "#D1D7DA")
        draw.line((x + 7, y + height - 5, x + width - 7, y + 5), "#89979D", width=3)
    else:
        draw.rectangle((x, y, x + width, y + height), COLORS[fraction],
                       outline=RULE if not fraction else None, width=2)


def _panel(ports, positives):
    step = 53
    end = 294 + len(ports) * step
    page = Image.new("RGB", (WIDTH, end + 150), PAPER)
    pen = ImageDraw.Draw(page)
    n = sum(v is not None for row in positives for v in row)
    _text(pen, MARGIN, 48, "Berth detections by month", 48, INK, True)
    _text(pen, WIDTH - MARGIN, 48, f"{n} / {len(ports) * 24} port-months complete", 27, TEAL, True, "rm")
    _text(pen, MARGIN, 105,
          "Numbers count zones with at least one vessel candidate. Color shows their share of the surveyed zones.",
          26, MUTED)
    for i, value in enumerate(COLORS):
        x = MARGIN + i * 202
        _cell(pen, x, 149, 54, 34, value)
        _text(pen, x + 69, 166, f"{value:.0%}", 25, INK, True)
    _cell(pen, 1065, 149, 54, 34, None)
    _text(pen, 1138, 166, "Incomplete zone coverage", 25, INK)

    def center(j):
        return 355 + j * 53 + (19 if j >= 12 else 0)

    for first, year in ((0, "2023"), (12, "2024")):
        _text(pen, (center(first) + center(first + 11)) / 2, 226, year, 28, TEAL, True, "mm")
        pen.line((center(first) - 24, 246, center(first + 11) + 24, 246), TEAL, 2)
    for j, month in enumerate(MONTH_NAMES * 2):
        _text(pen, center(j), 270, month[0], 24, MUTED, True, "mm")
    _text(pen, MARGIN, 270, "Port", 24, MUTED, True)
    _text(pen, 274, 270, "Zones", 23, MUTED, True, "mm")
    _text(pen, WIDTH - MARGIN, 270, "Complete", 23, MUTED, True, "rm")
    for i, (site, _) in enumerate(ports):
        y = 294 + i * step
        total = len(site["berths"])
        _text(pen, MARGIN, y + 23, site["name"], 25, INK, True)
        _text(pen, 274, y + 23, total, 25, MUTED, anchor="mm")
        for j, count in enumerate(positives[i]):
            x = center(j)
            fraction = count / total if count is not None else None
            _cell(pen, x - 24, y, 48, 47, fraction)
            if count is not None:
                _text(pen, x, y + 23, count, 24, "white" if fraction > 0.5 else INK, True, "mm")
        complete = sum(v is not None for v in positives[i])
        _text(pen, WIDTH - MARGIN, y + 23, f"{complete} / 24", 25, INK, anchor="rm")
    pen.line((MARGIN, end + 10, WIDTH - MARGIN, end + 10), RULE, 2)
    _text(pen, MARGIN, end + 45, "Ports observed", 24, INK, True)
    for j, column in enumerate(zip(*positives)):
        _text(pen, center(j), end + 45, sum(v is not None for v in column), 23, INK, True, "mm")
    _text(pen, MARGIN, end + 103, "One image per port per month. Each zone needs 95% usable coverage.", 23, MUTED)
    _text(pen, WIDTH - MARGIN, end + 103, "Contains modified Copernicus Sentinel data (2023, 2024)",
          23, MUTED, anchor="rm")
    return page


def render_network(ports, out):
    """Write the two plates from the same ordered monthly records and fixed geometry."""
    positives = []
    for site, scenes in ports:
        if tuple(_observed(s).strftime("%Y-%m") for s in scenes) != MONTHS:
            raise ValueError(f"{site['name']} requires one image per month in 2023–24")
        positives.append([_positive(site, s) for s in scenes])
    if not positives:
        raise ValueError("No ports to render")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    atlas, sources = _atlas(ports, positives)
    metadata = PngInfo()
    metadata.add_text("OilWatchScenes", "\n".join(sources))
    atlas.save(out / "atlas.png", pnginfo=metadata, compress_level=4)
    _panel(ports, positives).save(out / "panel.png", compress_level=4)
