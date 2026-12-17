"""Deterministic shape baselines on the native 10 m grid. No label inputs."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

# This is support for shape detection, not a probability of a clear acquisition.
MIN_COVERAGE = 0.95


def polygon(points, shape):
    height, width = shape
    image = Image.new("1", (width, height))
    ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    mask = np.asarray(image)
    if not mask.any():
        raise ValueError("Empty analysis region")
    return mask


def masks(rgb, scl):
    # SCL 4/5/6 = vegetation, non-vegetated surface and water. Be conservative
    # with 2 (dark/topographic shadow), 3 (cloud shadow) and 7 (unclassified).
    valid = np.isin(scl, [4, 5, 6]) & rgb.any(axis=2)
    clipped = (rgb == 255).any(axis=2)
    return valid, clipped


def quality(rgb, scl, valid, clipped, region):
    """Report raw pixel counts as well as fractions, including clipped TCI."""
    n = int(region.sum())
    histogram = np.bincount(scl[region], minlength=12).tolist()
    return {
        "pixels": n,
        "scl_counts": histogram,
        "coverage": float(valid[region].mean()),
        "clipped": int(clipped[region].sum()),
        "white": int((rgb[region] == 255).all(axis=1).sum()),
        "black": int((rgb[region] == 0).all(axis=1).sum()),
        "unclipped_coverage": float((valid[region] & ~clipped[region]).mean()),
    }


def _disc_response(rgb, valid):
    """Score a bright circular interior against a narrow ring outside the roof."""
    y, x = np.mgrid[-7:8, -7:8]
    radius = np.hypot(y, x)
    disc = (radius <= 3.8).astype(np.float32)
    ring = ((radius >= 5.2) & (radius <= 6.7)).astype(np.float32)
    disc /= disc.sum()
    ring /= ring.sum()
    # The TCI is display RGB. Use clipped interiors only as a silhouette.
    light = rgb.astype(np.float32).mean(axis=2) / 255
    support = fftconvolve(valid.astype(np.float32), disc + ring, mode="same")
    response = fftconvolve(light * valid, disc - ring, mode="same")
    response[support < 1.96] = 0
    return response


def tanks(rgb, valid, area):
    response = _disc_response(rgb, valid)
    peaks = (response > 0.21) & (response == ndi.maximum_filter(response, size=17))
    result = []
    height, width = area.shape
    for row, col in np.argwhere(peaks & area):
        # FFT peak indices address pixel centers. Box boundaries use continuous
        # pixel-edge coordinates, just like the projected reference footprints.
        x, y = float(col) + 0.5, float(row) + 0.5
        if x < 5 or y < 5 or x + 5 > width or y + 5 > height:
            continue
        result.append({
            "kind": "tank",
            "box": [x - 5, y - 5, x + 5, y + 5],
            "score": round(float(response[row, col]), 4),
        })
    return result


def vessels(rgb, valid, region, name):
    """Find elongated, high-contrast hull candidates in a surveyed berth zone."""
    # Use the brightest channel so a red or green deck need not be white.
    light = rgb.max(axis=2).astype(np.float32)
    background = float(np.median(light[region & valid]))
    foreground = region & valid & (light > background + 37)
    # Suppress thin mooring lines. Closing reconnects small gaps in the deck.
    foreground = ndi.binary_opening(foreground, structure=np.ones((2, 2)))
    foreground = ndi.binary_closing(foreground, iterations=1) & region & valid
    labels, _ = ndi.label(foreground, structure=np.ones((3, 3)))
    result = []
    for index, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        points = np.argwhere(labels[ys, xs] == index)
        if len(points) < 32:
            continue
        centered = points - points.mean(axis=0)
        axes = np.linalg.eigh(centered.T @ centered).eigenvectors
        projected = centered @ axes
        beam, length = np.ptp(projected, axis=0) + 1
        # Short pier attachments can inflate the maximum width. Test the bulk
        # of the component while retaining its full extent in the output box.
        lo, hi = np.percentile(projected[:, 0], [5, 95])
        core_width = hi - lo + 1
        if not (14 <= length <= 44 and 2 <= core_width <= 10 and length >= 2.4 * core_width):
            continue
        result.append({
            "kind": "vessel",
            "zone": name,
            "box": [xs.start, ys.start, xs.stop, ys.stop],
            "score": round(float(len(points) / (length * beam)), 4),
            "type": "unknown",
        })
    return result


def analyze(rgb, scl, meta, site):
    valid, clipped = masks(rgb, scl)
    regions = {"crop": np.ones_like(valid), "tank": polygon(site["tank_area"], scl.shape)}
    regions.update({k: polygon(v, scl.shape) for k, v in site["berths"].items()})
    stats = {k: quality(rgb, scl, valid, clipped, mask) for k, mask in regions.items()}
    detections = []
    tank_count = None
    if stats["tank"]["coverage"] >= MIN_COVERAGE:
        detections = tanks(rgb, valid, regions["tank"])
        tank_count = len(detections)
    zones = {}
    for name in site["berths"]:
        if stats[name]["coverage"] < MIN_COVERAGE:
            zones[name] = None
            continue
        boxes = vessels(rgb, valid, regions[name], name)
        zones[name] = len(boxes)
        detections.extend(boxes)
    total = None if None in zones.values() else sum(zones.values())
    return {
        **meta, "rgb": rgb, "valid": valid, "clipped": clipped, "quality": stats,
        "coverage": stats["crop"]["coverage"], "tank_coverage": stats["tank"]["coverage"],
        "detections": detections, "zones": zones, "tank_count": tank_count,
        "vessel_count": total, "changes": [],
    }
