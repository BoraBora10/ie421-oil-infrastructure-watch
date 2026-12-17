"""Development diagnostics for image alignment, polygon sensitivity and review support."""

from itertools import pairwise
from math import ceil, floor, hypot
from statistics import median

import numpy as np
from scipy.ndimage import binary_erosion

from .assessment import tank_stability
from .detection import MIN_COVERAGE, polygon, tanks, vessels


def _patch_shift(template, candidates):
    """Correlate one anchor patch with a 7 × 7 lattice of shifted views."""
    template = template - template.mean()
    candidates = candidates - candidates.mean(axis=0)
    if template.std() < 5:
        return None
    norm = np.sqrt((template**2).sum() * (candidates**2).sum(axis=0))
    scores = np.divide(
        (template[:, None, None] * candidates).sum(axis=0),
        norm, out=np.full((7, 7), -1.0), where=norm > 0,
    )
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    peak = scores[y, x]
    if x in (0, 6) or y in (0, 6) or peak < 0.6:
        return None
    # Exclude neighboring samples on this peak when looking for a competing peak.
    other = scores.copy()
    other[y - 1:y + 2, x - 1:x + 2] = -1
    if peak - other.max() < 0.05:
        return None

    def refine(left, right):
        curvature = left - 2 * peak + right
        return (left - right) / (2 * curvature) if curvature < 0 else 0

    dx = x - 3 + refine(scores[y, x - 1], scores[y, x + 1])
    dy = y - 3 + refine(scores[y - 1, x], scores[y + 1, x])
    return float(dx), float(dy), float(peak)


def _estimate_shift(anchor, scene, area):
    """Estimate image displacement in pixels, positive right and down.

    Every candidate uses identical anchor pixels. The validity erosion excludes
    invalid samples and frame edges over the full ±3 pixel search window.
    """
    fixed = anchor["rgb"].mean(axis=2)
    moving = scene["rgb"].mean(axis=2)
    support = area & anchor["valid"] & binary_erosion(scene["valid"], np.ones((7, 7)))
    windows = np.lib.stride_tricks.sliding_window_view(moving, (7, 7))
    patches = 0
    resolved = []
    for top in range(0, area.shape[0], 32):
        for left in range(0, area.shape[1], 32):
            y, x = np.nonzero(support[top:top + 32, left:left + 32])
            if len(y) < 512:
                continue
            patches += 1
            y, x = y + top, x + left
            estimate = _patch_shift(fixed[y, x], windows[y - 3, x - 3])
            if estimate is not None:
                resolved.append(estimate)
    dx = dy = spread = ncc = None
    inliers = 0
    if resolved:
        dx, dy, ncc = map(median, zip(*resolved))
        residuals = [hypot(x - dx, y - dy) for x, y, _ in resolved]
        spread = median(residuals)
        inliers = sum(distance <= 1 for distance in residuals)
    reliable = inliers >= 3 and inliers >= 0.75 * patches
    return {
        "status": "reliable" if reliable else "uncertain",
        "patches": patches, "resolved_patches": len(resolved), "inliers": inliers,
        "median_ncc": ncc, "spread_px": spread,
        "dx_px": dx if reliable else None, "dy_px": dy if reliable else None,
        "shift_px": hypot(dx, dy) if reliable else None,
    }


def _registration(scenes, site):
    anchor = next((s for s in scenes if s["tank_count"] is not None), None)
    rows = []
    if anchor is not None:
        area = polygon(site["tank_area"], anchor["valid"].shape)
        for scene in scenes:
            if scene is anchor or scene["tank_count"] is None:
                continue
            rows.append({"scene": scene["id"], **_estimate_shift(anchor, scene, area)})
    shifts = [row["shift_px"] for row in rows if row["status"] == "reliable"]
    return {
        "anchor": anchor["id"] if anchor is not None else None,
        "reliable": len(shifts), "uncertain": len(rows) - len(shifts),
        "skipped": sum(s["tank_count"] is None for s in scenes),
        "max_shift_px": max(shifts, default=None), "per_scene": rows,
    }


def _support(box, views):
    """Count the strict footprint and a review-only ring on common pixel coordinates."""
    left, top, right, bottom = box
    roi = (slice(floor(top), ceil(bottom)), slice(floor(left), ceil(right)))
    masked = any(not s["valid"][roi].all() for s in views)
    clipped = any(s["clipped"][roi].any() for s in views)
    x, y = (left + right) / 2, (top + bottom) / 2
    rows, cols = np.mgrid[floor(y) - 7:floor(y) + 8, floor(x) - 7:floor(x) + 8]
    dx, dy = cols + 0.5 - x, rows + 0.5 - y
    radius = np.hypot(dx, dy)
    ring = (radius >= 3.5) & (radius <= 6.5)
    r, c = rows[ring], cols[ring]
    height, width = views[0]["valid"].shape
    covered = (r >= 0) & (r < height) & (c >= 0) & (c < width)
    fraction = None
    supported = False
    if covered.all() and not masked and all(s["valid"][r, c].all() for s in views):
        common = np.logical_and.reduce([~s["clipped"][r, c] for s in views])
        fraction = float(common.mean())
        quadrants = (dx[ring] >= 0).astype(int) + 2 * (dy[ring] >= 0)
        supported = fraction >= 0.75 and all(common[quadrants == q].mean() >= 0.5 for q in range(4))
    return {
        "strict": not masked and not clipped, "masked": masked, "clipped": clipped,
        "ring_supported": supported, "ring_fraction": fraction,
    }


def _totals(records):
    fields = ("strict", "masked", "clipped", "ring_supported")
    return {key: sum(row[key] for row in records) for key in fields}


def _single_view(scenes):
    rows = []
    for scene in scenes:
        if scene["tank_count"] is None:
            continue
        records = [_support(d["box"], [scene]) for d in scene["detections"] if d["kind"] == "tank"]
        rows.append({"scene": scene["id"], "boxes": len(records), **_totals(records)})
    return {"boxes": sum(r["boxes"] for r in rows), **_totals(rows), "per_scene": rows}


def _paired_support(pairs):
    rows = []
    skipped = 0
    for before, after in pairs:
        stability = tank_stability(before, after)
        if stability is None:
            skipped += 1
            continue
        records = [
            {**event, **_support(event["box"], [before, after])}
            for event in stability["unmatched"]
        ]
        rows.append({
            "before": before["id"], "after": after["id"],
            "unmatched": len(records), "suppressed": sum(e["suppressed"] for e in records),
            **_totals(records), "events": records,
        })
    return {
        "eligible_pairs": len(rows), "skipped_pairs": skipped,
        "unmatched": sum(r["unmatched"] for r in rows),
        "suppressed": sum(r["suppressed"] for r in rows), **_totals(rows), "per_pair": rows,
    }


def _perturb(scenes, regions, kind, dx, dy):
    """Translate analysis polygons, holding the image and frozen detector fixed."""
    eligible = excluded = count_diff = geometry_diff = 0
    changes = []
    for scene in scenes:
        if scene[kind + "_count"] is None:
            continue
        rgb, valid = scene["rgb"], scene["valid"]
        for name, points in regions.items():
            eligible += 1
            area = polygon([(x + dx, y + dy) for x, y in points], valid.shape)
            old = [d["box"] for d in scene["detections"]
                   if d["kind"] == kind and d.get("zone", "tank") == name]
            count = None
            if valid[area].mean() < MIN_COVERAGE:
                excluded += 1
            else:
                found = tanks(rgb, valid, area) if kind == "tank" else vessels(rgb, valid, area, name)
                boxes = [d["box"] for d in found]
                if sorted(old) == sorted(boxes):
                    continue
                count = len(boxes)
                count_diff += count != len(old)
                geometry_diff += 1
            changes.append({
                "scene": scene["id"], "region": name, "original": len(old), "shifted": count,
            })
    return {
        "eligible": eligible, "newly_excluded": excluded, "count_changed": count_diff,
        "geometry_changed": geometry_diff, "changes": changes,
    }


def audit_availability(scenes, site):
    """Audit the supplied development dates without adjusting inputs or predictions."""
    directions = {}
    for name, dx, dy in [("west", -1, 0), ("east", 1, 0), ("north", 0, -1), ("south", 0, 1)]:
        directions[name] = {
            "tank": _perturb(scenes, {"tank": site["tank_area"]}, "tank", dx, dy),
            "vessel": _perturb(scenes, site["berths"], "vessel", dx, dy),
        }
    return {
        "support": _single_view(scenes),
        "adjacent": _paired_support(pairwise(scenes)),
        "baseline": _paired_support((scenes[0], s) for s in scenes[1:]),
        "registration": _registration(scenes, site),
        "polygon_sensitivity": {
            "directions": directions,
            "excluded_dates": {
                kind: [s["id"] for s in scenes if s[kind + "_count"] is None]
                for kind in ("tank", "vessel")
            },
        },
        "methodology": {
            "support": (
                "Strict requires every intersected pixel valid and unclipped. Pair totals refer "
                "to unmatched detections. The review-only annulus spans radii 3.5–6.5 px. "
                "The footprint and ring must be valid in every view. At least 75% of ring "
                "pixels and 50% per quadrant must be jointly unclipped. No flags are restored."
            ),
            "registration": (
                "First usable image as anchor. Mean RGB includes clipped silhouettes for geometry. "
                "32 px cells need 512 common valid samples in the tank field across all shifts. "
                "Search ±3 px using normalized cross-correlation. Reject low texture (SD <5), "
                "boundary peaks, NCC <0.60 or margin <0.05 outside the local 3 × 3 peak. "
                "Parabolic peak offsets, then median displacement. Positive right and down. "
                "At least three patches and 75% of all supported cells must agree within 1 px. "
                "Spread is median radial deviation. Relative displacement only, with no correction."
            ),
            "polygon_sensitivity": (
                "Translate polygons one pixel on fixed imagery. Use dates with complete original "
                "counts for each class. Count per tank field or berth. Newly excluded regions "
                "are separate from comparisons with two available counts. Geometry includes "
                "any exact box-set difference. These trials do not measure image displacement."
            ),
        },
    }
