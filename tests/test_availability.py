import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from oilwatch.availability import _estimate_shift, _paired_support, _support, audit_availability
from oilwatch.detection import analyze


def view(light):
    return {
        "rgb": np.repeat(light[:, :, None], 3, axis=2),
        "valid": np.ones(light.shape, dtype=bool),
        "clipped": np.zeros(light.shape, dtype=bool),
    }


@pytest.mark.parametrize("dx, dy", [(0, 0), (2, -1), (-1, 2)])
def test_relative_registration_known_translation_with_brightness_offset(dx, dy):
    a = np.random.default_rng(42).integers(20, 210, (96, 96), dtype=np.uint8)
    b = np.roll(a, (dy, dx), axis=(0, 1)) + 17
    anchor = view(a)
    estimate = _estimate_shift(anchor, view(b), anchor["valid"])
    assert estimate["status"] == "reliable"
    assert estimate["dx_px"] == pytest.approx(dx, abs=0.03)
    assert estimate["dy_px"] == pytest.approx(dy, abs=0.03)
    assert estimate["median_ncc"] == pytest.approx(1)


def test_subpixel_refinement_on_smooth_synthetic_texture():
    light = gaussian_filter(np.random.default_rng(421).normal(110, 45, (96, 96)), sigma=1)
    anchor = view(light)
    moving = view(shift(light, (-0.25, 0.4), mode="reflect"))
    estimate = _estimate_shift(anchor, moving, anchor["valid"])
    assert estimate["dx_px"] == pytest.approx(0.4, abs=0.08)
    assert estimate["dy_px"] == pytest.approx(-0.25, abs=0.08)


def test_low_texture_periodic_patterns_and_insufficient_support_are_uncertain():
    flat = view(np.full((96, 96), 90, np.uint8))
    checks = view((np.indices((96, 96)).sum(axis=0) % 2 * 200).astype(np.uint8))
    noise = view(np.random.default_rng(42).integers(20, 210, (96, 96), dtype=np.uint8))
    noise["valid"][:80] = False
    for image in (flat, checks, noise):
        result = _estimate_shift(image, image, image["valid"])
        assert result["status"] == "uncertain"
        assert result["shift_px"] is None


def test_search_boundary_or_conflicting_patch_shifts_are_not_reported_as_alignment():
    a = np.random.default_rng(7).integers(20, 210, (128, 128), dtype=np.uint8)
    anchor = view(a)
    boundary = np.roll(a, 3, axis=1)
    mixed = np.roll(a, 2, axis=1)
    mixed[64:] = np.roll(a[64:], -2, axis=1)
    for moving in (boundary, mixed):
        estimate = _estimate_shift(anchor, view(moving), anchor["valid"])
        assert estimate["status"] == "uncertain"
        assert estimate["dx_px"] is estimate["dy_px"] is None


def test_mutual_ring_checks_same_pixels_in_both_views_and_each_quadrant():
    a, b = [view(np.zeros((40, 40))) for _ in range(2)]
    box = [15.5, 15.5, 25.5, 25.5]
    y, x = np.indices((40, 40)) - 20
    # Clipping restricted to the center always fails the original strict rule.
    a["clipped"][20, 20] = True
    result = _support(box, [a, b])
    assert not result["strict"] and result["ring_supported"]
    assert result["ring_fraction"] == 1
    # Each date loses a different part of a quadrant, jointly most of it.
    a["clipped"] |= (x > 0) & (y > 0) & (y <= 3)
    b["clipped"] |= (x > 0) & (y > 3)
    assert _support(box, [a])["ring_supported"]
    assert _support(box, [b])["ring_supported"]
    joint = _support(box, [a, b])
    assert joint["ring_fraction"] >= 0.75 and not joint["ring_supported"]
    b["valid"][20, 20] = False
    assert _support(box, [b])["ring_fraction"] is None


def test_review_support_never_releases_a_suppressed_candidate_or_bridges_gaps():
    before, after = [view(np.zeros((40, 40))) for _ in range(2)]
    before.update(id="a", tank_count=1, detections=[{"kind": "tank", "box": [15, 15, 25, 25]}])
    after.update(id="b", tank_count=0, detections=[])
    before["clipped"][20, 20] = True
    unavailable = dict(after, tank_count=None, id="c")
    report = _paired_support([(before, after), (after, unavailable), (unavailable, before)])
    assert report["eligible_pairs"] == report["suppressed"] == report["ring_supported"] == 1
    assert report["strict"] == 0 and report["skipped_pairs"] == 2
    assert report["per_pair"][0]["events"][0]["suppressed"]


def test_polygon_perturbation_separates_count_from_coverage_and_keeps_original_intact():
    site = {
        "tank_area": [[15, 5], [35, 5], [35, 30], [15, 30]],
        "berths": {"B": [[45, 35], [54, 35], [54, 54], [45, 54]]},
    }
    rgb = np.full((64, 64, 3), 32, np.uint8)
    y, x = np.indices((64, 64))
    rgb[(x - 15)**2 + (y - 15)**2 <= 16] = 180
    scl = np.full((64, 64), 5, np.uint8)
    scl[35:55, 44] = 9
    clear = analyze(rgb, scl, {"id": "a"}, site)
    cloud = analyze(rgb, np.full_like(scl, 9), {"id": "b"}, site)
    report = audit_availability([clear, cloud], site)
    directions = report["polygon_sensitivity"]["directions"]
    assert directions["east"]["tank"]["count_changed"] == 1
    assert directions["west"]["vessel"]["newly_excluded"] == 1
    assert directions["west"]["vessel"]["count_changed"] == 0
    assert report["registration"]["skipped"] == 1
    assert report["registration"]["max_shift_px"] is None
    assert report["support"]["boxes"] == report["support"]["strict"] == 1
    assert clear["tank_count"] == 1 and clear["zones"]["B"] == 0
    assert site["tank_area"][0] == [15, 5]
    json.dumps(report, allow_nan=False)
