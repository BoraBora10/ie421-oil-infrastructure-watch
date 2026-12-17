"""Independent synthetic geometry and local quality checks, no network needed."""

import numpy as np
import pytest

from oilwatch.detection import analyze, masks, quality, tanks, vessels
from oilwatch.metrics import iou


def test_native_disc_peak_is_a_pixel_center_not_an_array_index():
    y, x = np.indices((52, 60))
    rgb = np.full((52, 60, 3), 30, dtype=np.uint8)
    rgb[(x - 30)**2 + (y - 21)**2 <= 16] = 255
    valid = np.ones_like(x, dtype=bool)
    detections = tanks(rgb, valid, valid)
    assert len(detections) == 1
    assert detections[0]["box"] == [25.5, 16.5, 35.5, 26.5]
    assert detections[0]["score"] > 0.8
    assert not tanks(rgb, valid, ~valid)
    valid[18:24, 28:32] = False
    assert not tanks(rgb, valid, np.ones_like(valid))


def test_august_7_peak_near_tank_20_uses_continuous_edges():
    # Native peak at col 104, row 111. The independent OSM box has fractional edges.
    reference = [101.968, 107.882, 110.462, 116.351]
    assert iou(reference, [99, 106, 109, 116]) < 0.5
    y, x = np.indices((132, 128))
    rgb = np.full((132, 128, 3), 24, np.uint8)
    rgb[(x - 104)**2 + (y - 111)**2 <= 16] = 240
    valid = np.ones(x.shape, dtype=bool)
    result = tanks(rgb, valid, valid)
    assert iou(reference, result[0]["box"]) == pytest.approx(0.5898305363)


def test_bright_hull_is_not_a_tanker_or_a_pier():
    rgb = np.full((72, 100, 3), 35, np.uint8)
    rgb[10:16, 9:37, 0] = 218
    rgb[30:38, 10:18] = 251  # compact shape
    rgb[47, 30:60] = 200  # thin feature
    valid = np.ones(rgb.shape[:2], bool)
    boxes = vessels(rgb, valid, valid, "West")
    assert len(boxes) == 1
    assert boxes[0]["box"] == [9, 10, 37, 16]
    assert boxes[0]["zone"] == "West" and boxes[0]["type"] == "unknown"
    valid[:20] = False
    assert not vessels(rgb, valid, np.ones_like(valid), "West")


def test_quality_distinguishes_white_tci_from_scl_defects_and_no_data():
    scl = np.arange(12, dtype=np.uint8)[None, :]
    rgb = np.full((1, 12, 3), 32, np.uint8)
    rgb[0, 4] = [255, 60, 70]
    rgb[0, 5] = 255
    rgb[0, 6] = 0
    valid, clipped = masks(rgb, scl)
    assert np.flatnonzero(valid).tolist() == [4, 5]
    assert np.flatnonzero(clipped).tolist() == [4, 5]
    q = quality(rgb, scl, valid, clipped, np.ones_like(valid))
    assert q["scl_counts"] == [1] * 12
    assert q["coverage"] == pytest.approx(2 / 12)
    assert q["clipped"] == 2 and q["white"] == q["black"] == 1
    assert q["unclipped_coverage"] == 0


@pytest.mark.parametrize("code", [0, 1, 2, 3, 7, 8, 9, 10, 11])
def test_low_tile_cloud_cannot_override_local_quality(code):
    site = {
        "tank_area": [[0, 0], [50, 0], [50, 30], [0, 30]],
        "berths": {"West": [[0, 40], [50, 40], [50, 70], [0, 70]],
                   "Outer": [[55, 40], [90, 40], [90, 70], [55, 70]]},
    }
    rgb = np.full((80, 100, 3), 35, np.uint8)
    rgb[50:56, 9:37, 0] = 240
    scl = np.full((80, 100), 6, np.uint8)
    scl[:31, :51] = code
    scl[40:, 55:] = code
    s = analyze(rgb, scl, {"cloud_cover": 0.01}, site)
    assert s["tank_count"] is s["vessel_count"] is None
    assert s["zones"] == {"West": 1, "Outer": None}
    assert len(s["detections"]) == 1
