"""Prevent mismatches among the overlay, legend, zone counts and timeline."""

import numpy as np
import pytest
from PIL import Image, ImageColor

from oilwatch import visuals


@pytest.fixture
def site():
    return {
        "tank_area": [[2, 2], [110, 2], [110, 50], [2, 50]],
        "berths": {
            "West": [[10, 60], [48, 60], [48, 85], [10, 85]],
            "Inner": [[65, 60], [110, 60], [110, 85], [65, 85]],
        },
    }


@pytest.fixture
def scene():
    return {
        "id": "test",
        "rgb": np.zeros((120, 120, 3), np.uint8),
        "valid": np.ones((120, 120), bool),
        "tank_count": 2,
        "vessel_count": 1,
        "zones": {"West": 1, "Inner": 0},
        "detections": [
            {"kind": "tank", "box": [10, 10, 20, 20]},
            {"kind": "tank", "box": [40, 20, 50, 30]},
            {"kind": "vessel", "zone": "West", "box": [15, 65, 42, 75]},
        ],
        "changes": [],
    }


def test_each_box_on_map_matches_scaled_half_open_coordinates(scene, site):
    visuals._check_counts(scene, site)
    image = visuals._map(scene, site, 480, 480)
    for item in scene["detections"]:
        x1, y1, x2, y2 = (coord * 4 for coord in item["box"])
        color = ImageColor.getrgb(visuals.TANK if item["kind"] == "tank" else visuals.VESSEL)
        assert image.getpixel((x1, y1)) == color
        assert image.getpixel((x2 - 1, y2 - 1)) == color
        assert image.getpixel((x2, y2)) != color
        assert image.getpixel(((x1 + x2) // 2, (y1 + y2) // 2)) == (0, 0, 0)


def test_pixel_center_tank_box_retains_fractional_edges_when_scaled(scene, site):
    scene["detections"][0]["box"] = [10.5, 10.5, 20.5, 20.5]
    image = visuals._map(scene, site, 500, 497)
    color = ImageColor.getrgb(visuals.TANK)
    # Scale each continuous edge first, round to the nearest edge on the new
    # grid, then subtract one only at the exclusive right and bottom bounds.
    assert image.getpixel((44, 43)) == color
    assert image.getpixel((84, 84)) == color
    assert image.getpixel((43, 43)) != color
    assert image.getpixel((84, 85)) != color
    assert image.getpixel((85, 84)) != color


@pytest.mark.parametrize("changes", [
    {"tank_count": 36},
    {"tank_count": None},
    {"vessel_count": 2},
    {"zones": {"West": 0, "Inner": 1}},
    {"zones": {"West": 1, "Inner": None}},
    {"zones": {"West": 1}},
])
def test_invalid_totals_fail_before_any_output(scene, site, changes):
    # Validation runs across every scene before creating an output directory.
    with pytest.raises(ValueError):
        visuals.render([scene, {**scene, **changes}], site, None)


@pytest.mark.parametrize("hidden_box", [[10, 10, 20, 20], [-30, 10, -20, 20]])
def test_overlapping_exact_duplicate_or_offscreen_box_is_not_counted(scene, site, hidden_box):
    scene["detections"][1]["box"] = hidden_box
    with pytest.raises(ValueError):
        visuals._check_counts(scene, site)


def test_partial_coverage_preserves_observed_zone_but_withholds_total(scene, site):
    scene["zones"]["Inner"] = None
    scene["vessel_count"] = None
    visuals._check_counts(scene, site)
    assert "unavailable" in visuals._counts(scene)
    crop = visuals._map(scene, site, 600, 360, (5, 55, 105, 115))
    assert crop.getpixel((60, 60)) == ImageColor.getrgb(visuals.VESSEL)


def test_shorter_rerun_prunes_only_previously_generated_frames(scene, site, tmp_path):
    site.update(name="Test terminal", location="Test location")
    first = dict(scene, id="S2A_31UET_20240429_0_L2A", datetime="2024-04-29T10:56:00Z")
    last = dict(scene, id="S2B_31UET_20250412_0_L2A", datetime="2025-04-12T10:56:00Z")
    visuals.render([first, last], site, tmp_path)
    frames = tmp_path / "frames"
    stale = frames / f"{first['id']}.png"
    assert stale.is_file()
    unrelated = frames / "S2C_31UET_20250918_0_L2A.png"
    Image.new("RGB", (4, 4), "white").save(unrelated)
    original = unrelated.read_bytes()
    (frames / "notes.txt").write_text("Keep this file")

    visuals.render([last], site, tmp_path)
    assert not stale.exists()
    assert (frames / f"{last['id']}.png").is_file()
    assert unrelated.read_bytes() == original
    assert (frames / "notes.txt").read_text() == "Keep this file"
