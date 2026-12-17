"""The report plates must distinguish missing observations, zeros and detections."""

import numpy as np
from PIL import Image, ImageColor
import pytest

from oilwatch.plates import COLORS, MONTHS, _positive, render_network


SITE = {
    "slug": "sample",
    "name": "Sample",
    "berths": {
        "A": [[25, 40], [55, 40], [55, 57], [25, 57]],
        "B": [[83, 32], [115, 32], [115, 49], [83, 49]],
    },
}


def _scene(month, zones, boxes):
    return {
        "id": month, "datetime": month + "-14T09:30:00Z",
        "rgb": np.zeros((100, 160, 3), dtype=np.uint8),
        "zones": zones, "detections": boxes,
    }


def test_first_complete_date_and_fraction_of_positive_zones(tmp_path):
    # February is a valid zero. March has two candidates but only one positive zone.
    scenes = [_scene(month, {"A": 0, "B": 0}, []) for month in MONTHS]
    scenes[0]["zones"]["A"] = None
    scenes[2] = _scene(MONTHS[2], {"A": 0, "B": 2}, [
        {"kind": "vessel", "zone": "B", "box": [85, 34, 97, 40]},
        {"kind": "vessel", "zone": "B", "box": [99, 34, 114, 40]},
    ])
    assert [_positive(SITE, s) for s in scenes[:3]] == [None, 0, 1]
    render_network([(SITE, scenes)], tmp_path)
    with Image.open(tmp_path / "atlas.png") as atlas:
        assert atlas.info["OilWatchScenes"] == "Sample 2023-02"
    with Image.open(tmp_path / "panel.png") as panel:
        # Sample each cell's fill away from the overlaid number and slash.
        assert panel.getpixel((340, 301)) == ImageColor.getrgb("#D1D7DA")
        assert panel.getpixel((393, 301)) == ImageColor.getrgb(COLORS[0])
        assert panel.getpixel((446, 301)) == ImageColor.getrgb(COLORS[0.5])


def test_reject_disagreement_or_missing_month(tmp_path):
    scene = _scene("2023-01", {"A": 1, "B": 0}, [])
    with pytest.raises(ValueError, match="disagree"):
        _positive(SITE, scene)
    with pytest.raises(ValueError, match="one image per month"):
        render_network([(SITE, [scene] * 24)], tmp_path)
