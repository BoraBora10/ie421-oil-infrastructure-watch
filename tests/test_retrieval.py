"""Offline contract tests for native-grid window reads and the crop cache."""

from unittest.mock import MagicMock
import zlib

import numpy as np
from PIL.TiffImagePlugin import ImageFileDirectory_v2
import pytest

from oilwatch import retrieval as source


SCENE = "S2B_31UET_20240812_0_L2A"
WINDOW = [4, 8, 6, 4]


def _fake_cog(array, epsg=32631):
    """Two by two blocks with horizontal differencing and a real TIFF directory."""
    size, _, channels = array.shape
    side = size // 2
    resolution = 10 if channels == 3 else 20
    chunks = []
    for row in range(0, size, side):
        for col in range(0, size, side):
            block = array[row:row + side, col:col + side].copy()
            block[:, 1:] = block[:, 1:] - block[:, :-1]
            chunks.append(zlib.compress(block.tobytes()))
    lengths = tuple(map(len, chunks))
    tags = ImageFileDirectory_v2()
    tags.update({
        256: size, 257: size, 258: (8,) * channels, 259: 8,
        262: 2 if channels == 3 else 1, 277: channels, 317: 2,
        322: side, 323: side,
        324: tuple(16384 + sum(lengths[:i]) for i in range(4)),
        325: lengths,
        33550: (float(resolution), float(resolution), 0.0),
        33922: (0.0, 0.0, 0.0, 499980.0, 5800020.0, 0.0),
        34735: (1, 1, 0, 1, 3072, 0, 1, epsg),
    })
    header = b"II*\x00\x08\x00\x00\x00" + tags.tobytes(8)
    return header.ljust(16384, b"\x00") + b"".join(chunks)


@pytest.mark.parametrize("resolution, channels", [(10, 3), (20, 1)])
def test_read_intersections_and_decode_predictor(monkeypatch, resolution, channels):
    monkeypatch.setattr(source, "TILE_SIZE", 32)
    size = 32 * 10 // resolution
    pixels = np.random.default_rng(17).integers(256, size=(size, size, channels), dtype="uint8")
    cog = _fake_cog(pixels)
    requests = []

    def read(session, url, start, length):
        requests.append((start, length))
        return cog[start:start + length]

    monkeypatch.setattr(source, "_range", read)
    crop = source._crop("fake", [10, 12, 8, 10], resolution, channels)
    factor = resolution // 10
    expected = pixels[12 // factor:22 // factor, 10 // factor:18 // factor]
    np.testing.assert_array_equal(crop, expected)
    assert len(requests) == 3  # One header and two contiguous tile rows.
    requests.clear()
    inside = source._crop("fake", [20, 22, 4, 4], resolution, channels)
    np.testing.assert_array_equal(inside, pixels[22 // factor:26 // factor, 20 // factor:24 // factor])
    assert len(requests) == 2
    assert requests[1][0] > 16384


def test_rejects_misaligned_geotiff(monkeypatch):
    monkeypatch.setattr(source, "TILE_SIZE", 32)
    header = _fake_cog(np.zeros((32, 32, 3), dtype="uint8"), epsg=32632)
    with pytest.raises(ValueError, match="grid"):
        source._directory(header, 10, 3)


@pytest.mark.parametrize("status, content_range", [(200, ""), (206, "bytes 0-1/256")])
def test_rejects_ignored_or_wrong_http_range(status, content_range):
    session = MagicMock()
    response = session.get.return_value.__enter__.return_value
    response.status_code = status
    response.headers = {"Content-Range": content_range}
    with pytest.raises(ValueError, match="honor range"):
        source._range(session, "fake", 100, 2)
    assert session.get.call_args.kwargs["stream"] is True


def test_stac_window_transform_and_grid_check(monkeypatch):
    props = {"datetime": "2024-08-12T10:56:45Z", "proj:epsg": 32631, "eo:cloud_cover": 0.01436}
    item = {"id": SCENE, "properties": props, "assets": {}}
    for kind, name, size, step in (("visual", "TCI", 10980, 10), ("scl", "SCL", 5490, 20)):
        item["assets"][kind] = {
            "href": f"https://{source.S3_HOST}/{SCENE}/{name}.tif",
            "proj:shape": [size, size],
            "proj:transform": [step, 0, 499980, 0, -step, 5800020],
        }
    session = MagicMock()
    session.return_value.__enter__.return_value.get.return_value.json.return_value = item
    monkeypatch.setattr(source, "_session", session)
    meta = source._metadata(SCENE, WINDOW)
    assert meta["transform"] == [10, 0, 500020, 0, -10, 5799940]
    assert meta["scl_url"] == item["assets"]["scl"]["href"]
    item["assets"]["scl"]["proj:transform"][2] += 20
    with pytest.raises(ValueError, match="different grid"):
        source._metadata(SCENE, WINDOW)


def test_fetch_cache_offline_and_repair(monkeypatch, tmp_path):
    rgb = np.zeros((4, 6, 3), dtype="uint8")
    scl = np.array([[6, 5, 4], [7, 8, 9]], dtype="uint8")
    metadata = {
        "id": SCENE, "datetime": "2024-08-12T10:56:45.707000Z",
        "window": WINDOW, "epsg": 32631, "cloud_cover": 0.01,
        "transform": [10, 0, 500020, 0, -10, 5799940],
        "visual_url": "rgb", "scl_url": "scl",
    }
    get_meta = MagicMock(return_value=metadata)
    monkeypatch.setattr(source, "_metadata", get_meta)
    monkeypatch.setattr(source, "_crop", lambda url, *args: rgb if url == "rgb" else scl[:, :, None])
    with pytest.raises(FileNotFoundError):
        source.fetch_scene(SCENE, WINDOW, tmp_path, offline=True)
    for offline in (False, True):
        image, mask, meta = source.fetch_scene(SCENE, WINDOW, tmp_path, offline=offline)
        np.testing.assert_array_equal(image, rgb)
        np.testing.assert_array_equal(mask, np.repeat(np.repeat(scl, 2, 0), 2, 1))
        assert meta == metadata
    get_meta.assert_called_once()
    next(tmp_path.glob("*.npz")).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Invalid cached crop"):
        source.fetch_scene(SCENE, WINDOW, tmp_path, offline=True)
    source.fetch_scene(SCENE, WINDOW, tmp_path)
    assert get_meta.call_count == 2
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize("window", [[1, 0, 4, 4], [0, 0, 4, 5], [0, -2, 4, 4], [10978, 0, 4, 4]])
def test_rejects_unaligned_or_outside_windows(window, tmp_path):
    with pytest.raises(ValueError, match="Window"):
        source.fetch_scene(SCENE, window, tmp_path, offline=True)
