"""Retrieve small aligned windows from the public Earth Search Sentinel-2 L2A archive.

This is a deliberately narrow COG reader: the archive's full-resolution,
pixel-interleaved, unsigned 8-bit DEFLATE true-color and classification tiles.
Pillow reads the TIFF directory. The imagery never needs a full-scene download.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from zipfile import BadZipFile
import zlib

import numpy as np
from PIL.TiffImagePlugin import ImageFileDirectory_v2
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ITEMS = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items"
S3_HOST = "sentinel-cogs.s3.us-west-2.amazonaws.com"
TILE_SIZE = 10980


@dataclass(frozen=True)
class Grid:
    """Expected MGRS tile, WGS84 UTM CRS and upper-left pixel edge in metres."""

    tile: str
    epsg: int
    origin: tuple[int, int]


ROTTERDAM = Grid("31UET", 32631, (499980, 5800020))


def _session():
    retry = Retry(total=3, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _range(session, url, start, length):
    """Check the server honored the exact range before reading the body."""
    end = start + length - 1
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with session.get(url, headers=headers, stream=True, timeout=(8, 30)) as response:
        response.raise_for_status()
        expected = f"bytes {start}-{end}/"
        actual = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not actual.startswith(expected):
            raise ValueError(f"Server did not honor range {start}-{end} for {url}")
        data = response.content
        if len(data) != length:
            raise ValueError(f"Truncated range {start}-{end} for {url}")
        return data


def _directory(header, resolution, channels, grid=ROTTERDAM):
    stream = BytesIO(header)
    tags = ImageFileDirectory_v2(stream.read(8))
    stream.seek(tags.next)
    tags.load(stream)
    size = TILE_SIZE * 10 // resolution
    if (tags[256], tags[257]) != (size, size):
        raise ValueError("Unexpected raster dimensions")
    keys = tags[34735]
    # GeoKey entries follow a four-value header; 3072 is ProjectedCSTypeGeoKey.
    entries = [keys[i:i + 4] for i in range(4, len(keys), 4)]
    if (
        (3072, 0, 1, grid.epsg) not in entries
        or tags[33550][:2] != (resolution, resolution)
        or tags[33922][:5] != (0, 0, 0, *grid.origin)
        or 34264 in tags  # No rotated or sheared transforms.
    ):
        raise ValueError("Unexpected GeoTIFF coordinate system or grid")
    if (
        tags[259] not in (8, 32946)
        or tags.get(317, 1) not in (1, 2)
        or tags[258] != (8,) * channels
        or tags.get(277, 1) != channels
        or tags.get(284, 1) != 1
        or tags.get(339, (1,) * channels) != (1,) * channels
        or tags[262] != (2 if channels == 3 else 1)
    ):
        raise ValueError("Unsupported TIFF encoding for Sentinel-2 TCI/SCL")
    return tags


def _blocks(session, url, tags, indices):
    """In the usual contiguous layout, combine a row of blocks in one request."""
    offsets, lengths = tags[324], tags[325]
    start = offsets[indices[0]]
    total = sum(lengths[i] for i in indices)
    end = offsets[indices[-1]] + lengths[indices[-1]]
    if end - start == total:
        data = memoryview(_range(session, url, start, total))
        for index in indices:
            offset = offsets[index] - start
            yield data[offset:offset + lengths[index]]
    else:
        for index in indices:
            yield _range(session, url, offsets[index], lengths[index])


def _crop(url, window, resolution, channels, grid=ROTTERDAM):
    """Read only the intersecting full-resolution blocks, never the overviews."""
    x, y, width, height = (n * 10 // resolution for n in window)
    output = np.empty((height, width, channels), dtype=np.uint8)
    with _session() as session:
        tags = _directory(_range(session, url, 0, 16384), resolution, channels, grid)
        tw, th = tags[322], tags[323]
        columns = (tags[256] + tw - 1) // tw
        first_col, last_col = x // tw, (x + width - 1) // tw
        for row in range(y // th, (y + height - 1) // th + 1):
            indices = range(row * columns + first_col, row * columns + last_col + 1)
            for col, raw in enumerate(_blocks(session, url, tags, indices), start=first_col):
                tile = np.frombuffer(zlib.decompress(raw), dtype=np.uint8).reshape(th, tw, channels)
                left, top = col * tw, row * th
                x1, y1 = max(x, left), max(y, top)
                x2, y2 = min(x + width, left + tw), min(y + height, top + th)
                rows = tile[y1 - top:y2 - top, :x2 - left]
                # Predictor 2 stores modulo-256 horizontal differences. Decode
                # only the needed rows, starting at the left edge of each tile.
                if tags.get(317, 1) == 2:
                    rows = rows.cumsum(axis=1, dtype=np.uint8)
                output[y1 - y:y2 - y, x1 - x:x2 - x] = rows[:, x1 - left:]
    return output


def _transform(window, grid):
    x, y = window[:2]
    return [10, 0, grid.origin[0] + x * 10, 0, -10, grid.origin[1] - y * 10]


def _metadata(scene_id, window, grid=ROTTERDAM):
    with _session() as session:
        response = session.get(f"{ITEMS}/{scene_id}", timeout=(8, 30))
        response.raise_for_status()
        item = response.json()
    props = item["properties"]
    if item["id"] != scene_id or props["proj:epsg"] != grid.epsg:
        raise ValueError(f"Wrong STAC item or CRS for {scene_id}")
    meta = {
        "id": scene_id,
        "datetime": props["datetime"],
        "created": props.get("created"),
        "updated": props.get("updated"),
        "epsg": grid.epsg,
        "transform": _transform(window, grid),
        "cloud_cover": props["eo:cloud_cover"],
        "window": list(window),
        "item_url": f"{ITEMS}/{scene_id}",
    }
    for kind, resolution in (("visual", 10), ("scl", 20)):
        asset = item["assets"][kind]
        size = TILE_SIZE * 10 // resolution
        transform = [resolution, 0, grid.origin[0], 0, -resolution, grid.origin[1]]
        if asset["proj:shape"] != [size, size] or asset["proj:transform"] != transform:
            raise ValueError(f"{scene_id} {kind} is on a different grid")
        url = urlsplit(asset["href"])
        if url.scheme != "https" or url.hostname != S3_HOST or f"/{scene_id}/" not in url.path:
            raise ValueError(f"Unexpected asset URL for {scene_id} {kind}")
        meta[f"{kind}_url"] = asset["href"]
    return meta


def stac_times(record):
    """Require UTC-comparable, chronological catalog timestamps."""
    timestamps = []
    for key in ("datetime", "created", "updated"):
        value = record.get(key)
        if not isinstance(value, str):
            raise ValueError(f"Missing STAC timestamp {key}")
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            raise ValueError(f"Missing STAC time zone for {key}")
        timestamps.append(timestamp.astimezone(timezone.utc))
    if timestamps != sorted(timestamps):
        raise ValueError("STAC timestamps are out of order")
    return tuple(timestamps)


def _validate(rgb, scl, meta, scene_id, window, grid):
    width, height = window[2:]
    if (
        rgb.shape != (height, width, 3)
        or scl.shape != (height, width)
        or rgb.dtype != np.uint8
        or scl.dtype != np.uint8
        or scl.max() > 11
    ):
        raise ValueError("Bad TCI or scene classification array")
    expected_date = datetime.strptime(scene_id.split("_")[2], "%Y%m%d").date()
    if (
        meta["id"] != scene_id
        or meta["window"] != list(window)
        or meta["epsg"] != grid.epsg
        or meta["transform"] != _transform(window, grid)
        or datetime.fromisoformat(meta["datetime"].replace("Z", "+00:00")).date() != expected_date
        or not 0 <= meta["cloud_cover"] <= 100
        or not meta["visual_url"]
        or not meta["scl_url"]
    ):
        raise ValueError("Bad scene metadata")
    # The original Rotterdam benchmark predates catalog timing checks.
    if grid.tile != ROTTERDAM.tile:
        stac_times(meta)


def fetch_scene(scene_id, window, cache_dir, *, offline=False, grid=ROTTERDAM):
    """Return (RGB, nearest-expanded SCL, metadata) for an even [x,y,w,h] 10 m crop."""
    pattern = rf"S2[ABC]_{re.escape(grid.tile)}_\d{{8}}_\d+_L2A"
    if not re.fullmatch(r"\d{2}[A-Z]{3}", grid.tile) or not re.fullmatch(pattern, scene_id):
        raise ValueError(f"Expected an Earth Search L2A item ID for tile {grid.tile}, got {scene_id!r}")
    if len(window) != 4 or any(type(n) is not int or n % 2 for n in window):
        raise ValueError("Window must contain four even integers")
    x, y, width, height = window
    if min(x, y) < 0 or min(width, height) < 2 or x + width > TILE_SIZE or y + height > TILE_SIZE:
        raise ValueError(f"Window must be positive and fall within the {grid.tile} tile")
    path = Path(cache_dir) / f"{scene_id}_{x}_{y}_{width}_{height}.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as data:
                rgb, scl, meta = data["rgb"], data["scl"], json.loads(data["meta"].item())
            _validate(rgb, scl, meta, scene_id, window, grid)
            return rgb, scl, meta
        except (BadZipFile, EOFError, KeyError, ValueError, TypeError, zlib.error) as exc:
            if offline:
                raise ValueError(f"Invalid cached crop at {path}. Fetch online to repair.") from exc
    if offline:
        raise FileNotFoundError(f"No cached crop at {path}. Fetch online once first.")
    meta = _metadata(scene_id, window, grid)
    with ThreadPoolExecutor(max_workers=2) as pool:
        visual = pool.submit(_crop, meta["visual_url"], window, 10, 3, grid)
        mask = pool.submit(_crop, meta["scl_url"], window, 20, 1, grid)
        rgb = visual.result()
        scl = mask.result()[:, :, 0].repeat(2, axis=0).repeat(2, axis=1)
    _validate(rgb, scl, meta, scene_id, window, grid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            np.savez_compressed(temp, rgb=rgb, scl=scl, meta=json.dumps(meta))
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return rgb, scl, meta
