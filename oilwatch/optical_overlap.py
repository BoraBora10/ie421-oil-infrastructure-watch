"""Offline, label-free check for translated RGB copies in the Finnish sample.

Compare every 16 × 16 nonconstant block on the prior patches' nonoverlapping
grid with every integer position in a sampled window. A 31 × 31 intersection
must include at least one complete grid block, regardless of translation.
The check does not cover altered radiometry, resampling, or unsampled areas.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import PIL
from PIL import features

from . import optical, ship_boxes


BLOCK = 16
MASK = (1 << 24) - 1


def _keys(rgb):
    """A fast rolling filter only. Every candidate still needs byte equality."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < BLOCK:
        raise ValueError("Expected an RGB byte image large enough for one block")
    keys = rgb[:, :, 0].astype(np.uint32)
    for channel in (1, 2):
        keys *= 257
        keys += rgb[:, :, channel]
    # Double the hashed length each step with unsigned arithmetic modulo 2**32.
    for base in (1000003, 1000033):
        keys = keys.T
        for step in (1, 2, 4, 8):
            keys = keys[:-step] * np.uint32(pow(base, step, 2**32)) + keys[step:]
    return keys & MASK


def _index(patches):
    possible = np.zeros(MASK + 1, dtype=bool)
    exact = set()
    retained = 0
    for patch in patches:
        keys = _keys(patch)
        for y in range(0, keys.shape[0], BLOCK):
            for x in range(0, keys.shape[1], BLOCK):
                block = patch[y:y + BLOCK, x:x + BLOCK]
                if np.all(block == block[0, 0]):
                    continue
                possible[keys[y, x]] = True
                exact.add(block.tobytes())
                retained += 1
    return possible, exact, retained


def _scan(rgb, possible, exact):
    """Count positions once, even for content repeated in several prior patches."""
    keys = _keys(rgb)
    matches = sum(
        rgb[y:y + BLOCK, x:x + BLOCK].tobytes() in exact
        for y, x in zip(*np.nonzero(possible[keys]))
    )
    return keys.size, matches


def _prior():
    hashes = {}
    frozen = optical.read(optical.CONFIG / "freeze.json")["sha256"]
    for name in ("data/ships/images.json", "data/ships/refined_hashes.json"):
        path = optical.ROOT / name
        if optical.file_sha(path) != frozen[name]:
            raise ValueError("Prior image manifest changed")
        hashes.update(optical.read(path))
    if len(hashes) != 1061 or len(set(hashes.values())) != 1061:
        raise ValueError("Unexpected prior image roster")
    for sid, expected in sorted(hashes.items()):
        if optical.file_sha(ship_boxes.CACHE / f"{sid}.npy") != expected:
            raise ValueError("Prior image checksum mismatch")
        yield ship_boxes._rgb(sid)


def audit():
    possible, exact, retained = _index(_prior())
    sources = optical.prepare(True)
    scanned = positions = hits = 0
    decoded = sha256()
    entries = []
    for xml, paths in sources:
        product = xml.parent.name.split("_")
        tile, date = product[5].removeprefix("T"), product[2][:8]
        with optical.open_rgb(paths) as source:
            if source.size != (10980, 10980) or source.mode != "RGB":
                raise ValueError("Unexpected Finnish input dimensions or mode")
            for y in optical.AXIS:
                for x in optical.AXIS:
                    window = np.asarray(source.crop((x, y, x + optical.WINDOW, y + optical.WINDOW)))
                    # Bind the audit to the same ordered inputs as prediction,
                    # including low-support windows before the eligibility check.
                    key = sha256(window.tobytes())
                    decoded.update(key.digest())
                    nonblack = int(np.count_nonzero(window.any(axis=2)))
                    if not optical.eligible(nonblack):
                        continue
                    entries.append([tile, date, x, y, nonblack, key.hexdigest()])
                    count, matches = _scan(window, possible, exact)
                    scanned += 1
                    positions += count
                    hits += matches
    return {
        "source_manifest_sha256": optical.file_sha(optical.CONFIG / "sources.json"),
        "safe_manifest_sha256": optical.file_sha(optical.CONFIG / "safe.json"),
        "adapter_sha256": optical.file_sha(Path(__file__).with_name("optical_source.py")),
        "audit_sha256": optical.file_sha(Path(__file__)),
        "roster_sha256": sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest(),
        "window_digests_sha256": decoded.hexdigest(),
        "prior_revision": ship_boxes.REVISION,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "openjpeg": features.version("jpg_2000"),
        "prior_rgb_patches": 1061,
        "prior_block_side_and_stride": BLOCK,
        "prior_grid_blocks": 1061 * (ship_boxes.SIZE // BLOCK) ** 2,
        "nonconstant_blocks": retained,
        "distinct_nonconstant_blocks": len(exact),
        "finnish_scenes": len(sources),
        "planned_windows": len(sources) * len(optical.AXIS) ** 2,
        "scanned_windows": scanned,
        "tested_positions_at_stride_one": positions,
        "positions_with_exact_block_match": hits,
        "scope": "Input RGB bytes only. An exact translated intersection of at least 31 by 31 "
                 "pixels within one scanned window contains a full prior grid block. Only "
                 "nonconstant blocks count. Different rendering, resampling, small overlaps "
                 "or unsampled areas can hide common origins. Acquisition independence is unknown.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
