"""Synthetic translation checks. No download, model checkpoint or labels needed."""

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from oilwatch import optical_overlap as overlap


def test_nonconstant_blocks_detected_at_every_translation_phase():
    prior = np.random.default_rng(421).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    possible, exact, retained = overlap._index([prior, prior])
    assert len(exact) == 9 and retained == 18
    # A 31 × 31 fragment contains exactly one complete 16 × 16 grid block
    # at every phase. The same bytes in two prior images count once.
    for y in range(16):
        for x in range(16):
            sample = prior[y:y + 31, x:x + 31]
            assert overlap._scan(sample, possible, exact) == (16 * 16, 1)
    assert overlap._scan(prior[1:31, 1:31], possible, exact)[1] == 0


def test_constant_color_is_excluded_and_filter_collisions_are_checked():
    rgb = np.full((16, 32, 3), [1, 99, 42], dtype=np.uint8)
    rgb[-1, -1, 2] = 43
    possible, exact, retained = overlap._index([rgb])
    assert retained == len(exact) == 1
    possible.fill(True)
    assert overlap._scan(rgb, possible, exact) == (17, 1)
    rgb[-1, -1, 2] = 42
    assert overlap._scan(rgb, possible, exact) == (17, 0)
    with pytest.raises(ValueError):
        overlap._scan(rgb.astype(np.float32), possible, exact)


def test_low_support_windows_are_hashed_but_excluded_from_search(monkeypatch):
    rgb = np.random.default_rng(421).integers(1, 256, (32, 32, 3), dtype=np.uint8)
    rgb[:16, 16:] = 0
    rgb[0, 16] = [1, 2, 3]  # Nonconstant but still below the support requirement.

    class Source:
        mode, size = "RGB", (10980, 10980)

        def crop(self, bounds):
            x, y, right, bottom = bounds
            return rgb[y:bottom, x:right]

    monkeypatch.setattr(overlap, "_prior", lambda: [rgb])
    monkeypatch.setattr(overlap.optical, "AXIS", (0, 16))
    monkeypatch.setattr(overlap.optical, "WINDOW", 16)
    xml = Path("S2A_MSIL1C_20220624T100041_N0400_R122_T34VEN_20220624T120211/MTD_TL.xml")
    monkeypatch.setattr(overlap.optical, "prepare", lambda offline: [(xml, ())] if offline else [])
    monkeypatch.setattr(overlap.optical, "open_rgb", lambda paths: nullcontext(Source()))
    result = overlap.audit()
    assert result["planned_windows"] == 4
    assert result["scanned_windows"] == result["tested_positions_at_stride_one"] == 3
    assert result["positions_with_exact_block_match"] == 3
    ordered = (rgb[:16, :16], rgb[:16, 16:], rgb[16:, :16], rgb[16:, 16:])
    assert result["window_digests_sha256"] == sha256(
        b"".join(sha256(window.tobytes()).digest() for window in ordered)
    ).hexdigest()
    eligible = [
        ["34VEN", "20220624", x, y, 256, sha256(ordered[i].tobytes()).hexdigest()]
        for i, x, y in ((0, 0, 0), (2, 0, 16), (3, 16, 16))
    ]
    assert result["roster_sha256"] == sha256(
        json.dumps(eligible, separators=(",", ":")).encode()
    ).hexdigest()


def test_public_overlap_summary_matches_source_rosters_and_search_area():
    config = overlap.optical.CONFIG
    summary = overlap.optical.read(config / "overlap.json")
    assert summary["source_manifest_sha256"] == overlap.optical.file_sha(config / "sources.json")
    assert summary["safe_manifest_sha256"] == overlap.optical.file_sha(config / "safe.json")
    script = Path(overlap.__file__)
    assert summary["audit_sha256"] == overlap.optical.file_sha(script)
    assert summary["adapter_sha256"] == overlap.optical.file_sha(script.with_name("optical_source.py"))
    assert len(bytes.fromhex(summary["roster_sha256"])) == 32
    assert len(bytes.fromhex(summary["window_digests_sha256"])) == 32
    assert summary["prior_revision"] == overlap.ship_boxes.REVISION
    assert summary["prior_rgb_patches"] == 1061
    assert summary["prior_grid_blocks"] == 1061 * 64
    assert 0 < summary["distinct_nonconstant_blocks"] <= summary["nonconstant_blocks"]
    assert summary["nonconstant_blocks"] <= summary["prior_grid_blocks"]
    assert summary["finnish_scenes"] == 6
    assert summary["planned_windows"] == 6 * 25
    assert 0 < summary["scanned_windows"] <= summary["planned_windows"]
    side = overlap.optical.WINDOW - overlap.BLOCK + 1
    assert summary["tested_positions_at_stride_one"] == summary["scanned_windows"] * side**2
    assert 0 <= summary["positions_with_exact_block_match"] <= summary["tested_positions_at_stride_one"]
