"""Cross-check the complete prediction roster and source audit without labels."""

import argparse
from datetime import datetime, timezone
import json
from hashlib import sha256
from pathlib import Path

from . import optical as scan


def compare(manifest, scenes, overlap):
    from . import optical_score as scorer

    products = [s["product"] for s in scan.read(scan.CONFIG / "sources.json")["images"]]
    entries = scorer.roster(scenes, products)
    roster_key = sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()
    windows = [w for scene in scenes for w in scene["windows"]]
    key = sha256(b"".join(bytes.fromhex(w["sha256"]) for w in windows)).hexdigest()
    n = manifest["eligible_windows"]
    if not (len(scenes) == overlap["finnish_scenes"] == 6
            and len(windows) == overlap["planned_windows"] == 150
            and n == overlap["scanned_windows"] == len(entries)
            and all(any(w["predictions"] is not None for w in s["windows"]) for s in scenes)
            and key == overlap["window_digests_sha256"]
            and manifest["roster"] == overlap["roster_sha256"] == roster_key
            and manifest["pins"]["source_adapter"] == overlap["adapter_sha256"]
            and manifest["pins"]["safe.json"] == overlap["safe_manifest_sha256"]
            and scan.file_sha(Path(__file__).with_name("optical_overlap.py")) == overlap["audit_sha256"]
            and manifest["pins"]["sources.json"] == overlap["source_manifest_sha256"]):
        raise ValueError("Window audit and frozen inputs disagree")
    if (overlap["prior_rgb_patches"] != 1061 or overlap["prior_block_side_and_stride"] != 16
            or overlap["tested_positions_at_stride_one"] != n * (scan.WINDOW - 15)**2
            or overlap["positions_with_exact_block_match"]):
        raise ValueError("Prior-content check incomplete or potential overlap found")
    return key


def evidence(manifest, scenes):
    # Bind exactly the bytes parsed, together with both audit implementation files.
    raw = (scan.CONFIG / "overlap.json").read_bytes()
    audit = json.loads(raw)
    return dict(window_digests=compare(manifest, scenes, audit),
                overlap_report=sha256(raw).hexdigest(), overlap_code=audit["audit_sha256"],
                audit_code=scan.file_sha(Path(__file__)))


def verify(directory, first_use=False):
    from . import optical_score as scorer

    manifest, scenes = scorer.commitment(directory)
    # Reopen all original objects and validate the product grids, metadata, native
    # image headers and SAFE checksums. No assumptions based on filename alone.
    for (xml, paths), scene in zip(scan.prepare(True), scenes, strict=True):
        if (scene["product"] != xml.parent.name
                or scene["inputs_sha256"] != [scan.file_sha(p) for p in (xml, *paths)]):
            raise ValueError("Product inputs disagree with ledger")
    print("All window digests SHA-256", manifest["window_digests"])
    if first_use:
        if scorer.SEAL.exists() or any(scan.CACHE.rglob("*.gpkg")):
            raise ValueError("First-use seal requires a new experiment with no cached references")
        receipt = dict(sha256=manifest, sealed_utc=datetime.now(timezone.utc).isoformat())
        print("Seal SHA-256", scan.write_once(scorer.SEAL, receipt))
    scorer.verified(directory)
    print("Ledger SHA-256", manifest["predictions"])
    print("Eligible roster SHA-256", manifest["roster"])
    print("Eligible windows", manifest["eligible_windows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seal", action="store_true", help="Original first-use run only")
    args = parser.parse_args()
    verify(args.run, args.seal)
