"""Offline contracts for the frozen external scan. No real label access here."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
import struct

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from oilwatch import optical as scan, optical_audit as audit, optical_score as score
from oilwatch.optical_freeze import digest


def test_metadata_roster_and_grid_bound():
    catalog = scan.read(scan.CONFIG / "sources.json")
    chosen = [s["product"] for s in catalog["images"]]
    assert len(chosen) == 6
    assert {score.identity(p) for p in chosen} == set(score.COUNTS)
    assert sum(score.COUNTS.values()) == 1627
    assert [k.split("_")[3] for k in chosen] == ["N0500"] + ["N0400"] * 5
    assert list(catalog["later_test_products_in_mirror"].values()).count(True) == 1
    assert len(catalog["later_test_products_in_mirror"]) == 7
    assert max(scan.AXIS) + scan.WINDOW == 9728 < 10980 - 980
    assert scan.starts(1024) == [*range(0, 865, 96), 896]
    assert scan.starts(128) == scan.starts(9) == [0]
    smallest = (95*1024**2 + 99)//100
    assert scan.eligible(smallest) and not scan.eligible(smallest - 1)


def test_inputs_and_suppression(monkeypatch):
    def infer(model, offsets, inputs):
        assert inputs.shape == (2, 3, 128, 128)
        assert torch.allclose(inputs[:, :, -1, -1], torch.tensor([[1, 0, (64/255)**0.5]]*2))
        assert offsets == [(0, 0), (12, 0)]
        return {(0, 0): [(0.4, [1, 1, 3, 4]), (0.55, [14, 3, 18, 7]), (0.39, [5, 5, 6, 6])],
                (12, 0): [(0.6, [2, 3, 6, 7]), (0.9, [1, 110, 5, 120])]}
    monkeypatch.setattr(scan.refined, "_infer", infer)
    rgb = np.full((100, 140, 3), [255, 0, 64], dtype=np.uint8)
    assert scan.predict(None, rgb) == [[0.6, [14, 3, 18, 7]], [0.4, [1, 1, 3, 4]]]
    assert len(scan.merge([(0.6, [0, 0, 10, 10]), (0.5, [0, 0, 3, 10])], 10, 10)) == 2


def test_state_identity_is_order_invariant_but_value_sensitive():
    a, b = torch.zeros(3), torch.ones(3)
    assert digest({"a": a, "b": b}) == digest({"b": b, "a": a})
    assert len({digest({"a": t}) for t in [a, b, a.double(), a[:, None]]}) == 4


def test_source_integrity_and_preservation(tmp_path):
    p = tmp_path / "payload"
    p.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="integrity"):
        scan.fetch(p, {"size": 3, "md5": "0"*32}, True)
    with pytest.raises(FileExistsError):
        scan.write_once(p, {"replace": True})
    assert p.read_bytes() == b"xyz"


def test_commitment_rejects_missing_window_input_change_and_modified_ledger(tmp_path, monkeypatch):
    pins = scan.pin_inputs()
    products = [s["product"] for s in scan.read(scan.CONFIG / "sources.json")["images"]]
    windows = [dict(x=x, y=y, nonblack=1024**2, sha256="a"*64, predictions=[])
               for y in scan.AXIS for x in scan.AXIS]
    scenes = [dict(product=p, grid=[499980, 6800040 if "VEN" in p else 7100040, 10, -10],
                   windows=deepcopy(windows)) for p in products]
    scenes[0]["windows"].pop()
    with pytest.raises(ValueError, match="windows"):
        score.roster(scenes, products)
    scenes[0]["windows"] = windows
    windows[0]["nonblack"] = 0
    with pytest.raises(ValueError, match="eligibility"):
        score.roster(scenes, products)
    windows[0]["predictions"] = None
    assert len(score.roster(scenes, products)) == 149
    monkeypatch.setattr(score, "SEAL", tmp_path / "seal.json")
    monkeypatch.setattr(scan, "CACHE", tmp_path)
    monkeypatch.setattr(scan, "CONFIG", tmp_path)
    (tmp_path / "sources.json").write_bytes((score.CONFIG / "sources.json").read_bytes())
    monkeypatch.setattr(score, "pin_inputs", lambda: pins)
    sources = []
    for scene in scenes:
        xml = tmp_path / scene["product"] / "grid"
        xml.parent.mkdir()
        xml.write_bytes(b"synthetic")
        sources.append((xml, ()))
        scene["inputs_sha256"] = [scan.file_sha(xml)]
    monkeypatch.setattr(scan, "prepare", lambda offline: sources)
    report = tmp_path / "overlap.json"
    checks = synthetic_audit(scenes, pins, products)
    scan.write_once(report, checks)
    monkeypatch.setattr(score, "fetch", lambda *args: pytest.fail("Premature reference access"))
    scan.write_once(tmp_path / "inputs.json", pins)
    ledger = tmp_path / "predictions.json"
    key = scan.write_once(ledger, dict(pins=pins, scenes=scenes))
    sidecar = tmp_path / "predictions.sha256"
    sidecar.write_text(key)
    audit.verify(tmp_path, first_use=True)
    assert score.verified(tmp_path) == scenes
    assert not hasattr(score, "seal")
    receipt = scan.read(score.SEAL)["sha256"]
    assert receipt["overlap_report"] == scan.file_sha(report)
    assert receipt["overlap_code"] == checks["audit_sha256"]
    assert receipt["audit_code"] == scan.file_sha(Path(audit.__file__))
    original = report.read_bytes()
    report.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="commitment"):
        score.score(tmp_path, True)
    report.write_bytes(original)
    with pytest.raises(ValueError, match="First-use"):
        audit.verify(tmp_path, first_use=True)
    ledger.write_bytes(ledger.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        score.score(tmp_path, True)
    sidecar.write_text(scan.file_sha(ledger))
    with pytest.raises(ValueError, match="commitment"):
        score.score(tmp_path, True)
    (tmp_path / "inputs.json").write_text("{}")
    with pytest.raises(ValueError, match="inputs"):
        score.score(tmp_path, True)


def test_pixel_edges_and_center_ownership():
    box = score.pixel_box((499980, 6800020, 500000, 6800040), [499980, 6800040, 10, -10])
    assert box == [0, 0, 2, 2]
    assert score.local_box([1023, 0, 1025, 2], dict(x=0, y=0)) is None
    assert score.local_box([1023, 0, 1025, 2], dict(x=1024, y=0)) == [0, 0, 1, 2]


@pytest.mark.parametrize("endian,flag", [("<", 3), (">", 2)])
def test_projected_envelope(endian, flag):
    blob = b"GP\0" + bytes([flag]) + struct.pack(endian+"i4d", 32634, 10, 30, 150, 180)
    assert score.envelope(blob) == (10, 150, 30, 180)
    with pytest.raises(ValueError, match="extent"):
        score.envelope(blob[:4] + struct.pack(endian+"i4d", 4326, 10, 30, 150, 180))
    with pytest.raises(ValueError, match="empty"):
        score.envelope(b"GP\0\x13")


def test_layer_integrity_is_required_even_for_zero_labels(tmp_path):
    path = tmp_path / "synthetic.sqlite"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE gpkg_geometry_columns (table_name, column_name, geometry_type_name, srs_id)")
    db.execute("INSERT INTO gpkg_geometry_columns VALUES ('20220617','geom','POLYGON',32634)")
    db.execute('CREATE TABLE "20220617" (id, geom)')
    db.commit()
    db.close()
    with pytest.raises(ValueError, match="incomplete"):
        score.date_layer(path, "34VER", "20220617")
    with pytest.raises(ValueError, match="Missing"):
        score.date_layer(path, "34VER", "20220712")


def test_match_per_window_counts_all_predictions_without_inventing_empty_scenes():
    scene = dict(product=scan.read(scan.CONFIG / "sources.json")["images"][0]["product"],
                 grid=[0, 0, 1, -1], windows=[
                     dict(x=0, y=0, nonblack=1024**2,
                          predictions=[[0.8, [2, 2, 6, 4]], [0.7, [2, 2, 6, 4]]]),
                     dict(x=2048, y=0, nonblack=1024**2, predictions=[[0.5, [2, 2, 6, 6]]]),
                     dict(x=4096, y=0, nonblack=0, predictions=None)])
    boxes = [[2, -6, 6, -2], [4098, -6, 4102, -2], [9000, -6, 9004, -2]]
    summary = score.summary([score.assess(scene, boxes)])
    c = summary["counts"]
    assert (c["eligible"], c["in_rejected"], c["outside_grid"]) == (2, 1, 1)
    assert c["windows_without_reference"] == c["predictions_without_reference"] == 1
    assert summary["0.50"] == dict(matches=1, unmatched_predictions=2, unmatched_references=0,
                                   label_precision=1/3, label_recall=1, label_f1=0.5,
                                   mean_matched_iou=0.5)
    assert summary["0.75"]["matches"] == 0 and summary["0.75"]["mean_matched_iou"] is None
    with pytest.raises(ValueError, match="empty"):
        score.assess(scene, [])
    scene["windows"][0]["predictions"] = []
    scene["windows"][1]["predictions"] = []
    assert score.summary([score.assess(scene, boxes)])["0.50"]["label_precision"] is None


def test_fallback_has_exact_signed_scale_and_band_order(tmp_path):
    from oilwatch import optical_source as source
    from PIL import Image

    dn = np.arange(65536, dtype=np.uint16)
    assert source.channel(dn).tolist() == [min(255, max(0, (v-1000)*255//2500)) for v in range(65536)]
    originals = np.arange(32768, dtype=np.uint16)
    assert np.array_equal(source.native_dn(originals << 1), originals)
    with pytest.raises(ValueError, match="left-aligned"):
        source.native_dn(np.array([1], dtype=np.uint16))
    paths = tuple(tmp_path / k for k in source.BANDS)
    for p, v in zip(paths, [7000, 4500, 1800]):
        Image.fromarray(np.full((2, 3), v, dtype=np.uint16)).save(p, format="PNG")
    with source.open_rgb(paths) as rgb:
        assert rgb.getpixel((2, 1)) == (255, 127, 0)
    with pytest.raises(ValueError, match="order"):
        source.open_rgb(paths[::-1])
    with pytest.raises(ValueError, match="format"):
        source.check_header(paths[0], "I;16")


def test_safe_manifest_rejects_wrong_identity_and_payload(tmp_path):
    from hashlib import sha3_256
    from oilwatch import optical_source as source

    files = {name: tmp_path / name for name in ("manifest.safe", "MTD_MSIL1C.xml")}
    xml = files["MTD_MSIL1C.xml"]
    xml.write_text("<root><PRODUCT_URI>other.SAFE</PRODUCT_URI></root>")
    urls = {name: "https://example.invalid/test.SAFE/" + name for name in files}
    files["manifest.safe"].write_text(
        f'<root><byteStream size="{xml.stat().st_size}"><fileLocation href="./MTD_MSIL1C.xml"/>'
        f'<checksum checksumName="SHA3-256">{sha3_256(xml.read_bytes()).hexdigest()}</checksum>'
        '</byteStream></root>')
    with pytest.raises(ValueError, match="identity"):
        source.check_product("test", files, urls)
    xml.write_text(xml.read_text().replace("other", "wrong"))
    with pytest.raises(ValueError, match="checksum"):
        source.check_product("test", files, urls)
    with pytest.raises(ValueError, match="Mixed"):
        source.check_product("wrong", files, urls)


def synthetic_audit(scenes, pins, products):
    entries = score.roster(scenes, products)
    windows = [w for scene in scenes for w in scene["windows"]]
    return dict(finnish_scenes=6, planned_windows=150, scanned_windows=len(entries),
                source_manifest_sha256=pins["sources.json"], safe_manifest_sha256=pins["safe.json"],
                adapter_sha256=pins["source_adapter"],
                audit_sha256=scan.file_sha(Path(scan.__file__).with_name("optical_overlap.py")),
                roster_sha256=sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest(),
                prior_rgb_patches=1061, prior_block_side_and_stride=16,
                positions_with_exact_block_match=0, tested_positions_at_stride_one=len(entries)*1009**2,
                window_digests_sha256=sha256(b"".join(bytes.fromhex(w["sha256"]) for w in windows)).hexdigest())


def test_audit_rejects_eligibility_swap_even_when_totals_and_image_hashes_match():
    products = [s["product"] for s in scan.read(scan.CONFIG / "sources.json")["images"]]
    scenes = [dict(product=p, grid=[499980, 6800040 if "VEN" in p else 7100040, 10, -10],
                   windows=[dict(x=x, y=y, nonblack=1024**2, predictions=[], sha256="ab"*32)
                            for y in scan.AXIS for x in scan.AXIS]) for p in products]
    a, b = scenes[0]["windows"][:2]
    a.update(nonblack=0, predictions=None)
    pins = scan.pin_inputs()
    checks = synthetic_audit(scenes, pins, products)
    manifest = dict(eligible_windows=149, pins=pins, roster=checks["roster_sha256"])
    assert audit.compare(manifest, scenes, checks) == checks["window_digests_sha256"]
    with pytest.raises(ValueError, match="overlap"):
        audit.compare(manifest, scenes, dict(checks, positions_with_exact_block_match=1))
    for k in ("audit_sha256", "adapter_sha256", "safe_manifest_sha256", "window_digests_sha256"):
        with pytest.raises(ValueError, match="disagree"):
            audit.compare(manifest, scenes, {**checks, k: "0"*64})
    a.update(nonblack=1024**2, predictions=[])
    b.update(nonblack=0, predictions=None)
    swapped = synthetic_audit(scenes, pins, products)
    assert swapped["scanned_windows"] == checks["scanned_windows"]
    assert swapped["window_digests_sha256"] == checks["window_digests_sha256"]
    assert swapped["roster_sha256"] != checks["roster_sha256"]
    with pytest.raises(ValueError, match="disagree"):
        audit.compare(manifest, scenes, checks)
    with pytest.raises(ValueError, match="disagree"):
        audit.compare(dict(manifest, roster=swapped["roster_sha256"]), scenes, checks)


def test_both_precision_markers_must_match_unsigned_native_data():
    from oilwatch.optical_source import check_precision

    header = b"ihdr" + bytes(10) + b"\x0e" + b"\xff\x4f\xff\x51" + bytes(36) + b"\x00\x01\x0e\x01\x01"
    check_precision(header, 15)
    with pytest.raises(ValueError, match="precision"):
        check_precision(header[:-3] + b"\x8e\x01\x01", 15)
    with pytest.raises(ValueError, match="precision"):
        check_precision(header.replace(b"\x0e", b"\x0f", 1), 15)


def test_offline_external_replay_and_pair_check():
    """Post-score diagnostic only. Run when the complete original cache is present."""
    import re
    from oilwatch.optical_source import BANDS, FALLBACK

    directory = scan.OUT / "verified"
    if not (directory / "metrics.json").exists():
        pytest.skip("Requires the local verified prediction run and reference cache")
    results = score.score(directory, offline=True)
    assert results == scan.read(directory / "metrics.json") == scan.read(scan.CONFIG / "results.json")
    pairs, sides = [], [[], []]
    for s in score.verified(directory):
        tile, date = score.identity(s["product"])
        x0, y0, dx, dy = s["grid"]
        for filename in BANDS if s["product"] == FALLBACK else ("TCI.jp2",):
            with (scan.CACHE / s["product"] / filename).open("rb") as f:
                header = f.read(5000)
            gml = re.findall(rb"<gml:(?:pos|offsetVector).*?>([^<>]+)", header)
            assert [list(map(float, p.split())) for p in gml] == [
                [x0 + dx/2, y0 + dy/2], [dx, 0], [0, dy]]
        boxes = score.date_layer(scan.CACHE / (tile + ".gpkg"), tile, date)
        for w in s["windows"]:
            if w["predictions"] is None:
                continue
            # Independently compare in metres. The top of the image is north.
            west, north = x0 + w["x"]*dx, y0 + w["y"]*dy
            east, south = west + scan.WINDOW*dx, north + scan.WINDOW*dy
            refs = [(max(l, west), max(b, south), min(r, east), min(t, north))
                    for l, b, r, t in boxes if west <= (l+r)/2 < east and south < (b+t)/2 <= north]
            preds = [(west+dx*l, north+dy*b, west+dx*r, north+dy*t)
                     for _, (l, t, r, b) in w["predictions"]]
            if date.startswith("2022"):
                for group, subset in zip(sides, [refs, preds]):
                    group.extend(min(r-l, t-b)/10 for l, b, r, t in subset)
            for l, b, r, t in refs:
                for x, y, u, v in preds:
                    inter = max(0, min(r, u)-max(l, x)) * max(0, min(t, v)-max(b, y))
                    pairs.append(inter / ((r-l)*(t-b) + (u-x)*(v-y) - inter))
    assert len(pairs) == 359
    assert [v for v in pairs if v > 0] == pytest.approx([0.2935835813])
    assert [np.median(v) for v in sides] == pytest.approx([4.14864633, 7.71106982])
