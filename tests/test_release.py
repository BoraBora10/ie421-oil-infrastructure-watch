"""Check the reader-facing project with and without the local data cache."""

from datetime import date
import json
from pathlib import Path
import re

from PIL import Image
import pytest

from oilwatch import paper

ROOT = paper.ROOT


def test_holdout_years_in_published_tables():
    ids = json.loads((ROOT / "data/holdout.json").read_text())
    scenes = [{"datetime": date.fromisoformat(sid.split("_")[2]).isoformat()} for sid in ids]
    years = paper.series_years(scenes)
    assert years == "2025–2026"
    assert paper.series_years(scenes[:6]) == "2025"
    report = (ROOT / "REPORT.md").read_text()
    for kind in ("tank", "vessel"):
        assert f"| {years} {kind} |" in report
    assert f"| {years} | {len(ids)-1} |" in report


def test_published_links_and_figures():
    docs = [ROOT / "README.md", ROOT / "REPORT.md"]
    for name in ("data", "references"):
        docs.extend((ROOT / name).rglob("*.md"))
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if "://" in target:
                continue
            path = (doc.parent / target.split("#")[0]).resolve()
            assert path.is_relative_to(ROOT) and path.exists(), target
            assert not set(path.relative_to(ROOT).parts) & {"outputs", ".scratch", "cache"}
    source = (ROOT / "REPORT.md").read_text()
    assert not re.search(r"\b(?:TODO|FIXME|TBD|REFINED_SECTION)\b|@@\w+@@", source)
    names = re.findall(r"!\[.*?\]\((figures/.*?\.png)\)", source)
    assert len(set(names)) == 7
    for name in names:
        with Image.open(ROOT / name) as im:
            assert im.width >= 1000
            im.verify()


def test_saved_paper_matches_experiment_tables():
    base = ROOT / "outputs"
    if not (base / "written.html").exists():
        pytest.skip("Generate the local report to check the saved numerical tables")
    md = (ROOT / "REPORT.md").read_text()
    html = (base / "written.html").read_text()
    prices = {k: json.loads((base / "network" / f).read_text())
              for k, f in (("Brent", "brent.json"), ("EUR/USD", "forecast.json"))}
    blocks = paper.results(ROOT, prices)
    for name, block in blocks.items():
        assert f"<!-- {name} -->\n\n{block}\n\n<!-- /{name} -->" in md
    assert html.count('src="data:image/png;base64,') == html.count("<figure>") == 7
    assert html.count("<table>") >= len(blocks)
    for doc in ("README.md", "seal.json"):
        link = "../data/holdout_optical/" + doc
        assert f'href="{link}"' in html and (base / link).is_file()
        assert f"]({link})" in (base / "REPORT.md").read_text()
    assert 'src="figures/' not in html and "REFINED_SECTION" not in html
    m = json.loads((base / "refined/metrics.json").read_text())
    assert m["fit"]["ids"] == m["original_train"]["ids"]
    assert m["calibration"]["ids"] == m["original_calibration"]["ids"]
    sets = [set(v["ids"]) for v in (m["fit"], m["calibration"],
                                    m["denmark"]["test"], m["usa"]["test"])]
    assert len(set.union(*sets)) == sum(map(len, sets))
    assert (m["denmark"]["refined"]["tp"], m["usa"]["refined"]["tp"]) == (36, 104)
    groups = m["usa"]["refined_reference_groups"]
    assert {k: (v["matched"], v["references"]) for k, v in groups.items()} == {
        "short_le_6": (19, 196), "short_gt_6": (85, 382),
        "centered": (87, 343), "off_center": (17, 235),
        "single": (74, 192), "multiple": (30, 386),
    }


def test_us_recall_reconciles_with_full_sample():
    groups = {name: {"matched": 0, "references": 0}
              for name in ("short_le_6", "short_gt_6", "centered", "off_center", "single", "multiple")}
    sample = {"refined": {"tp": 0, "fn": 0}, "refined_reference_groups": groups}
    assert paper.us_recall(sample).count("—") == 6
    groups["single"]["references"] = 1
    with pytest.raises(ValueError, match="disagree"):
        paper.us_recall(sample)


def test_finnish_public_commitment_and_aggregate_arithmetic():
    """Auditable on a clean checkout, including systems without PyTorch."""
    from hashlib import sha256

    folder = ROOT / "data/holdout_optical"
    seal = folder / "seal.json"
    receipt = json.loads(seal.read_bytes())["sha256"]
    verified = json.loads((folder / "results.json").read_bytes())
    assert verified["seal_sha256"] == sha256(seal.read_bytes()).hexdigest()
    assert verified["documented_empty_scenes"] == 0
    assert verified["empty_scene_false_alarm_rate"] is None
    for key, name in {
        "scorer": "optical_score.py", "overlap_code": "optical_overlap.py", "audit_code": "optical_audit.py",
        "source_adapter": "optical_source.py", "inference": "optical.py", "reconstruction": "optical_freeze.py",
    }.items():
        assert receipt.get(key, receipt["pins"].get(key)) == sha256((ROOT/"oilwatch"/name).read_bytes()).hexdigest()
    for name, digest in receipt["pins"].items():
        if "." in name:
            assert sha256((folder / name).read_bytes()).hexdigest() == digest
    for name, digest in json.loads((folder / "freeze.json").read_bytes())["sha256"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    assert receipt["pins"]["weights"] == (folder / "weights.sha256").read_text().strip()
    overlap = (folder / "overlap.json").read_bytes()
    assert receipt["overlap_report"] == sha256(overlap).hexdigest()
    assert receipt["roster"] == json.loads(overlap)["roster_sha256"]
    assert receipt["window_digests"] == json.loads(overlap)["window_digests_sha256"]
    assert verified["primary"]["counts"]["planned"] == 125
    c = verified["sensitivity_all"]["counts"]
    assert c["eligible"] == receipt["eligible_windows"] == json.loads(overlap)["scanned_windows"]
    assert (c["planned"], c["layer_boxes"]) == (150, 1627)
    for row in [*verified["scenes"], verified["primary"], verified["sensitivity_all"]]:
        counts = row["counts"]
        labels, preds = counts["references"], counts["predictions"]
        assert labels + counts["outside_grid"] + counts["in_rejected"] == counts["layer_boxes"]
        assert 0 <= counts["predictions_without_reference"] <= preds
        assert 0 <= counts["windows_without_reference"] <= counts["eligible"] <= counts["planned"]
        assert 0 <= row["0.75"]["matches"] <= row["0.50"]["matches"] <= min(preds, labels)
        for key in ("0.50", "0.75"):
            m = row[key]
            hits = m["matches"]
            assert m["unmatched_predictions"] + hits == preds
            assert m["unmatched_references"] + hits == labels
            assert m["label_precision"] == (hits / preds if preds else None)
            assert m["label_recall"] == (hits / labels if labels else None)
            assert m["label_f1"] == (2*hits/(preds+labels) if preds+labels else None)
            if hits:
                assert float(key) <= m["mean_matched_iou"] <= 1
            else:
                assert m["mean_matched_iou"] is None
    md = (ROOT / "REPORT.md").read_text()
    for name, block in paper.optical_tables(ROOT).items():
        assert f"<!-- {name} -->\n\n{block}\n\n<!-- /{name} -->" in md
