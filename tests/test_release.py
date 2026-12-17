"""Check the reader-facing project with and without the local data cache."""

import json
from pathlib import Path
import re

from PIL import Image
import pytest

from oilwatch import paper

ROOT = paper.ROOT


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
