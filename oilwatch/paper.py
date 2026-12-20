"""Regenerate quantitative tables and a self-contained, printable copy of REPORT.md."""

import argparse
from base64 import b64encode
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile

import markdown
from PIL import Image, ImageDraw

from .pipeline import ROOT, load_scene
from .report import series_years
from .visuals import _comparison, _text, _time

INK = "#123940"
ACCENT = "#007567"
AMBER = "#ad4806"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(headings, rows):
    def line(cells):
        return "| " + " | ".join(str(v) for v in cells) + " |"
    return "\n".join([line(headings), line(["---"] * len(headings)), *map(line, rows)])


def fmt(n, scale=1, digits=2):
    return "—" if n is None else f"{scale * n:.{digits}f}"


def forecast_graph(series, path):
    """Use separate scales and a continuous calendar, reserving space for missing months."""
    image = Image.new("RGB", (1720, 1080), "#f5f6f1")
    draw = ImageDraw.Draw(image)
    _text(draw, 56, 57, "Monthly reference moves and forecasts", 43, INK, True)
    _text(draw, 57, 113, "Log change in basis points    /    January 2024 – February 2025", 27)
    for i, (name, color) in enumerate([("Observed", INK), ("Ridge", AMBER), ("Past mean", ACCENT)]):
        x = 933 + i * 240
        draw.rectangle((x, 103, x + 24, 123), fill=color)
        _text(draw, x + 36, 112, name, 25, color, True)
    for j, (label, f) in enumerate(series.items()):
        rows = f["panel"]["predictions"]
        maximum = max([abs(r[k] * 10000) for r in rows for k in ("actual", "model", "mean")] or [1])
        limit = max(100, 100 * int(maximum / 100 + 1))
        y = 376 + 432 * j
        _text(draw, 56, y - 190, label, 32, INK, True)
        for value in [-limit, 0, limit]:
            level = y - value * 144 / limit
            draw.line((151, level, 1660, level), fill=("#829294" if not value else "#d3dddc"), width=2)
            _text(draw, 137, level, value, 23, INK, anchor="rm")
        indexed = {r["target_month"]: r for r in rows}
        for i in range(14):
            x = 207 + 107 * i
            key = f"{2024 + i // 12}-{i % 12 + 1:02d}"
            _text(draw, x, y + 171, key[2:].replace("-", "/"), 24, INK, anchor="mm")
            row = indexed.get(key)
            if row is None:
                draw.rectangle((x - 44, y - 143, x + 44, y + 143), fill="#e4e8e5")
                _text(draw, x, y, "N/A", 24, INK, True, "mm")
                continue
            for offset, field, color in [(-24, "actual", INK), (0, "model", AMBER), (24, "mean", ACCENT)]:
                h = y - row[field] * 10000 * 144 / limit
                draw.rectangle((x + offset - 10, min(h, y), x + offset + 10, max(h, y)), fill=color)
    _text(draw, 57, 1044, "N/A = insufficient port coverage    •    Zero change lies on each center line    •    EIA and ECB", 25)
    image.save(path)


def detector_graph(report, path):
    image = Image.new("RGB", (1760, 720), "#f5f6f1")
    draw = ImageDraw.Draw(image)
    _text(draw, 55, 58, "Vessel localization across two regions", 42, INK, True)
    _text(draw, 55, 115, "Vessel F1 at IoU 0.50    /    identical fitting and calibration groups", 27)
    colors = [ACCENT, AMBER, "#53697a"]
    for x, color, name in zip([1100, 1315, 1530], colors, ["Revised", "Original", "Shape"]):
        draw.rectangle((x, 65, x + 23, 88), fill=color)
        _text(draw, x + 36, 76, name, 26, color, True)
    _text(draw, 56, 190, "Danish calibration    /    82 patches", 32, INK, True)
    _text(draw, 960, 190, "Evaluation    /    frozen cutoffs", 32, INK, True)
    for i in range(7):
        y = 585 - 54 * i
        draw.line((130, y, 823, y), fill="#c8d6d3", width=2)
        _text(draw, 111, y, f"{i / 10:.1f}", 25, anchor="rm")
    for i, name in enumerate(("calibration", "original_calibration")):
        values = report[name]
        points = []
        for j, item in enumerate(values["sweep"]):
            x = 130 + j * 693 / (len(values["sweep"]) - 1)
            y = 585 - 540 * item["f1"]
            points.append((x, y))
            if not i and j in (0, 3, 6, 9, 13):
                _text(draw, x, 620, f"{item['threshold']:.2f}", 25, anchor="mm")
            if item["threshold"] == values["threshold"]:
                draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=colors[i])
                _text(draw, x, y - 32 if not i else y + 38, f"{item['threshold']:.2f}",
                      25, colors[i], True, "mm")
        draw.line(points, fill=colors[i], width=6)
    _text(draw, 474, 678, "Confidence cutoff", 25, INK, True, "mm")
    for index, (code, label) in enumerate([("denmark", "Denmark"), ("usa", "US")]):
        y = 257 + index * 206
        _text(draw, 960, y + 46, label, 26, INK, True)
        for j, key in enumerate(("refined", "original", "baseline")):
            val = report[code][key]["f1"]
            top = y + j * 47
            end = 1130 + 660 * val
            draw.rectangle((1130, top, end, top + 29), fill=colors[j])
            _text(draw, end + 12, top + 14, f"{val:.3f}", 25, colors[j], True)
    _text(draw, 960, 678, "74 Danish and 401 US patches    /    all boxes", 24)
    image.save(path)


def figures(root, path, prices):
    path.mkdir(exist_ok=True, parents=True)
    base = root / "outputs"
    for name in ["atlas", "panel"]:
        copyfile(base / "network" / (name + ".png"), path / (name + ".png"))
    for name in ["timeline", "berth_series"]:
        copyfile(base / (name + ".png"), path / (name + ".png"))
    site = read(root / "data/site.json")
    pins = read(root / "data/checksums.json")
    scenes = [load_scene(sid, site, pins, True) for sid in site["scenes"]
              if sid.split("_")[2] in ("20240519", "20240623")]
    if len(scenes) != 2:
        raise ValueError("The illustrated Rotterdam pair has changed. Review the report.")
    _comparison(scenes, site, _time(scenes[0])).save(path / "switch.png")
    forecast_graph(prices, path / "forecasts.png")
    detector_graph(read(base / "refined/metrics.json"), path / "detectors.png")


BOX_COLUMNS = ["Method", "Images", "TP/FP/FN", "P", "R", "F1", "IoU", "F1@.75", "Empty FP"]


def box_row(name, sample, score):
    return [name, sample["patches"], "/".join(str(score[k]) for k in ("tp", "fp", "fn")),
            *[fmt(score[k], 1, 4) for k in ("precision", "recall", "f1", "mean_iou")],
            fmt(score["iou_075"]["f1"], 1, 4),
            f"{score['empty_false_alarm_patches']}/{sample['empty']}"]


def us_recall(report):
    """Render three overlapping views of the same full US reference sample."""
    groups = report["refined_reference_groups"]
    scores = report["refined"]
    expected = (scores["tp"], scores["tp"] + scores["fn"])

    def cell(key):
        hits, n = groups[key]["matched"], groups[key]["references"]
        return f"{hits}/{n} ({hits/n:.1%})" if n else "—"

    rows = []
    for label, first, second in [
        ("Shorter side ≤6 px vs >6 px", "short_le_6", "short_gt_6"),
        ("Centered vs off-center", "centered", "off_center"),
        ("One vs multiple labeled vessels in patch", "single", "multiple"),
    ]:
        totals = tuple(groups[first][k] + groups[second][k] for k in ("matched", "references"))
        if totals != expected:
            raise ValueError(f"Subgroup counts disagree with full US evaluation for {label}")
        rows.append([label, cell(first), cell(second)])
    return table(["Reference groups", "First group", "Second group"], rows)


def optical_tables(root):
    """Use published aggregates, checking them against a local replay if available."""
    folder = root / "data/holdout_optical"
    report = read(folder / "results.json")
    local = root / "outputs/optical/verified/metrics.json"
    if local.exists() and report != read(local):
        raise ValueError("Finnish replay disagrees with published aggregates")
    if report["seal_sha256"] != sha256((folder / "seal.json").read_bytes()).hexdigest():
        raise ValueError("Unexpected Finnish run commitment")
    dates, pooled = [], []
    records = report["scenes"]
    extra, = [s for s in records if s["date"].startswith("2021")]
    primary = [s for s in records if s["date"].startswith("2022")]
    if len(primary) != 5 or len(records) != 6:
        raise ValueError("Incomplete Finnish roster")
    for row in sorted(records, key=lambda r: r["date"]):
        c, d = row["counts"], row["date"]
        dates.append([f'{d[:4]}-{d[4:6]}-{d[6:]}', row["tile"],
                      f'{c["eligible"]}/{c["planned"]}', f'{c["references"]}/{c["layer_boxes"]}',
                      c["predictions"], row["0.50"]["matches"], row["0.75"]["matches"]])
    for name, row, group in [("2022", report["primary"], primary), ("2021", extra, [extra]),
                             ("All six", report["sensitivity_all"], records)]:
        c = row["counts"]
        if any(v != sum(s["counts"][k] for s in group) for k, v in c.items()):
            raise ValueError("Finnish count totals disagree")
        for key in ("0.50", "0.75"):
            m = row[key]
            if m["matches"] != sum(s[key]["matches"] for s in group):
                raise ValueError("Finnish match totals disagree")
            pooled.append([name, key, m["matches"], m["unmatched_predictions"],
                           m["unmatched_references"], *[fmt(m[k], 1, 4) for k in
                           ("label_precision", "label_recall", "label_f1", "mean_matched_iou")]])
    return {
        "optical_dates": table(["Date", "Tile", "Windows", "Boxes", "Pred.", "≥ 0.50", "≥ 0.75"], dates),
        "optical_pooled": table(["Set", "IoU", "Hits", "Unpaired pred.", "Misses",
                                 "P′", "Recall", "F1′", "Mean IoU"], pooled),
    }


def results(root, prices):
    base = root / "outputs"
    network = base / "network"
    out = {}
    improved = read(base / "refined/metrics.json")
    rows = []
    for label, subset in [("DK", improved["denmark"]), ("US", improved["usa"]),
                          ("US groups", improved["usa"]["dependence"])]:
        for method in ("refined", "original", "baseline"):
            rows.append(box_row(label + " " + method, subset["test"], subset[method]))
    out["refined"] = table(BOX_COLUMNS, rows)
    out["us_recall"] = us_recall(improved["usa"])
    out.update(optical_tables(root))
    primary = read(base / "ships/metrics.json")
    single = read(base / "ships/single_thread/metrics.json")
    rows = []
    for region in ("all", "components"):
        for name, report, method in [("CNN ×5", primary, "learned"), ("CNN ×1", single, "learned"),
                                     ("Shape", primary, "baseline")]:
            subset = report if region == "all" else report["dependence"]
            sample = report["split"]["test"] if region == "all" else subset["test"]
            rows.append(box_row(name, sample, subset[method]))
    out["ship"] = table(BOX_COLUMNS, rows)
    chrono = read(network / "chronology.json")
    rows = []
    for key in ("brent", "eurusd"):
        for group in [chrono[key], *chrono[key]["delays"].values()]:
            run = group["panel"]
            rows.append([key.upper(), group["delay_days"], run["coverage"]["scored_months"],
                         *[fmt(run["metrics"][k]["mae"], 10000)
                           for k in ("learned", "shape", "mean", "zero")]])
    out["chronology"] = table(["Target", "+days", "n", "Learned", "Shape", "Mean", "Zero"], rows)
    boxes, transitions = [], []
    for folder in (".", "holdout", "audit"):
        scenes = read(base / folder / "observations.json")
        if folder == "holdout" and [s["id"] for s in scenes] != read(root / "data/holdout.json"):
            raise ValueError("Stale holdout observations. Rerun python -m oilwatch before rendering.")
        years = series_years(scenes)
        m = read(base / folder / "metrics.json")
        for key in ["tank", "vessel"]:
            b = m["boxes"][key]
            scored = b["scored_count"]
            total = scored + b["skipped_count"]
            if total != len(scenes):
                raise ValueError(f"Scored and skipped dates disagree with the {folder} observations")
            boxes.append([years + " " + key, f"{scored}/{total}",
                          "/".join(str(b[k]) for k in ("tp", "fp", "fn")),
                          *[fmt(b[k], 1, 3) for k in ("precision", "recall", "f1", "mean_iou")],
                          fmt(b["count_mae"]), fmt(m["boxes_iou_075"][key]["f1"], 1, 3)])
        z, t = m["berths"], m["persistence"]["all"]
        def delta(k):
            v = m["counts"][k]
            n = v["pair_count"]
            return f"{round(n * v['delta_accuracy'])}/{n}" if n else "—"
        transitions.append([years, len(scenes) - 1, delta("tank"), delta("vessel"),
                            f"{t['n']}/{t['n'] + z['skipped_count']}", z["correct"],
                            f"{z['changed_correct']}/{z['changed']}", t["prior_correct"]])
    out["boxes"] = table(["Series", "Dates", "TP/FP/FN", "P", "R", "F1", "IoU", "MAE", "F1@.75"], boxes)
    out["transitions"] = table(["Series", "Pairs", "Tank Δ", "Hull Δ", "Zones used", "Both correct",
                                "Switches correct", "Carry correct"], transitions)
    stress = read(base / "stress.json")["cases"]
    out["stress"] = table(["Scenario", "True events", "TP/FP/FN", "Correct Δ", "Exact spatial",
                           "Withheld pairs", "Abstained"], [
        [s["case"].replace("_", " "), s["truth_events"], "/".join(str(s[k]) for k in ("tp", "fp", "fn")),
         f"{s['correct_count_delta_pairs']}/{s['count_scored_pairs']}" if s["count_scored_pairs"] else "—",
         s["exact_spatial_pairs"], s["withheld_pairs"], s["abstained_pairs"]] for s in stress])
    classifier = read(network / "classifier.json")
    activity = read(network / "activity.json")
    with (network / "panel.csv").open() as f:
        panel = list(csv.DictReader(f))
    sites, individual = [], []
    for slug, score in classifier["ports"].items():
        a = activity["ports"][slug]
        config = next((root / "data" / d / (slug + ".json")) for d in ("ports", "network")
                      if (root / "data" / d / (slug + ".json")).is_file())
        site = read(config)
        rows = [r for r in panel if r["port"] == slug]
        count = lambda k: sum(int(r[k]) for r in rows)
        correct = lambda k: score[k]["tp"] + score[k]["tn"]
        sites.append([site["name"], site["grid"]["tile"], f"{count('usable')}/{count('zones')}",
                      f"{a['matched_months']}/{len(rows)}", score["scored"], score["learned"]["tp"] +
                      score["learned"]["fn"], correct("learned"), correct("baseline"), fmt(a["pearson_r"], 1, 3)])
        def individual_run(f):
            run = f["ports"][slug]
            return [run["coverage"]["scored_months"], *[fmt(run["metrics"][k]["mae"], 10000, 1)
                                                      for k in ("model", "mean", "zero")]]
        individual.append([site["name"], *[v for f in prices.values() for v in individual_run(f)]])
    out["sites"] = table(["Port", "Tile", "Usable zones", "Months", "Scored", "Pos.", "Learned ✓",
                          "Shape ✓", "Calls r"], sites)
    out["individual"] = table(["Port", "Oil n", "Fit", "Mean", "Zero", "FX n", "Fit", "Mean", "Zero"], individual)
    out["cutoffs"] = table(["Target", "Issue after", "n", "Fit MAE", "Mean", "Zero"], [
        [name, label, f[key]["n"], *[fmt(f[key]["metrics"][m]["mae"], 10000)
                                       for m in ("model", "mean", "zero")]]
        for name, f in prices.items()
        for key, label in [("after_last_image_day", "Oct 4"), ("after_last_image_month", "Oct 31")]
    ])
    errors, positions = [], []
    for name, f in prices.items():
        for scenario in (f, *f["delays"].values()):
            p = scenario["panel"]
            errors.append([name, scenario["delay_days"], p["coverage"]["scored_months"],
                           *[fmt(p["metrics"][k][stat], 10000) for stat in ("mae", "rmse")
                             for k in ("model", "mean", "zero")]])
        for key, row in f["paper"].items():
            positions.append([name, key, row["active"], *[fmt(v) for v in row["net_mean_bp"].values()]])
    out["errors"] = table(["Target", "+days", "n", "MAE fit", "Mean", "Zero", "RMSE fit", "Mean", "Zero"], errors)
    out["paper"] = table(["Target", "Sign rule", "Active", "0 bp", "10 bp", "50 bp"], positions)
    rows = []
    for a, b in zip(*[f["panel"]["predictions"] for f in prices.values()], strict=True):
        assert a["contributors"] == b["contributors"] and a["target_month"] == b["target_month"]
        rows.append([a["target_month"], a["origin"][:10], len(a["contributors"]), fmt(a["occupied_fraction"], 1, 3),
                     f"{a['train_n']}/{b['train_n']}",
                     *[fmt(row[k], 10000, 1) for row in (a, b) for k in ("actual", "model", "mean")]])
    out["trials"] = table(["Target", "Issued", "Sites", "x", "Train", "Brent", "Fit", "Mean", "FX", "Fit", "Mean"], rows)
    return out


def generate(refresh=False):
    base = ROOT / "outputs"
    prices = {k: read(base / "network" / f) for k, f in (("Brent", "brent.json"), ("EUR/USD", "forecast.json"))}
    text = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    for key, content in results(ROOT, prices).items():
        begin, end = f"<!-- {key} -->", f"<!-- /{key} -->"
        if text.count(begin) != 1 or text.count(end) != 1:
            raise ValueError("Missing or duplicate table marker " + key)
        text = text[:text.index(begin) + len(begin)] + "\n\n" + content + "\n\n" + text[text.index(end):]
    target = ROOT if refresh else base
    figures(ROOT, target / "figures", prices)
    # The editable original is at the repository root. Both local views live
    # one level below it and share the same evidence files, without duplicating data.
    local = text.replace("](data/holdout_optical/", "](../data/holdout_optical/")
    (target / "REPORT.md").write_text(text if refresh else local, encoding="utf-8")
    html = markdown.markdown(local, extensions=["tables", "fenced_code", "sane_lists"])
    def embed(match):
        data = b64encode((target / match[1]).read_bytes()).decode("ascii")
        return 'src="data:image/png;base64,' + data + '"'
    html = re.sub(r'src="(figures/[a-z_]+\.png)"', embed, html)
    html = re.sub(r'<p>(<img [^>]+>)</p>\s*<p><em>(.*?)</em></p>',
                  r'<figure>\1<figcaption>\2</figcaption></figure>', html)
    css = Path(__file__).with_name("paper.css").read_text()
    printable = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                 '<meta name="viewport" content="width=device-width,initial-scale=1">'
                 '<title>Oil Infrastructure Watch | IE421 research report</title>'
                 f'<style>{css}</style><main>{html}</main></html>')
    (base / "written.html").write_text(printable, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Update the tracked tables and figures in place")
    generate(parser.parse_args().refresh)
