"""Print a compact summary of the latest Rotterdam results."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
SERIES = (
    ("Study", "metrics.json"),
    ("Holdout", "holdout/metrics.json"),
    ("Audit", "audit/metrics.json"),
)
CLASSES = ("tank", "vessel")


def load(outputs=OUTPUTS):
    """Read the three saved metrics documents, keyed by series name."""
    docs = {}
    for name, relative in SERIES:
        path = Path(outputs) / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run `python -m oilwatch` first.")
        docs[name] = json.loads(path.read_text(encoding="utf-8"))
    return docs


def summarize(docs):
    """Extract the headline box scores and berth transitions from each series."""
    boxes, berths = [], []
    for name, doc in docs.items():
        for kind in CLASSES:
            box = doc["boxes"][kind]
            boxes.append({
                "series": name, "class": kind,
                "scored": box["scored_count"], "skipped": box["skipped_count"],
                "tp": box["tp"], "fp": box["fp"], "fn": box["fn"],
                "precision": box["precision"], "recall": box["recall"], "f1": box["f1"],
                "mean_iou": box["mean_iou"], "count_mae": box["count_mae"],
            })
        z = doc["berths"]
        berths.append({
            "series": name, "pairs": z["pair_count"], "correct": z["correct"],
            "changed": z["changed"], "changed_correct": z["changed_correct"],
            "false_switches": z["false_switches"],
        })
    return {"boxes": boxes, "berths": berths}


def _fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def format_summary(result):
    lines = ["Rotterdam results summary", ""]
    header = (f"{'Series':<8} {'Class':<7} {'Scored':>7} {'TP/FP/FN':>11} "
              f"{'P':>6} {'R':>6} {'F1':>6} {'IoU':>6} {'MAE':>6}")
    lines += [header, "-" * len(header)]
    for row in result["boxes"]:
        scored = f"{row['scored']}/{row['scored'] + row['skipped']}"
        counts = f"{row['tp']}/{row['fp']}/{row['fn']}"
        lines.append(
            f"{row['series']:<8} {row['class']:<7} {scored:>7} {counts:>11} "
            f"{_fmt(row['precision']):>6} {_fmt(row['recall']):>6} {_fmt(row['f1']):>6} "
            f"{_fmt(row['mean_iou']):>6} {_fmt(row['count_mae'], 2):>6}"
        )
    lines += ["", "Berth transitions", ""]
    header = (f"{'Series':<8} {'Pairs':>6} {'Both correct':>13} "
              f"{'Switches':>9} {'False switches':>15}")
    lines += [header, "-" * len(header)]
    for row in result["berths"]:
        switches = f"{row['changed_correct']}/{row['changed']}"
        lines.append(
            f"{row['series']:<8} {row['pairs']:>6} "
            f"{str(row['correct']) + '/' + str(row['pairs']):>13} {switches:>9} "
            f"{row['false_switches']:>15}"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUTS,
                        help="Directory holding the generated outputs")
    parser.add_argument("--json", action="store_true", help="Print the summary as JSON")
    args = parser.parse_args(argv)
    try:
        docs = load(args.outputs)
    except FileNotFoundError as exc:
        parser.exit(1, f"{exc}\n")
    result = summarize(docs)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_summary(result))


if __name__ == "__main__":
    main()
