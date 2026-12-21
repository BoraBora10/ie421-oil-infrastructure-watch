"""Check the results summary command on synthetic and saved metrics."""

import json

import pytest

from oilwatch import summary


def make_doc(tp, fp, fn, scored, skipped, pairs, correct, changed, changed_correct, false_switches):
    box = {"tp": tp, "fp": fp, "fn": fn, "precision": 0.5, "recall": 0.25, "f1": 0.333,
           "mean_iou": 0.75, "count_mae": 1.5, "scored_count": scored, "skipped_count": skipped}
    return {"boxes": {"tank": dict(box), "vessel": dict(box)},
            "berths": {"pair_count": pairs, "correct": correct, "changed": changed,
                       "changed_correct": changed_correct, "false_switches": false_switches}}


@pytest.fixture
def docs():
    return {
        "Study": make_doc(3, 2, 1, 4, 1, 6, 5, 3, 2, 1),
        "Holdout": make_doc(0, 0, 0, 0, 2, 0, 0, 0, 0, 0),
        "Audit": make_doc(1, 0, 0, 1, 0, 2, 2, 1, 1, 0),
    }


def write_outputs(root, docs):
    for name, relative in summary.SERIES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(docs[name]), encoding="utf-8")


def test_summarize_extracts_box_and_berth_rows(docs):
    result = summary.summarize(docs)
    assert [r["series"] for r in result["boxes"]] == ["Study", "Study", "Holdout", "Holdout", "Audit", "Audit"]
    assert [r["class"] for r in result["boxes"][:2]] == ["tank", "vessel"]
    first = result["boxes"][0]
    assert (first["tp"], first["fp"], first["fn"]) == (3, 2, 1)
    assert (first["scored"], first["skipped"]) == (4, 1)
    assert first["precision"] == 0.5
    assert result["berths"][0] == {
        "series": "Study", "pairs": 6, "correct": 5, "changed": 3,
        "changed_correct": 2, "false_switches": 1,
    }


def test_format_summary_prints_counts_and_missing_ratios(docs):
    result = summary.summarize(docs)
    result["boxes"][0]["precision"] = None
    text = summary.format_summary(result)
    assert "Rotterdam results summary" in text
    assert "4/5" in text and "3/2/1" in text
    assert "2/3" in text
    assert "—" in text


def test_cli_reads_outputs_directory(tmp_path, capsys, docs):
    write_outputs(tmp_path, docs)
    summary.main(["--outputs", str(tmp_path)])
    out = capsys.readouterr().out
    assert "Rotterdam results summary" in out
    assert "Study" in out and "Holdout" in out and "Audit" in out


def test_cli_json_flag(tmp_path, capsys, docs):
    write_outputs(tmp_path, docs)
    summary.main(["--outputs", str(tmp_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload == summary.summarize(docs)


def test_missing_outputs_exits_with_hint(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        summary.main(["--outputs", str(tmp_path)])
    assert excinfo.value.code == 1


def test_saved_outputs_match_the_summary():
    if not (summary.OUTPUTS / "holdout" / "metrics.json").is_file():
        pytest.skip("Run python -m oilwatch once to generate outputs")
    result = summary.summarize(summary.load())
    holdout = next(r for r in result["boxes"] if r["series"] == "Holdout" and r["class"] == "vessel")
    assert holdout["scored"] == 8
    assert (holdout["tp"], holdout["fp"], holdout["fn"]) == (8, 2, 3)
