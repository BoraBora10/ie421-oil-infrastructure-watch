"""Synthetic sensitivity checks for the unchanged tank and change detectors."""

from collections import Counter
from math import sqrt

import numpy as np

from .assessment import tank_stability
from .detection import analyze
from .metrics import match_boxes


SEED = 421
TRIALS = 16
SITE = {"tank_area": [[0, 0], [63, 0], [63, 63], [0, 63]], "berths": {}}
Y, X = np.ogrid[0.5:64, 0.5:64]


def _frame(centers, noise, *, shift=0, contrast=145, mask=0, clip=False):
    """Sample radius-four discs at pixel centers and use the production SCL gate."""
    light = 45 + noise
    offset = shift / sqrt(2)
    for x, y in centers:
        disc = (X - x - offset) ** 2 + (Y - y - offset) ** 2 <= 4**2
        light[disc] += contrast
    rgb = np.repeat(np.clip(light, 1, 254).astype(np.uint8)[:, :, None], 3, axis=2)
    scl = np.full(light.shape, 5, dtype=np.uint8)
    if mask:
        scl[13 - mask:13 + mask, 13 - mask:13 + mask] = 9
    if clip:
        rgb[13, 13] = 255
    return analyze(rgb, scl, {}, SITE)


def _event(kind, center):
    x, y = center
    return {"kind": kind, "box": [x - 4, y - 4, x + 4, y + 4]}


def _cases(rng):
    # Pair the same noise and subpixel grid placement across nuisance conditions.
    grid = np.array([(x, y) for y in (13.5, 32.5, 51.5) for x in (13.5, 32.5, 51.5)])
    grid += rng.uniform(-0.5, 0.5, size=2)
    first_noise, second_noise = rng.normal(0, 5, (2, 64, 64))
    baseline = grid[:-1]
    before = _frame(baseline, first_noise)
    removed = _event("disappeared", grid[0])
    added = _event("appeared", grid[-1])
    removal = _frame(baseline[1:], second_noise)
    yield "stable", before, _frame(baseline, second_noise), []
    yield "addition", before, _frame(grid, second_noise), [added]
    yield "removal", before, removal, [removed]
    yield "swap", before, _frame(grid[1:], second_noise), [removed, added]
    yield "shift_1px", before, _frame(baseline, second_noise, shift=1), []
    yield "shift_3px", before, _frame(baseline, second_noise, shift=3), []
    yield "lower_contrast", before, _frame(baseline, second_noise, contrast=40), []
    yield "masked_removal", before, _frame(baseline[1:], second_noise, mask=3), [removed]
    yield "clipped_removal", _frame(baseline, first_noise, clip=True), removal, [removed]
    yield "obscured_removal", before, _frame(baseline[1:], second_noise, mask=10), [removed]


def _score(before, after, truth):
    result = tank_stability(before, after)
    counts = Counter(pairs=1, truth_events=len(truth))
    if result is None:
        counts.update(abstained_pairs=1, fn=len(truth))
        return counts
    visible = [r for r in result["unmatched"] if not r["suppressed"]]
    withheld = len(result["unmatched"]) - len(visible)
    matches = 0
    for kind in ("appeared", "disappeared"):
        expected = [e["box"] for e in truth if e["kind"] == kind]
        predicted = [e["box"] for e in visible if e["kind"] == kind]
        matches += len(match_boxes(expected, predicted, 0.5))
    delta = sum(1 if event["kind"] == "appeared" else -1 for event in truth)
    counts.update(
        tp=matches, fp=len(visible) - matches, fn=len(truth) - matches,
        false_alarm_pairs=int(not truth and bool(visible)),
        withheld_events=withheld, withheld_pairs=int(withheld > 0),
        correct_count_delta_pairs=int(after["tank_count"] - before["tank_count"] == delta),
        exact_spatial_pairs=int(len(truth) == matches == len(visible) and not withheld),
    )
    return counts


def run_stress():
    """Measure synthetic event recovery and failure modes without any real imagery."""
    rng = np.random.default_rng(SEED)
    totals = {}
    for _ in range(TRIALS):
        for name, before, after, truth in _cases(rng):
            totals.setdefault(name, Counter()).update(_score(before, after, truth))

    rows = []
    for name, c in totals.items():
        emitted = c["tp"] + c["fp"]
        rows.append({
            "case": name, "pairs": c["pairs"], "truth_events": c["truth_events"],
            "tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
            "precision": c["tp"] / emitted if emitted else None,
            "recall": c["tp"] / c["truth_events"] if c["truth_events"] else None,
            "false_alarm_pairs": c["false_alarm_pairs"] if not c["truth_events"] else None,
            "withheld_events": c["withheld_events"], "withheld_pairs": c["withheld_pairs"],
            "abstained_pairs": c["abstained_pairs"],
            "count_scored_pairs": c["pairs"] - c["abstained_pairs"],
            "correct_count_delta_pairs": c["correct_count_delta_pairs"],
            "exact_spatial_pairs": c["exact_spatial_pairs"],
        })
    return {
        "seed": SEED, "trials_per_case": TRIALS, "cases": rows,
        "methodology": (
            "Synthetic 64 × 64 grayscale RGB with eight radius-4 discs on a 3 × 3 grid "
            "at 19 px spacing. Each trial varies the common grid offset by up to half a pixel "
            "per axis and adds independent Gaussian noise (SD 5) to each image. Paired cases "
            "reuse this noise. Background 45, disc contrast 145 or 40. Positive diagonal shifts "
            "have Euclidean length 1 or 3 px. The swap removes the northwest disc and adds "
            "the southeast disc. Removal tests mask 6 × 6 or 20 × 20 pixels after removal "
            "or clip one central pixel before removal. Match emitted events by direction "
            "and IoU ≥ 0.5 against 8 × 8 disc bounds. Withheld candidates and whole-pair "
            "abstentions cannot recover a true event. Exact spatial success requires all "
            "events, no extras and no withholding or abstention. Count deltas use available "
            "pairs. False-alarm pairs apply only to zero-event cases. Physical change "
            "accuracy remains unmeasured."
        ),
    }
