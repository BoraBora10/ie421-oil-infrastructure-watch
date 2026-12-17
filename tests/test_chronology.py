"""Chronology assertions use synthetic pixels and no external annotations."""

import json
import unittest
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import numpy as np

from oilwatch import chronology, forecast, learned, network


ROOT = Path(__file__).resolve().parents[1]
APRIL = "S2B_31UET_20230403_0_L2A"
LATE = "S2A_31UET_20230518_0_L2A"  # recorded by STAC in 2026
LATER_YEAR = "S2A_31UET_20240429_0_L2A"
ZONES = {
    "west": [[1, 1], [9, 1], [9, 10], [1, 10]],
    "east": [[12, 1], [20, 1], [20, 10], [12, 10]],
}


def _scene(sid, observed, size, level):
    width, height = size
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[2:8, 14:18, :] = level
    return {
        "id": sid, "datetime": observed, "rgb": pixels,
        "valid": np.ones((height, width), dtype=bool),
        "zones": {"west": 0, "east": 1}, "vessel_count": 1,
    }


def _training():
    ids = [APRIL, LATE, LATER_YEAR]
    site = {"window": list(learned.TRAIN_WINDOW), "berths": ZONES, "scenes": ids}
    scenes = [_scene(sid, chronology.CATALOG[sid][0], site["window"][2:], 160) for sid in ids]
    labels = {(sid, zone): int(zone == "east") for sid in ids for zone in ZONES}
    # A late acquisition must never enter even training-label validation.
    labels[LATE, "west"] = "not yet available"
    return [(site, scenes, labels)]


def _ports():
    scenes = []
    for i, month in enumerate(forecast.MONTHS):
        sid = "S2A_30UYV_" + month.replace("-", "") + "15_0_L2A"
        scene = _scene(sid, month + "-15T10:00:00Z", (24, 16), 160 if i % 2 else 0)
        scene.update(
            created=month + "-15T12:00:00Z", updated=month + "-15T14:00:00Z",
            selection_cutoff=forecast._shift(month, 1) + "-08T00:00:00Z",
        )
        scenes.append(scene)
    site = {"slug": "external", "window": [0, 0, 24, 16], "berths": ZONES,
            "scenes": [s["id"] for s in scenes]}
    return [(site, scenes)]


def _run(training=None, ports=None):
    ports = _ports() if ports is None else ports
    return chronology.replay(ROOT, _training() if training is None else training,
                             ports, network.panel_rows(ports))


class ChronologyTest(unittest.TestCase):
    def test_earlier_reviews_only_and_strict_release_cutoff(self):
        training = _training()
        catalog, examples = chronology._training(training)
        self.assertEqual(catalog[APRIL]["selection_closed"], "2023-04-16T00:00:00Z")
        self.assertEqual(catalog[LATER_YEAR]["selection_closed"], "2024-05-01T00:00:00Z")
        fits = chronology._models(catalog, examples, 0)
        self.assertFalse(fits["2023-05"]["model_ready"])
        self.assertEqual(fits["2023-06"]["scene_ids"], [APRIL])
        self.assertEqual(fits["2024-05"]["scene_ids"], [APRIL])
        self.assertEqual(fits["2024-06"]["scene_ids"], [APRIL, LATER_YEAR])
        for fit in fits.values():
            self.assertNotIn(LATE, fit["scene_ids"])
            if fit["model_ready"]:
                self.assertLess(fit["latest_review"], fit["freeze"])
        # An update on May 18 plus 14 days is exactly the June model freeze.
        early = training[0][1][0]
        early.update(created="2023-04-05T00:00:00Z", updated="2023-05-18T00:00:00Z")
        catalog, examples = chronology._training(training)
        fits = chronology._models(catalog, examples, 0)
        self.assertFalse(fits["2023-06"]["model_ready"])
        self.assertTrue(fits["2023-07"]["model_ready"])
        self.assertFalse(chronology._models(catalog, examples, 30)["2023-07"]["model_ready"])

    def test_future_training_pixels_and_labels_cannot_change_earlier_outputs(self):
        with patch.object(learned, "_train", side_effect=AssertionError("full-sample fit")):
            original = _run()
        changed = _training()
        changed[0][1][-1]["rgb"][:] = 0
        changed[0][2][LATER_YEAR, "east"] = 0
        replay = _run(training=changed)
        for month, fit in original["fits"].items():
            if month < "2024-06":
                self.assertEqual(fit, replay["fits"][month])
        self.assertNotEqual(original["fits"]["2024-06"], replay["fits"]["2024-06"])
        for key in ("eurusd", "brent"):
            earliest = original[key]["panel"]["predictions"][0]
            self.assertLess(earliest["month"], "2024-06")
            self.assertEqual(earliest, replay[key]["panel"]["predictions"][0])
        for a, b in zip(original["signals"], replay["signals"]):
            if a["month"] < "2024-06":
                self.assertEqual(a, b)

    def test_shared_support_disjoint_outcomes_and_delays(self):
        ports = _ports()
        last = ports[0][1][-1]
        last["updated"] = last["selection_cutoff"]
        out = _run(ports=ports)
        self.assertEqual(out["signals"][-1]["skip_reason"], "available_at_or_after_origin")
        self.assertIsNone(out["signals"][-1]["shape_fraction"])
        self.assertIsNone(out["signals"][-1]["learned_fraction"])
        for symbol, first in [("eurusd", "2024-03"), ("brent", "2024-05")]:
            run = out[symbol]["panel"]
            self.assertEqual(run["predictions"][0]["target_month"], first)
            self.assertEqual(run["predictions"][-1]["target_month"], "2025-01")
            self.assertEqual(run["coverage"]["skip_counts"]["model_unavailable"], 5)
            for row in run["predictions"]:
                self.assertEqual(row["contributors"], ["external"])
                self.assertLess(row["origin"][:7], row["target_month"])
                self.assertGreaterEqual(min(row["training_target_months"]), "2023-08")
                self.assertLess(max(row["training_target_months"]), row["origin"][:7])
            gap = fmean(r["absolute_delta"]["shape"] for r in run["predictions"])
            self.assertAlmostEqual(gap, run["paired"]["shape"]["mae_delta"])
            self.assertAlmostEqual(gap, run["metrics"]["learned"]["mae"] - run["metrics"]["shape"]["mae"])
            delayed = out[symbol]["delays"]["30"]["panel"]
            self.assertIsNone(delayed["metrics"]["learned"]["mae"])
            self.assertEqual(delayed["predictions"], [])
        json.dumps(out, allow_nan=False)

    def test_reject_holdout_external_training_and_misaligned_metadata(self):
        training = _training()
        training[0][1][0]["id"] = "S2A_31UET_20250403_0_L2A"
        with self.assertRaisesRegex(ValueError, "Unknown Rotterdam"):
            chronology._training(training)
        with self.assertRaisesRegex(ValueError, "training window"):
            chronology._training([(*_ports()[0], {})])
        ports = _ports()
        rows = network.panel_rows(ports)
        rows[0]["month"] = "2025-01"
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            chronology._external(ports, rows)


if __name__ == "__main__":
    unittest.main()
