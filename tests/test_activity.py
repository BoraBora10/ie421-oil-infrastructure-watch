"""Offline tests for the descriptive PortWatch comparison."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from oilwatch import activity


ROOT = Path(__file__).resolve().parents[1]


def scene(port, month, x):
    return {"port": port, "month": month, "occupied_fraction": x,
            "observed": month + "-15T12:00:00Z", "available": None}


class ActivityTest(unittest.TestCase):
    def test_snapshot_coverage_calendar_and_checksum(self):
        source, rates = activity._snapshot(ROOT)
        self.assertEqual(len(source["ports"]), 14)
        self.assertEqual(len(rates), 336)
        self.assertEqual(sum(r["days"] for r in rates.values()), 14 * 731)
        self.assertEqual(rates["augusta", "2023-02"]["daily_tanker_calls"], 118 / 28)
        self.assertEqual(rates["augusta", "2024-02"]["days"], 29)
        self.assertEqual(source["ports"]["ceyhan"]["portid"], "port162")
        with patch.object(Path, "read_bytes", return_value=b"changed"):
            with self.assertRaisesRegex(ValueError, "checksum"):
                activity.summarize([], ROOT)

    def test_within_port_correlations_and_equal_port_weight(self):
        _, rates = activity._snapshot(ROOT)
        data = []
        for i, m in enumerate(activity.MONTHS):
            data.append(scene("augusta", m, rates["augusta", m]["daily_tanker_calls"] / 10))
            if i < 4:
                data.append(scene("bilbao", m, 1 - rates["bilbao", m]["daily_tanker_calls"] / 10))
            data.append(scene("ceyhan", m, 0))
        out = activity.summarize(reversed(data), ROOT)
        self.assertEqual(out["total_months"], 336)
        self.assertEqual(out["matched_months"], 52)
        self.assertEqual(out["matched_ports"], 3)
        self.assertEqual(out["estimable_ports"], 2)
        self.assertAlmostEqual(out["ports"]["augusta"]["pearson_r"], 1)
        self.assertAlmostEqual(out["ports"]["bilbao"]["pearson_r"], -1)
        self.assertAlmostEqual(out["median_pearson_r"], 0)
        self.assertEqual(out["ports"]["ceyhan"]["undefined_reason"], "constant_series")
        self.assertIsNone(out["ports"]["ceyhan"]["pearson_r"])
        json.dumps(out, allow_nan=False)

    def test_skip_gaps_and_mismatched_utc_month_without_imputing(self):
        rows = [scene("sines", m, v) for m, v in zip(
            activity.MONTHS, (0, None, 1, 0.5, float("nan"))
        )]
        rows[3]["observed"] = "2023-04-01T01:00:00+02:00"
        out = activity.summarize(rows, ROOT)
        site = out["ports"]["sines"]
        self.assertEqual([p["month"] for p in site["pairs"]], ["2023-01", "2023-03"])
        self.assertEqual(site["pairs"][0]["occupied_fraction"], 0)
        self.assertEqual(site["mean_occupied_fraction"], 0.5)
        self.assertEqual(site["undefined_reason"], "fewer_than_three_pairs")
        self.assertEqual(len(site["skipped"]), 22)
        self.assertIsNone(out["median_pearson_r"])
        with self.assertRaises(ValueError):
            activity.summarize(rows * 2, ROOT)
        with self.assertRaises(ValueError):
            activity.summarize([scene("unknown", "2023-01", 0)], ROOT)


if __name__ == "__main__":
    unittest.main()
