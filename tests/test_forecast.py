"""Offline regression tests for the exploratory forecasts."""

import json
import math
import unittest
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from oilwatch import forecast


ROOT = Path(__file__).resolve().parents[1]


def rows(port="A"):
    return [
        {
            "port": port,
            "month": m,
            "occupied_fraction": (i % 4) / 3,
            "observed": m + "-12T10:00:00Z",
            "available": m + "-14T01:00:00+00:00",
        }
        for i, m in enumerate(forecast.MONTHS)
    ]


class ForecastTest(unittest.TestCase):
    def test_ecb_snapshot_and_month_endpoints(self):
        source, targets = forecast._read_targets(ROOT)
        self.assertEqual(source["series"], "EXR.D.USD.EUR.SP00.A")
        self.assertEqual(sum(t["fixes"] for t in targets.values()), 594)
        self.assertEqual(len(targets), 28)
        march = targets["2023-03"]
        self.assertEqual(march["first_date"], "2023-03-01")
        self.assertEqual(march["last_date"], "2023-03-31")
        self.assertAlmostEqual(march["actual"], math.log(1.0875 / 1.0684))
        with patch.object(Path, "read_bytes", return_value=b"changed"):
            with self.assertRaisesRegex(ValueError, "checksum"):
                forecast.run_backtest(rows(), ROOT)

    def test_expanding_fit_uses_closed_targets_only(self):
        out = forecast.run_backtest(reversed(rows()), ROOT)["ports"]["A"]
        self.assertEqual(out["coverage"]["scored_months"], 14)
        first = out["predictions"][0]
        self.assertEqual(first["month"], "2023-11")
        self.assertEqual(first["latest_usable_at"], "2023-12-01T00:00:00Z")
        self.assertEqual(first["origin"], "2023-12-08T00:00:00Z")
        self.assertEqual(first["first_date"], "2024-01-02")
        self.assertEqual(first["last_date"], "2024-01-31")
        self.assertEqual((first["lead_days"], first["days_to_last"]), (25, 54))
        closed = [f"2023-{m:02d}" for m in range(3, 12)]
        self.assertEqual(first["training_target_months"], closed)
        self.assertEqual(out["predictions"][-1]["target_month"], "2025-02")
        for i, p in enumerate(out["predictions"]):
            self.assertEqual(p["train_n"], i + 9)
            self.assertLess(max(p["training_target_months"]), p["origin"][:7])
            self.assertLess(p["latest_usable_at"], p["origin"])
            self.assertLess(p["origin"][:10], p["first_date"])
            if i:
                self.assertLess(out["predictions"][i - 1]["last_date"], p["first_date"])
        xs = [r["occupied_fraction"] for r in rows()[:9]]
        ys = [r["actual"] for r in out["skipped"][:9]]
        x, y = fmean(xs), fmean(ys)
        beta = sum((u - x) * (v - y) for u, v in zip(xs, ys))
        beta /= 1 + sum((u - x) ** 2 for u in xs)
        self.assertAlmostEqual(first["mean"], y)
        self.assertEqual(first["zero"], 0)
        self.assertAlmostEqual(first["model"], y + beta * (2 / 3 - x))

    def test_current_and_future_labels_cannot_change_prediction(self):
        original = forecast.run_backtest(rows(), ROOT)["panel"]["predictions"][0]
        source, targets = forecast._read_targets(ROOT)
        for month in targets:
            if month >= "2023-12":  # current, unresolved target and all later labels
                targets[month]["actual"] += 100
        data = rows()
        data[9]["occupied_fraction"] = 0  # target still open at December issue
        for r in data[11:]:
            r["occupied_fraction"] = None
            r["available"] = None
        with patch.object(forecast, "_read_targets", return_value=(source, targets)):
            new = forecast.run_backtest(data, ROOT)["panel"]["predictions"][0]
        self.assertNotEqual(new["actual"], original["actual"])
        for key in ("model", "slope", "mean", "zero", "training_target_months"):
            self.assertEqual(new[key], original[key])

    def test_missing_months_and_late_updates_never_shift_the_horizon(self):
        data = rows()
        data[5]["available"] = "2023-07-08T02:00:00+02:00"  # exactly at origin
        del data[3]
        out = forecast.run_backtest(data, ROOT)["panel"]
        self.assertEqual(out["coverage"]["eligible_months"], 22)
        self.assertEqual(out["coverage"]["skip_counts"]["missing_row"], 1)
        self.assertEqual(out["coverage"]["skip_counts"]["available_at_or_after_origin"], 1)
        first = out["predictions"][0]
        self.assertEqual(first["month"], "2023-11")
        self.assertEqual(first["target_month"], "2024-01")
        self.assertEqual(first["training_target_months"],
                         ["2023-03", "2023-04", "2023-05", "2023-07", "2023-09", "2023-10", "2023-11"])
        source, targets = forecast._read_targets(ROOT)
        del targets["2024-01"]
        with patch.object(forecast, "_read_targets", return_value=(source, targets)):
            out = forecast.run_backtest(data, ROOT)["panel"]
        self.assertEqual(out["coverage"]["skip_counts"]["missing_target"], 1)
        self.assertEqual(out["predictions"][0]["target_month"], "2024-02")
        self.assertNotIn("2024-01", out["predictions"][-1]["training_target_months"])

    def test_fixed_panel_threshold_and_contributors(self):
        a, b, c = rows("A"), rows("B"), rows("C")
        for r in b:
            r["occupied_fraction"] = 0.0
        c[10]["available"] = "2024-01-01T00:00:00Z"
        b[11]["occupied_fraction"] = c[11]["occupied_fraction"] = None
        out = forecast.run_backtest(c + b + a, ROOT, ports=["A", "B", "C", "D"])
        panel = out["panel"]
        self.assertEqual(panel["coverage"]["minimum_sites"], 2)
        self.assertEqual(panel["coverage"]["skip_counts"]["insufficient_panel"], 1)
        first = panel["predictions"][0]
        self.assertEqual(first["contributors"], ["A", "B"])
        self.assertEqual(first["occupied_fraction"], 1 / 3)
        self.assertEqual(out["ports"]["D"]["coverage"]["skip_counts"], {"missing_row": 24})
        self.assertIsNone(out["ports"]["D"]["metrics"]["mean"]["rmse"])
        self.assertEqual(out["ports"]["B"]["paired"]["mean"]["ties"], 13)
        odd = forecast.run_backtest(a, ROOT, ports=["A", "B", "C"])["panel"]
        self.assertEqual(odd["coverage"]["minimum_sites"], 2)
        self.assertEqual(odd["coverage"]["scored_months"], 0)
        json.dumps(out, allow_nan=False)

    def test_malformed_dates_and_missing_features_fail_closed(self):
        data = rows()
        data[0]["observed"] = None
        data[1]["observed"] = "2023-01-31T23:59:59Z"
        data[2]["available"] = "2023-03-20T00:00:00"
        data[3]["available"] = None
        data[4]["available"] = "2023-05-01T00:00:00Z"
        data[5]["occupied_fraction"] = float("nan")
        data[6]["occupied_fraction"] = None
        data[7]["available"] = "2023-09-07T23:59:59Z"
        out = forecast.run_backtest(data, ROOT)["ports"]["A"]
        self.assertEqual(out["coverage"]["eligible_months"], 17)
        self.assertEqual(out["coverage"]["skip_counts"]["missing_or_invalid_available"], 2)
        self.assertEqual(out["skipped"][7]["reason"], "before_evaluation")
        self.assertEqual(out["skipped"][10]["reason"], "warm_up")
        json.dumps(out, allow_nan=False)
        with self.assertRaises(ValueError):
            forecast.run_backtest(data + data, ROOT)
        with self.assertRaises(ValueError):
            forecast.run_backtest(data, ROOT, ports=["X"])

    def test_delay_scenarios_rebuild_training_and_respect_zero_coverage(self):
        data = rows()
        data[1]["available"] = "2023-03-02T00:00:00Z"
        data[10]["available"] = "2023-11-28T03:21:00Z"
        data[11]["available"] = "2024-01-01T00:00:00Z"
        out = forecast.run_backtest(data, ROOT)
        self.assertEqual(out["panel"]["predictions"][0]["train_n"], 9)
        week = out["delays"]["7"]["panel"]
        self.assertEqual(week["predictions"][0]["train_n"], 8)
        self.assertEqual(week["predictions"][0]["latest_usable_at"], "2023-12-05T03:21:00Z")
        self.assertNotIn("2023-04", week["predictions"][0]["training_target_months"])
        self.assertEqual(week["coverage"]["scored_months"], 13)
        self.assertEqual(week["coverage"]["skip_counts"]["delayed_to_or_after_origin"], 2)
        self.assertEqual(week["coverage"]["evaluation_skip_counts"], {"delayed_to_or_after_origin": 1})
        month = out["delays"]["30"]["panel"]
        self.assertEqual(month["coverage"]["evaluation_months"], 14)
        self.assertEqual(month["coverage"]["scored_months"], 0)
        self.assertEqual(month["predictions"], [])
        self.assertIsNone(month["paired"]["mean"]["mae_delta"])
        self.assertIsNone(month["metrics"]["model"]["mse"])

    def test_paired_losses_share_the_held_out_months(self):
        out = forecast.run_backtest(rows(), ROOT)["panel"]
        n = out["coverage"]["scored_months"]
        for key in ("mean", "zero"):
            paired = out["paired"][key]
            self.assertEqual(n, paired["wins"] + paired["ties"] + paired["losses"])
            for loss in ("mae", "mse"):
                expected = out["metrics"]["model"][loss] - out["metrics"][key][loss]
                self.assertAlmostEqual(paired[loss + "_delta"], expected)
            for p in out["predictions"]:
                diff = abs(p["model"] - p["actual"]) - abs(p[key] - p["actual"])
                self.assertEqual(p["absolute_delta"][key], diff)


if __name__ == "__main__":
    unittest.main()
