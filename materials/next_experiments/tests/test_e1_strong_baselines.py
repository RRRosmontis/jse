import importlib.util
import json
import math
import unittest
from pathlib import Path

import numpy as np


def load_module(path: str):
    spec = importlib.util.spec_from_file_location("e1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class E1CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module(Path(__file__).resolve().parents[1] / "src" / "e1_strong_baselines.py")

    def test_circular_indices_shape_and_wrap(self):
        idx = self.mod.circular_indices(10, 20, 14, 7)
        self.assertEqual(idx.shape, (20, 10))
        self.assertTrue(((idx >= 0) & (idx < 10)).all())
        # At least one draw must wrap because block > n.
        self.assertTrue((idx == 0).any())

    def test_holm_adjust_known_example(self):
        adjusted = self.mod.holm_adjust([0.01, 0.04, 0.03, 0.005])
        self.assertEqual(len(adjusted), 4)
        self.assertAlmostEqual(adjusted[3], 0.02)
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[2], 0.06)
        self.assertAlmostEqual(adjusted[1], 0.06)

    def test_paired_stats_detects_constant_negative_shift(self):
        dates = 70
        daily = np.column_stack([
            np.full(dates, -1.0),
            np.full(dates, -2.0),
            np.full(dates, -0.5),
        ])
        result = self.mod.paired_stats(daily, block=14, draws=200, seed=123)
        self.assertAlmostEqual(result["difference"], -7.0 / 6.0)
        self.assertLess(result["ci95_high"], 0.0)
        self.assertLess(result["p_value_unadjusted"], 0.01)
        self.assertEqual(len(result["country_rows"]), 3)

    def test_affine_fit_recovers_linear_target(self):
        rng = np.random.default_rng(9)
        local = rng.normal(3, 1, 100)
        cross = rng.normal(4, 1, 100)
        y = 1.5 + 0.25 * local + 0.75 * cross
        fit = self.mod.fit_affine_mae(local, cross, y, "FRA")
        self.assertAlmostEqual(fit["intercept"], 1.5, places=4)
        self.assertAlmostEqual(fit["b_L"], 0.25, places=4)
        self.assertAlmostEqual(fit["b_C"], 0.75, places=4)
        self.assertLess(fit["fit_mae"], 1e-5)
        self.assertLess(fit["minimum_constraint_slack"], 1e-7)
        self.assertFalse(fit["coefficient_at_box_bound"])

    def test_mase_denominator_uses_1794_pairs(self):
        import pandas as pd
        dates = pd.date_range("2014-01-01", "2023-12-30", freq="D")
        labels = pd.DataFrame({"country": "FRA", "target_date": dates,
                               "y": (dates - dates[0]).days.astype(float)})
        denominator = self.mod.mase_lag7_denominator(labels, "FRA")
        self.assertAlmostEqual(denominator, 7.0, places=12)

    def test_metric_family_stack_smoke(self):
        import pandas as pd
        dates = pd.date_range("2014-01-01", "2024-12-31", freq="D")
        idx = np.arange(len(dates), dtype=float)
        labels_rows = []
        for j, country in enumerate(["FRA", "DEU", "BEL"]):
            y = np.where(dates.year < 2024,
                         200.0 + 20.0 * np.sin(idx / 30.0 + j),
                         50.0 + 20.0 * np.sin(idx / 30.0 + j))
            labels_rows.append(pd.DataFrame({
                "country": country, "target_date": dates, "y": y, "FLAG": "N"}))
        labels = pd.concat(labels_rows, ignore_index=True)
        scale = labels[(labels.target_date >= self.mod.TRAIN_SCALE_START) &
                       (labels.target_date <= self.mod.TRAIN_SCALE_END)].copy()

        rows = []
        raw_rows = []
        daily = {}
        for j, country in enumerate(["FRA", "DEU", "BEL"]):
            current_dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
            base = 1.0 + 0.1 * np.sin(np.arange(366) / 20.0 + j)
            for method_index, method in enumerate(self.mod.METHODS):
                ae = base + 0.05 * method_index
                for date, value in zip(current_dates, ae):
                    rows.append({"country": country, "target_date": date,
                                 "method": method, "abs_error": value})
                for seed_index, seed in enumerate([11, 22, 33]):
                    for date, value in zip(current_dates, ae):
                        raw_rows.append({"country": country, "target_date": date,
                                         "method": method, "seed": seed,
                                         "abs_error": value,
                                         "squared_error": value ** 2})
            daily[country] = np.column_stack([
                (base + 0.0) - (base + 0.05),
                (base + 0.05) - (base + 0.20),
                (base + 0.10) - (base + 0.25),
            ])
        metrics, thresholds, denominators = self.mod.metric_frame(
            pd.DataFrame(rows), pd.DataFrame(raw_rows), labels, scale)
        equal = metrics[metrics.country == "equal_country_mean"]
        self.assertEqual(len(equal), len(self.mod.METHODS))
        self.assertTrue(equal.training_p90_set_empty.all())
        self.assertEqual(int(equal.within_2024_top_decile_dates.iloc[0]), 111)
        self.assertTrue(np.isfinite(metrics[["mae", "rmse", "mase"]].to_numpy()).all())
        self.assertTrue(all(np.isfinite(v) and v > 0 for v in denominators.values()))

        matrix = np.column_stack([daily[c] for c in ["FRA", "DEU", "BEL"]])
        stats = self.mod.paired_stats(matrix, block=14, draws=100, seed=123)
        self.assertTrue(np.isfinite(stats["difference"]))
        stack = pd.DataFrame([{"candidate": "R", "reference": "stack",
                               **{k: stats[k] for k in ["difference", "ci95_low", "ci95_high"]}}])
        self.assertEqual(len(stack), 1)
        self.assertEqual(self.mod.holm_adjust([0.01, 0.02, 0.03]), [0.03, 0.04, 0.04])

    def test_leave_one_country_out_uses_two_remaining_countries(self):
        import pandas as pd
        rows = pd.DataFrame({
            "candidate": ["R"] * 3, "reference": ["latest"] * 3,
            "country": ["FRA", "DEU", "BEL"], "difference": [1.0, 3.0, 5.0]})
        self.assertAlmostEqual(self.mod.leave_one_country_out_difference(rows, "R", "latest", "FRA"), 4.0)
        self.assertAlmostEqual(self.mod.leave_one_country_out_difference(rows, "R", "latest", "DEU"), 3.0)
        with self.assertRaises(ValueError):
            self.mod.leave_one_country_out_difference(rows[rows.country != "BEL"], "R", "latest", "FRA")

    def test_protocol_primary_family_is_three(self):
        protocol_path = Path(__file__).resolve().parents[1] / "protocols" / "e1_strong_baselines_v1.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        self.assertEqual(protocol["primary_family"]["family_size"], 3)
        self.assertEqual(len(protocol["primary_family"]["comparisons"]), 3)
        self.assertEqual(protocol["bootstrap"]["draws"], 2000)
        self.assertEqual(protocol["bootstrap"]["block_days"], 14)
        self.assertEqual(protocol["evidence_role"], "retrospective_supplementary")
        self.assertEqual(protocol["status"], "frozen_amendment_1_before_formal_run")
        self.assertEqual(protocol["stacking"]["role"].split(";")[0], "secondary descriptive comparator only")


if __name__ == "__main__":
    unittest.main(verbosity=2)
