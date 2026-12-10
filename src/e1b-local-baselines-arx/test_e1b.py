import unittest
import numpy as np
import pandas as pd
from e1b_strong_baselines import (arx_features, fit_ridge, predict_ridge, select_beta,
                                  seed_mean_mae, align_by_date, build_method_predictions,
                                  compute_errors, BASELINE_NAMES)


class TestE1b(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2019-01-01", "2019-03-31")
        self.labels = pd.DataFrame({"country": ["FRA"] * len(dates),
                                    "target_date": dates,
                                    "y": np.arange(1, len(dates) + 1, dtype=float)})

    def test_arx_cutoff_and_lags(self):
        X, y = arx_features(self.labels, "FRA", pd.DatetimeIndex(["2019-02-01"]))
        self.assertEqual(X.shape, (1, 16))
        self.assertAlmostEqual(X[0, 0], 30.0)  # D-2 = 2019-01-30
        self.assertAlmostEqual(X[0, 1], 29.0)
        self.assertAlmostEqual(X[0, 2], 25.0)  # D-7
        self.assertAlmostEqual(y[0], 32.0)

    def test_ridge_uses_intercept(self):
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = 2.0 * X[:, 0] + 1.0
        model = fit_ridge(X, y, 0.0)
        pred = predict_ridge(model, X)
        self.assertTrue(np.allclose(pred, y, atol=1e-8))

    def test_convex_selection(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        other = y.copy()
        L = y + 2.0
        dates = pd.date_range("2022-01-01", periods=4).to_numpy()
        beta, _ = select_beta(L, other, y, dates, np.zeros(4, int))
        self.assertEqual(beta, 0.0)
        self.assertEqual(seed_mean_mae(L, y, dates, np.zeros(4, int)), 2.0)

    def test_equal_is_L_C_not_latest_weekly(self):
        data = pd.DataFrame({"country": ["FRA"], "target_date": pd.to_datetime(["2024-01-01"]),
                             "seed": [11], "pred_L": [10.0], "pred_C": [20.0], "pred_R": [15.0],
                             "beta_lw": [0.0], "beta_local": [0.0], "beta_arx": [0.0], "arx": [5.0]})
        labels = pd.DataFrame({"country": ["FRA", "FRA", "FRA"],
                               "target_date": pd.to_datetime(["2023-12-25", "2023-12-30", "2024-01-01"]),
                               "y": [1.0, 1.0, 1.0]})
        out = build_method_predictions(data, {}, labels)
        self.assertAlmostEqual(out.equal.iloc[0], 15.0)
        self.assertNotEqual(out.equal.iloc[0], (out.latest.iloc[0] + out.weekly.iloc[0]) / 2)

    def test_date_major_to_seed_major_alignment(self):
        value_dates = pd.DatetimeIndex(["2022-01-01", "2022-01-02", "2022-01-03"])
        targets = pd.Series(pd.to_datetime(["2022-01-02", "2022-01-01", "2022-01-02", "2022-01-03"]))
        out = align_by_date(np.array([10.0, 20.0, 30.0]), value_dates, targets)
        self.assertTrue(np.allclose(out, [20.0, 10.0, 20.0, 30.0]))

    def test_mean_and_std_use_D_minus_2_window(self):
        X, _ = arx_features(self.labels, "FRA", pd.DatetimeIndex(["2019-02-01"]))
        hist = np.arange(3.0, 31.0)[::-1]  # D-2..D-29, descending dates
        self.assertAlmostEqual(X[0, 6], hist[:7].mean())
        self.assertAlmostEqual(X[0, 7], hist.mean())
        self.assertAlmostEqual(X[0, 8], hist.std())

    def test_baseline_roster(self):
        self.assertEqual(len(BASELINE_NAMES), 7)


if __name__ == "__main__":
    unittest.main()
