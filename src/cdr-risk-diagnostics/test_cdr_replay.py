import unittest

import numpy as np
import pandas as pd

from cdr_core import build_layer_blocks, reliability_q
from cdr_replay import add_reliability, build_fast, circular_bootstrap, score_mock


class ReplayAdapterTests(unittest.TestCase):
    def test_fast_blocks_equal_standard_library_core(self):
        rows = []
        for t, day in enumerate(pd.date_range("2023-01-01", periods=28)):
            for s in range(2):
                h = "H0" if (t + s) % 2 == 0 else "H1"
                rows.append({"target_date": day.strftime("%Y-%m-%d"), "layer": h,
                             "weight": .5, "q": 1., "y_true": 12.,
                             "y_pred_local": 10., "direction": 2. if h == "H0" else -1.})
        frame = pd.DataFrame(rows)
        caps = {"H0": 2., "H1": 2.}
        fast = build_fast(frame, ["H0", "H1"], caps, block_days=14)
        core_rows = [{"date": r["target_date"], "layer": r["layer"], "weight": r["weight"],
                      "q": r["q"], "y": r["y_true"], "local": r["y_pred_local"],
                      "direction": r["direction"]} for r in rows]
        reference = build_layer_blocks(core_rows, ["H0", "H1"], [0., .25, .5, .75, 1.], caps, 14)
        for key in reference["cells"]:
            a = np.array([x["value"] for x in fast["cells"][key]])
            b = np.array([x["value"] for x in reference["cells"][key]])
            ar = np.array([x["half_radius"] for x in fast["cells"][key]])
            br = np.array([x["half_radius"] for x in reference["cells"][key]])
            np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
            np.testing.assert_allclose(ar, br, atol=1e-14, rtol=0)

    def test_hard_zero_q_matches_core(self):
        frame = pd.DataFrame({"country": ["BEL", "BEL", "DEU"],
                              "missing_ratio": [0., 1., .2], "recency": [0., 0., 28.]})
        gates = {"BEL": {"beta_missing": 1., "beta_recency": 2.},
                 "DEU": {"beta_missing": 3., "beta_recency": 4.},
                 "FRA": {"beta_missing": 0., "beta_recency": 0.}}
        out = add_reliability(frame, gates)
        for row in out.itertuples():
            gate = gates[row.country]
            expected = reliability_q(row.missing_ratio, row.recency,
                                     gate["beta_missing"], gate["beta_recency"])
            self.assertAlmostEqual(row.q, expected)

    def test_mock_metrics_are_date_means_not_sums(self):
        frame = pd.DataFrame({"target_date": ["2022-07-01", "2022-07-02"],
                              "layer": ["H0", "H0"], "q": [1., 1.],
                              "y_pred_local": [10., 10.], "direction": [2., 2.],
                              "y_true": [12., 12.], "weight": [1., 1.]})
        cert = {"layers": {"H0": {"certified_dose": .5}}}
        score = score_mock(frame, cert)
        self.assertAlmostEqual(score["mock_mae"], 1.)
        self.assertAlmostEqual(score["active_dose_coverage"], 1.)
        self.assertAlmostEqual(score["mean_effective_dose"], .5)

    def test_zero_bootstrap_interval(self):
        self.assertEqual(circular_bootstrap(np.zeros(28), draws=20), (0., 0.))


if __name__ == "__main__":
    unittest.main()
