import math
import unittest

import online_hedge as h


def make_rows(good_local=True):
    rows = []
    for country in h.COUNTRIES:
        for s in range(22):
            for seed in h.SEEDS:
                rows.append({"country": country, "scenario": f"s{s}", "seed": seed,
                             "y_true": 0., "pred__local": 0. if good_local else 1.,
                             "pred__direct_C": 1., "pred__fixed_R_02": 1.,
                             "pred__pressure_fixed_alpha": 1., "pred__mono": 1.})
    return rows


def days(n=3):
    return [{"date": f"2023-01-{i+1:02d}", "rows": make_rows()} for i in range(n)]


class ExpertAndLossTests(unittest.TestCase):
    def test_frozen_expert_formulas(self):
        gates = {"alpha_base_02": .4, "pressure_fixed_alpha": .2,
                 "beta_missing": 1., "beta_recency": 2.}
        out = h.expert_predictions(10., 14., .5, 7., gates)
        self.assertEqual(out["local"], 10.)
        self.assertEqual(out["direct_C"], 14.)
        self.assertAlmostEqual(out["fixed_R_02"], 11.6)
        self.assertAlmostEqual(out["pressure_fixed_alpha"], 10.8)
        expected = 10 + .4*math.exp(-.5-2*7/28)*4
        self.assertAlmostEqual(out["mono"], expected)

    def test_daily_losses_are_per_seed_AE_not_AE_of_mean_prediction(self):
        rows = make_rows()
        for row in rows:
            row["pred__local"] = -1. if row["seed"] == 11 else 1.
        losses = h.daily_expert_losses(rows)
        self.assertEqual(losses["local"], 1.)
        self.assertEqual(losses["direct_C"], 1.)
        # The absolute error of the global mean prediction would be 1/3 instead.
        self.assertAlmostEqual(abs(sum(r["pred__local"] for r in rows)/198), 1/3)
        self.assertNotEqual(losses["local"], 1/3)

    def test_missing_duplicate_and_nonfinite_rows_rejected(self):
        with self.assertRaises(ValueError):
            h.daily_expert_losses(make_rows()[:-1])
        duplicate = make_rows()
        duplicate[1]["country"] = duplicate[0]["country"]
        duplicate[1]["scenario"] = duplicate[0]["scenario"]
        duplicate[1]["seed"] = duplicate[0]["seed"]
        with self.assertRaises(ValueError):
            h.daily_expert_losses(duplicate)
        bad = make_rows(); bad[0]["pred__mono"] = float("nan")
        with self.assertRaises(ValueError):
            h.daily_expert_losses(bad)

    def test_selection_loss_scale(self):
        self.assertAlmostEqual(h.loss_scale_from_selection([1, 2, 3, 4], .9), 3.7)
        with self.assertRaises(ValueError):
            h.loss_scale_from_selection([0, 0])


class HedgeTests(unittest.TestCase):
    def test_manual_weight_update(self):
        learner = h.HedgeLearner(horizon=1, loss_scale=1.)
        losses = {e: (0. if e == "local" else 1.) for e in h.EXPERTS}
        learner.update(losses, "2023-01-01", "2023-01-01")
        multiplier = math.exp(-learner.eta)
        denominator = .2 + .8*multiplier
        self.assertAlmostEqual(learner.weights["local"], .2/denominator)
        self.assertAlmostEqual(sum(learner.weights.values()), 1.)
        self.assertGreater(learner.weights["local"], learner.weights["mono"])

    def test_calibration_is_causal_and_test_frozen_label_free(self):
        learner = h.HedgeLearner(horizon=3, loss_scale=1.)
        result = learner.run_calibration(days(3))
        self.assertEqual(result["weights_history"][0]["weights_before_label"],
                         {e: .2 for e in h.EXPERTS})
        self.assertGreater(result["weights_history"][1]["weights_before_label"]["local"], .2)
        self.assertTrue(result["prelabel_eligible"])
        self.assertFalse(result["test_labels_used"])
        label_free = [{k: v for k, v in row.items() if k != "y_true"} for row in make_rows()]
        combined = h.combine_rows(label_free, result["frozen_weights"])
        self.assertEqual(len(combined), 198)
        self.assertIn("pred__online_hedge", combined[0])
        with self.assertRaises(ValueError):
            h.combine_rows(make_rows(), result["frozen_weights"], require_label_free=True)

    def test_prequential_lag_never_reads_current_or_future_label(self):
        learner = h.HedgeLearner(horizon=3, loss_scale=1.)
        result = learner.run_prequential(days(3), audit_lag=1)
        self.assertEqual(result["history"][0]["weights_before_prediction"],
                         {e: .2 for e in h.EXPERTS})
        self.assertGreater(result["history"][1]["weights_before_prediction"]["local"], .2)
        self.assertEqual(len(result["labels_access_log"]), 2)
        for entry in result["labels_access_log"]:
            self.assertLess(entry["label_date"], entry["read_at"])
        self.assertEqual(result["pending_labels_not_read"], ["2023-01-03"])
        self.assertFalse(result["prelabel_eligible"])

    def test_large_loss_clipping_and_hash(self):
        learner = h.HedgeLearner(horizon=10, loss_scale=.1)
        learner.update({e: 1e9 for e in h.EXPERTS}, "2023-01-01", "2023-01-01")
        self.assertAlmostEqual(sum(learner.weights.values()), 1.)
        self.assertTrue(all(math.isfinite(x) for x in learner.weights.values()))
        self.assertEqual(h.sha256_json(learner.weights), h.sha256_json(dict(learner.weights)))

    def test_invalid_settings_and_lag(self):
        with self.assertRaises(ValueError): h.HedgeLearner(0, 1.)
        with self.assertRaises(ValueError): h.HedgeLearner(1, 0.)
        learner = h.HedgeLearner(3, 1.)
        with self.assertRaises(ValueError): learner.run_prequential(days(1), audit_lag=0)
        with self.assertRaises(ValueError): learner.run_calibration(list(reversed(days(2))))
        duplicate_days = days(2); duplicate_days[1]["date"] = duplicate_days[0]["date"]
        with self.assertRaises(ValueError): learner.run_calibration(duplicate_days)


if __name__ == "__main__":
    unittest.main()
