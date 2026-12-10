import math
import unittest

from cdr_core import (
    RevocableDoseMap, build_layer_blocks, certify_doses, deploy_row,
    empirical_bernstein_ucb, freeze_direction, hoeffding_ucb, paired_loss,
    reliability_bin, reliability_q,
)


class ReliabilityAndLossTests(unittest.TestCase):
    def test_bins_and_hard_availability_zero(self):
        self.assertEqual([reliability_bin(m, r) for m, r in [(0, 0), (0, 1), (.2, 0), (.2, 1)]], [0, 1, 2, 3])
        self.assertEqual(reliability_q(1, 28, 1, 2), 0)
        self.assertEqual(reliability_q(0, 28, 1, 2), 0)
        self.assertLess(reliability_q(.2, 3, 1, 2), reliability_q(0, 0, 1, 2))
        self.assertEqual(reliability_q(.2, 3, 1, 2, "none"), 1)

    def test_direction_cap_and_loss_bound(self):
        for local, cross, alpha, q, cap in [(10, 30, .5, .8, 4), (10, -20, .5, 1, 4), (10, 12, .5, 1, 4)]:
            d = freeze_direction(local, cross, alpha, q, cap)
            self.assertLessEqual(abs(d), cap * q)
            for y in [-20, 0, 7, 10, 40]:
                for dose in [0, .25, .5, .75, 1]:
                    self.assertLessEqual(abs(paired_loss(y, local, d, dose)), dose * cap * q + 1e-12)
        self.assertAlmostEqual(freeze_direction(10, 12, .5, 1, 4), 1)

    def test_hoeffding_formula(self):
        out = hoeffding_ucb([-.2, .1], [.3, .2], .1)
        expected = -.05 + math.sqrt(2 * math.log(10) * (.09 + .04)) / 2
        self.assertAlmostEqual(out["ucb"], expected)
        with self.assertRaises(ValueError):
            hoeffding_ucb([.4], [.2], .1)

    def test_empirical_bernstein_formula(self):
        values = [-.2, .1, .05]
        c = .3
        eps = .1
        mean = sum(values) / 3
        var = sum((x - mean) ** 2 for x in values) / 2
        expected = mean + math.sqrt(2 * var * math.log(20) / 3) + 7 * (2 * c) * math.log(20) / (3 * 2)
        out = empirical_bernstein_ucb(values, c, eps)
        self.assertAlmostEqual(out["ucb"], expected)
        with self.assertRaises(ValueError):
            empirical_bernstein_ucb([1], 1, .1)


class MacroblockTests(unittest.TestCase):
    def rows(self):
        rows = []
        for t in range(8):
            for s in range(2):
                h = "H0" if (t + s) % 2 == 0 else "H2"
                direction = 2.0 if h == "H0" else -1.0
                rows.append({"date": f"2023-01-{t+1:02d}", "layer": h,
                             "scenario": s, "y": 12.0, "local": 10.0,
                             "direction": direction, "q": 1.0, "weight": .5})
        return rows

    def test_weighting_identity_and_tail(self):
        rows = self.rows()
        caps = {"H0": 2, "H1": 2, "H2": 2}
        data = build_layer_blocks(rows, ["H0", "H1", "H2"], [0, .5, 1], caps, block_days=2)
        self.assertEqual(len(data["blocks"]), 4)
        doses = {"H0": .5, "H1": 0, "H2": 1}
        reconstructed = sum(sum(data["cells"][(h, doses[h])][k]["value"] for h in doses) / 4
                            for k in range(4))
        direct = 0
        for t in range(8):
            for s in range(2):
                h = "H0" if (t + s) % 2 == 0 else "H2"
                d = 2.0 if h == "H0" else -1.0
                direct += .5 * paired_loss(12, 10, d, doses[h]) / 8
        self.assertAlmostEqual(reconstructed, direct)

    def test_incomplete_tail_excluded(self):
        rows = self.rows()[:14]
        data = build_layer_blocks(rows, ["H0", "H1", "H2"], [0, 1],
                                  {"H0": 2, "H1": 2, "H2": 2}, block_days=2)
        self.assertEqual(len(data["blocks"]), 3)
        self.assertEqual([x.isoformat() for x in data["excluded_tail"]], ["2023-01-07"])

    def test_zero_occupancy_cannot_pass(self):
        data = build_layer_blocks(self.rows(), ["H0", "H1", "H2"], [0, .5, 1],
                                  {"H0": 2, "H1": 2, "H2": 2}, block_days=2)
        cert = certify_doses(data, ["H0", "H1", "H2"], [0, .5, 1], min_rows=1,
                             min_occupied_blocks=1)
        self.assertEqual(cert["layers"]["H1"]["certified_dose"], 0)
        self.assertEqual(cert["layers"]["H1"]["fallback_reason"], "local_unseen")
        self.assertAlmostEqual(cert["delta_allocated"], .05)

    def test_support_threshold_precedes_argmax(self):
        data = build_layer_blocks(self.rows(), ["H0", "H2"], [0, 1],
                                  {"H0": 2, "H2": 2}, block_days=2)
        cert = certify_doses(data, ["H0", "H2"], [0, 1], min_rows=100,
                             min_occupied_blocks=1)
        self.assertTrue(all(v["certified_dose"] == 0 for v in cert["layers"].values()))

    def test_missing_calendar_and_bad_weights_rejected(self):
        rows = self.rows()
        del rows[2:4]
        with self.assertRaises(ValueError):
            build_layer_blocks(rows, ["H0", "H2"], [0, 1], {"H0": 2, "H2": 2}, 2)
        rows = self.rows()
        rows[0]["weight"] = .4
        with self.assertRaises(ValueError):
            build_layer_blocks(rows, ["H0", "H2"], [0, 1], {"H0": 2, "H2": 2}, 2)


class DeploymentTests(unittest.TestCase):
    def certificate(self):
        return {"layers": {"H0": {"certified_dose": .5, "fallback_reason": None},
                           "H1": {"certified_dose": 0, "fallback_reason": "local_no_positive_certificate"}}}

    def test_deploy_partial_unseen_zero_q_and_revoke(self):
        cert = self.certificate()
        row = {"layer": "H0", "local": 10, "direction": 4, "q": 1}
        self.assertEqual(deploy_row(row, cert)["prediction"], 12)
        self.assertEqual(deploy_row({**row, "q": 0}, cert)["prediction"], 10)
        self.assertEqual(deploy_row({**row, "layer": "new"}, cert)["prediction"], 10)
        state = RevocableDoseMap(cert)
        state.revoke("H0", "conditional_drift")
        self.assertEqual(state.predict(row)["prediction"], 10)
        self.assertEqual(state.predict(row)["fallback_reason"], "revoked")

    def test_grid_validation(self):
        with self.assertRaises(ValueError):
            certify_doses({}, ["H"], [0, .5, .5])


if __name__ == "__main__":
    unittest.main()
