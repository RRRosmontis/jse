
from __future__ import annotations

from datetime import date, timedelta
import itertools
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cdr_asymptotic as cmb

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


class StandardLibraryProtocolTests(unittest.TestCase):
    def test_frozen_defaults_and_rank(self):
        self.assertEqual(cmb.DEFAULT_B, 9999)
        self.assertEqual(cmb.SEED_PRIMARY, 20261125)
        self.assertEqual(cmb.SEED_SECONDARY, 20261126)
        self.assertEqual(cmb.DEFAULT_ELL, 14)
        self.assertEqual(cmb.signed_max_rank(9999), 9500)
        self.assertEqual(cmb.signed_max_rank(99), 95)
        with self.assertRaises(ValueError):
            cmb.signed_max_rank(18)

    def test_studentized_is_explicitly_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            cmb.studentized_cmb_ablation()

    def test_stability_rejects_missing_q_without_crashing(self):
        local = {"layers": cmb._local_layers("numerically_unstable")}
        other = {"q_safe": .1, "q_harm": .2,
                 "layers": cmb._local_layers("insufficient_evidence")}
        result = cmb.two_seed_stability(local, other)
        self.assertFalse(result["stable"])


@unittest.skipIf(np is None, "NumPy unavailable: numerical synthetic tests run remotely")
class NumericalCMBTests(unittest.TestCase):
    def daily_from_X(self, X, active_scale=.8):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        dates = [(date(2023, 1, 1) + timedelta(days=i)).isoformat() for i in range(n)]
        R = np.abs(X) + 1.0
        R[:, :, 0] = 0.0
        counts = np.asarray([17] * 6 + [16] * 6, dtype=int)
        row_count = np.tile(counts, (n, 1))
        active = row_count / 198.0 * active_scale
        return cmb.validate_daily_arrays(dates, X, R, row_count, active,
                                         np.ones(n))

    def random_X(self, n=28, seed=1, scale=.1):
        rng = np.random.default_rng(seed)
        X = rng.normal(0, scale, size=(n, 12, 5))
        X[:, :, 0] = 0.0
        return X

    def strong_X(self, n=350, sign=-1.0, seed=4):
        rng = np.random.default_rng(seed)
        X = np.empty((n, 12, 5))
        X[:, :, 0] = 0.0
        for j, dose in enumerate(cmb.DOSE_GRID[1:], start=1):
            X[:, :, j] = sign * 2 * dose + rng.normal(0, .02, size=(n, 12))
        return X

    def test_n4_ell2_exhaustive_cmb_matches_manual(self):
        X = self.random_X(n=4, seed=8)
        positive = X[:, :, 1:].reshape(4, 48)
        observed = positive.mean(axis=0)
        indices = []
        for starts in itertools.product(range(4), repeat=2):
            idx = []
            for start in starts:
                idx.extend([(start + k) % 4 for k in range(2)])
            indices.append(idx)
        indices = np.asarray(indices, dtype=int)
        ms, mh = cmb.signed_max_from_indices(X, indices, chunk_size=5)
        for b, idx in enumerate(indices):
            mean_star = positive[idx].mean(axis=0)
            self.assertAlmostEqual(ms[b], float(np.max(observed - mean_star)))
            self.assertAlmostEqual(mh[b], float(np.max(mean_star - observed)))

    def test_chunk_and_seed_reproducibility(self):
        X = self.random_X(n=70, seed=2)
        a = cmb.raw_signed_max_cmb(X, B=99, seed=11, chunk_size=7)
        b = cmb.raw_signed_max_cmb(X, B=99, seed=11, chunk_size=128)
        np.testing.assert_array_equal(a["M_S"], b["M_S"])
        np.testing.assert_array_equal(a["M_H"], b["M_H"])
        self.assertEqual(a["q_safe"], b["q_safe"])
        c = cmb.raw_signed_max_cmb(X, B=99, seed=12, chunk_size=7)
        self.assertFalse(np.array_equal(a["M_S"], c["M_S"]))

    def test_centering_sign_and_order_statistic(self):
        X = self.random_X(n=8, seed=5)
        indices = np.tile(np.arange(8), (20, 1))
        indices[1:] = np.roll(indices[1:], 1, axis=1)
        ms, mh = cmb.signed_max_from_indices(X, indices)
        self.assertEqual(ms[0], 0.0)
        self.assertEqual(mh[0], 0.0)
        result = cmb.summarize_signed_max(X, ms, mh)
        self.assertEqual(result["rank"], 20)
        self.assertEqual(result["q_safe"], float(np.sort(ms)[19]))
        self.assertEqual(result["q_harm"], float(np.sort(mh)[19]))
        np.testing.assert_allclose(result["U"][:, 1:], X.mean(axis=0)[:, 1:] + result["q_safe"])
        np.testing.assert_allclose(result["L"][:, 1:], X.mean(axis=0)[:, 1:] - result["q_harm"])
        np.testing.assert_array_equal(result["U"][:, 0], np.zeros(12))

    def test_build_daily_arrays_manual_198_rows_and_global_sum(self):
        import pandas as pd
        from cdr_replay import SCENARIOS, SEEDS
        rows = []
        for day in ["2023-01-01", "2023-01-02"]:
            for ci, country in enumerate(cmb.COUNTRIES):
                for si, scenario in enumerate(SCENARIOS):
                    for seed in SEEDS:
                        b = (si + ci) % 4
                        q = 0.0 if (si == 0 and seed == 11) else 1.0
                        direction = 0.0 if q == 0 else .5
                        rows.append({"target_date": day, "country": country,
                                     "scenario": scenario, "seed": seed,
                                     "layer": f"{country}|{b}", "weight": 1/198,
                                     "y_true": 10., "y_pred_local": 9.,
                                     "direction": direction, "q": q, "cap": 1.})
        frame = pd.DataFrame(rows)
        daily = cmb.build_daily_arrays(frame)
        self.assertEqual(daily["X"].shape, (2, 12, 5))
        self.assertTrue((daily["row_count"].sum(axis=1) == 198).all())
        for t, day in enumerate(["2023-01-01", "2023-01-02"]):
            part = frame[frame.target_date == day]
            y = part.y_true.to_numpy(); local = part.y_pred_local.to_numpy()
            d = part.direction.to_numpy()
            for j, dose in enumerate(cmb.DOSE_GRID):
                expected = np.sum((np.abs(y-local-dose*d)-np.abs(y-local))/198)
                self.assertAlmostEqual(daily["X"][t, :, j].sum(), expected)
        self.assertTrue(np.all(np.abs(daily["X"]) <= daily["R"] + 1e-12))
        # q=0 rows never contribute to active weight.
        self.assertLess(daily["active_weight"].sum(), daily["row_count"].sum()/198)
        with self.assertRaises(ValueError):
            cmb.build_daily_arrays(frame.iloc[:-1].copy())
        duplicate = frame.copy()
        duplicate.loc[1, ["target_date", "country", "scenario", "seed"]] = \
            duplicate.loc[0, ["target_date", "country", "scenario", "seed"]].values
        with self.assertRaises(ValueError):
            cmb.build_daily_arrays(duplicate)
        bad = frame.copy(); bad.loc[0, "y_true"] = np.nan
        with self.assertRaises(ValueError):
            cmb.build_daily_arrays(bad)

    def test_missing_dates_and_absent_layer_nonzero_rejected(self):
        X = self.random_X(n=2)
        daily = self.daily_from_X(X)
        daily["dates"] = ["2023-01-01", "2023-01-03"]
        with self.assertRaises(ValueError):
            cmb.validate_daily_arrays(**daily)
        daily = self.daily_from_X(X)
        daily["row_count"][:, 0] = 0
        daily["row_count"][:, 1] += 17
        with self.assertRaises(ValueError):
            cmb.validate_daily_arrays(**daily)
        daily["X"][:, 0] = 0.; daily["R"][:, 0] = 0.; daily["active_weight"][:, 0] = 0.
        cmb.validate_daily_arrays(**daily)

    def test_ar_common_shock_survives_whole_day_resampling(self):
        n = 200
        ar = np.zeros(n)
        rng = np.random.default_rng(7)
        innovation = rng.normal(size=n)
        for t in range(1, n):
            ar[t] = .8 * ar[t-1] + innovation[t]
        X = np.zeros((n, 12, 5))
        X[:, 0, 1] = ar; X[:, 1, 1] = ar
        indices = cmb.cmb_indices(n, 20, seed=9, ell=14)
        np.testing.assert_array_equal(X[indices, 0, 1], X[indices, 1, 1])
        gamma0, lrv = cmb.newey_west_lrv(ar, lag=14)
        self.assertGreater(lrv, gamma0)

    def test_strong_safe_and_unsafe_end_to_end(self):
        safe = cmb.certify_cmb(self.daily_from_X(self.strong_X(sign=-1)), B=99, seed=11)
        self.assertEqual(safe["state"], "complete")
        self.assertTrue(safe["any_safe"])
        self.assertAlmostEqual(safe["active_coverage"], .8)
        self.assertTrue(all(v["certified_dose"] == 1.0 for v in safe["layers"].values()))
        unsafe = cmb.certify_cmb(self.daily_from_X(self.strong_X(sign=1)), B=99, seed=11)
        self.assertTrue(unsafe["unit_local"])
        self.assertEqual(unsafe["active_coverage"], 0.)
        self.assertTrue(all(v["reason_code"] == "stop_exact_fusion" for v in unsafe["layers"].values()))

    def test_zero_and_constant_nonzero_are_no_decision(self):
        for X in (np.zeros((70, 12, 5)), self.strong_X(n=70, sign=-1) * 0 + 1.):
            X = X.copy(); X[:, :, 0] = 0.
            cert = cmb.certify_cmb(self.daily_from_X(X), B=19, seed=11)
            self.assertEqual(cert["state"], "no_decision")
            self.assertTrue(cert["unit_local"])
            self.assertEqual(cert["active_coverage"], 0.)

    def test_support_insufficient_does_not_shrink_raw_family(self):
        X = self.strong_X(n=70, sign=-1)
        daily = self.daily_from_X(X)
        original = cmb.raw_signed_max_cmb(X, B=19, seed=11)
        daily["row_count"][:, 0] = 1
        daily["row_count"][:, 1] += 16
        daily["active_weight"][:, 0] = .8 / 198.0
        daily["active_weight"][:, 1] += 16 * .8 / 198.0
        cert = cmb.certify_cmb(daily, bootstrap=original, ell=14)
        self.assertEqual(cert["layers"][cmb.LAYERS[0]]["reason_code"], "insufficient_support")
        self.assertEqual(cert["max_coordinates"], 48)
        self.assertFalse(cert["support_removed_from_max"])

    def test_degenerate_coordinate_stops_before_nonmonotonic_later_pass(self):
        u = {.25: -.1, .5: -.1, .75: -.1, 1.: -.1}
        l = {.25: -.1, .5: -.1, .75: -.1, 1.: -.1}
        out = cmb.fixed_sequence_with_degeneracy(u, l, [True, True, False, False, False])
        self.assertEqual(out["certified_dose"], 0.)
        self.assertEqual(out["safe_prefix"], [])

    def test_stale_bootstrap_is_rejected_and_local(self):
        X = self.random_X(n=28, seed=10)
        daily = self.daily_from_X(X)
        stale = cmb.raw_signed_max_cmb(X + 1., B=19, seed=11)
        cert = cmb.certify_cmb(daily, bootstrap=stale)
        self.assertEqual(cert["state"], "numerically_unstable")
        self.assertTrue(cert["unit_local"])

    def test_two_seed_stability_forces_local_on_decision_change(self):
        primary = cmb.certify_cmb(self.daily_from_X(self.strong_X(n=70, sign=-1)), B=19, seed=11)
        secondary = dict(primary)
        secondary["q_safe"] = primary["q_safe"]
        secondary["q_harm"] = primary["q_harm"]
        secondary["layers"] = dict(primary["layers"])
        first = primary["layers"][cmb.LAYERS[0]]
        secondary["layers"][cmb.LAYERS[0]] = {**first, "reason_code": "changed"}
        stable = cmb.stabilize_two_seed_certificates(primary, secondary)
        self.assertTrue(stable["unit_local"])
        self.assertFalse(stable["numerically_stable"])
        self.assertEqual(stable["active_coverage"], 0.)

    def test_twenty_outer_b99_synthetic_smoke(self):
        # Implementation smoke only: no coverage or power inference is made.
        for outer in range(20):
            X = self.random_X(n=350, seed=100+outer)
            result = cmb.raw_signed_max_cmb(X, B=99, seed=200+outer, chunk_size=32)
            self.assertTrue(math.isfinite(result["q_safe"]))
            self.assertTrue(math.isfinite(result["q_harm"]))
            self.assertEqual(result["M_S"].shape, (99,))


if __name__ == "__main__":
    unittest.main()
