import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    import cdr_asymptotic_replay as replay
    import cdr_asymptotic as cmb
else:
    replay = cmb = None


@unittest.skipIf(np is None, "NumPy unavailable: adapter tests run remotely")
class AdapterTests(unittest.TestCase):
    def daily(self, X):
        n = X.shape[0]
        dates = [f"2023-{1:02d}-{1:02d}"]*n
        from datetime import date, timedelta
        dates = [(date(2023, 1, 1)+timedelta(days=i)).isoformat() for i in range(n)]
        R = np.abs(X)+1; R[:, :, 0] = 0
        counts = np.array([17]*6+[16]*6)
        rows = np.tile(counts, (n, 1))
        active = rows/198*.8
        return cmb.validate_daily_arrays(dates, X, R, rows, active, np.ones(n))

    def test_receipt_hard_gate_and_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"cdr_asymptotic.py").write_text("core")
            (root/"cdr_asymptotic_simulation.py").write_text("simulation")
            receipt = {"development_replay_allowed": True, "new_period_allowed": False,
                       "strong_serial_dependence_claim": False,
                       "core_sha256": replay.sha256_file(root/"cdr_asymptotic.py"),
                       "simulation_sha256": replay.sha256_file(root/"cdr_asymptotic_simulation.py")}
            with self.assertRaises(RuntimeError): replay.require_receipt(root)
            (root/"key_boundary_receipt.json").write_text(json.dumps(receipt))
            self.assertEqual(replay.require_receipt(root)["development_replay_allowed"], True)
            (root/"cdr_asymptotic.py").write_text("changed")
            with self.assertRaises(RuntimeError): replay.require_receipt(root)

    def test_subset_jsonable_and_active_by_country(self):
        X = np.random.default_rng(1).normal(size=(20, 12, 5)); X[:, :, 0] = 0
        daily = self.daily(X)
        subset = replay.subset_daily(daily, 14)
        self.assertEqual(subset["X"].shape, (14, 12, 5))
        cert = {"layers": {}}
        for layer in cmb.LAYERS:
            cert["layers"][layer] = {"certified_dose": .5 if layer.startswith("BEL") else 0.,
                                     "active_weight": .1}
        countries = replay.active_by_country(cert)
        self.assertAlmostEqual(countries["BEL"], 1.2)
        self.assertEqual(countries["DEU"], 0.)
        self.assertEqual(replay.jsonable(np.array([1, 2])), [1, 2])

    def test_dependence_audit_flags_ar_but_not_independent(self):
        rng = np.random.default_rng(2); n = 500
        independent = rng.normal(size=(n, 12, 5)); independent[:, :, 0] = 0
        result = replay.dependence_diagnostics(self.daily(independent))
        self.assertFalse(result["strong_dependence_warning"])
        ar = np.zeros(n)
        for t in range(1, n): ar[t] = .9*ar[t-1]+rng.normal()
        X = np.tile(ar[:, None, None], (1, 12, 5)); X[:, :, 0] = 0
        warning = replay.dependence_diagnostics(self.daily(X))
        self.assertTrue(warning["strong_dependence_warning"])

    def test_save_daily_schema_and_hashes(self):
        X = np.random.default_rng(3).normal(size=(14, 12, 5)); X[:, :, 0] = 0
        daily = self.daily(X)
        with tempfile.TemporaryDirectory() as folder:
            receipt = replay.save_daily(Path(folder)/"daily.npz", daily)
            self.assertEqual(receipt["n_days"], 14)
            self.assertEqual(receipt["dtypes"]["X"], "float64")
            loaded = np.load(receipt["path"])
            self.assertEqual(loaded["X"].shape, (14, 12, 5))
            self.assertEqual(replay.array_sha256(loaded["X"]), receipt["X_sha256"])

    def test_predict_and_score_remain_locked_stubs(self):
        with self.assertRaises(NotImplementedError): replay.predict(None)
        with self.assertRaises(NotImplementedError): replay.score(None)


if __name__ == "__main__":
    unittest.main()
