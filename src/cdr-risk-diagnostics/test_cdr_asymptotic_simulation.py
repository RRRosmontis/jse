from __future__ import annotations

import json
import math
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
    import cdr_asymptotic_simulation as sim
else:
    sim = None


@unittest.skipIf(sim is None, "NumPy unavailable: protocol tests run remotely")
class StandardProtocolTests(unittest.TestCase):
    def test_defaults_and_condition_parser(self):
        args = sim.build_parser().parse_args([])
        self.assertEqual(args.repetitions, 1000)
        self.assertEqual(args.bootstrap, 199)
        self.assertEqual(args.seed, 20261127)
        self.assertEqual(len(sim.parse_conditions("all")), len(sim.CONDITIONS))
        self.assertEqual(sim.parse_conditions("independent_safe,null_boundary"),
                         ["independent_safe", "null_boundary"])
        with self.assertRaises(ValueError):
            sim.parse_conditions("unknown")

    def test_low_power_cannot_pass_even_with_zero_false(self):
        base = {"safe_false": {"wilson95": [0, 0]}, "harm_false": {"wilson95": [0, 0]},
                "joint_false": {"wilson95": [0, 0]},
                "nonvacuous_success": {"wilson95": [0, 0]},
                "stop_exact_all": {"wilson95": [0, 1]},
                "any_harm": {"rate": 0}, "active_coverage": {"mean": 0}}
        safe = sim.assessment({"condition": "independent_safe", "methods": {"CDR-CMB": base}})
        self.assertFalse(safe["pass"])
        unsafe = sim.assessment({"condition": "independent_unsafe", "methods": {"CDR-CMB": base}})
        self.assertFalse(unsafe["pass"])


@unittest.skipIf(np is None, "NumPy unavailable: run numerical simulation tests remotely")
class NumericalSimulationTests(unittest.TestCase):
    def test_exact_dose_profiles_and_drift(self):
        safe, _ = sim.dose_profile("independent_safe")
        unsafe, _ = sim.dose_profile("independent_unsafe")
        self.assertAlmostEqual(safe[0, 1], -.5)
        self.assertAlmostEqual(unsafe[0, 1], .5)
        low, _ = sim.dose_profile("low_safe_high_unsafe")
        self.assertLess(low[0, 1], 0)
        self.assertGreater(low[0, 4], 0)
        cal, dep = sim.dose_profile("conditional_drift")
        self.assertTrue((cal[:, 1:] < 0).all())
        self.assertTrue((dep[:, 1:] > 0).all())

    def test_finite_markov_innovations_mean_bound_and_common_correlation(self):
        z = sim._innovation_chain(np.random.default_rng(2), 3000, .6, False)
        self.assertLess(abs(float(z.mean())), .1)
        self.assertLessEqual(float(np.abs(z).max()), math.sqrt(2)+1e-12)
        corr = np.corrcoef(z[:, 0, 0], z[:, 1, 0])[0, 1]
        self.assertGreater(corr, .3)
        heavy = sim._innovation_chain(np.random.default_rng(3), 100, 0., True)
        self.assertLessEqual(float(np.abs(heavy).max()), 4*math.sqrt(2)+1e-12)

    def test_occupancy_complete_countries_fixed_and_drift(self):
        rows, pi, deploy = sim._occupancy(np.random.default_rng(4), 30, "independent_safe")
        self.assertTrue((rows.sum(axis=1) == 198).all())
        self.assertTrue((rows.reshape(30, 3, 4).sum(axis=2) == 66).all())
        self.assertAlmostEqual(float(deploy.sum()), 1.)
        fixed, _, _ = sim._occupancy(np.random.default_rng(4), 30, "constant_nonzero")
        self.assertTrue((fixed == fixed[0]).all())
        _, _, drift = sim._occupancy(np.random.default_rng(4), 30, "occupancy_drift_safe")
        np.testing.assert_allclose(drift.reshape(3, 4), np.tile(sim.DRIFT_PROBS/3, (3, 1)))

    def test_condition_arrays_bounds_missing_and_zero_active(self):
        generated = sim.make_condition("independent_safe", 10, n=70, B=19)
        d = generated["daily"]
        self.assertEqual(d["X"].shape, (70, 12, 5))
        self.assertTrue(np.all(np.abs(d["X"]) <= d["R"] + 1e-12))
        zero = sim.make_condition("zero_effect", 10, n=70, B=19)
        self.assertEqual(float(zero["daily"]["active_weight"].sum()), 0.)
        missing = sim.make_condition("missing_blocks_safe", 10, n=250, B=19)
        idx = missing["missing"]
        self.assertEqual(float(missing["daily"]["X"][idx].sum()), 0.)
        self.assertEqual(float(missing["daily"]["R"][idx].sum()), 0.)
        self.assertEqual(float(missing["daily"]["active_weight"][idx].sum()), 0.)

    def test_strong_safe_and_unsafe_nonvacuity(self):
        safe = sim.make_condition("independent_safe", 20, B=99)
        sm = sim.evaluate_certificate(safe["certificate"], safe)
        self.assertTrue(sm["nonvacuous_success"])
        self.assertFalse(sm["safe_false"])
        unsafe = sim.make_condition("independent_unsafe", 20, B=99)
        um = sim.evaluate_certificate(unsafe["certificate"], unsafe)
        self.assertTrue(um["stop_exact_all"])
        self.assertFalse(um["safe_false"])

    def test_zero_constant_near_zero_are_degenerate(self):
        for condition in ("zero_effect", "constant_nonzero", "near_zero_variance"):
            generated = sim.make_condition(condition, 30, n=70, B=19)
            metrics = sim.evaluate_certificate(generated["certificate"], generated)
            self.assertTrue(metrics["no_decision"])
            self.assertFalse(metrics["any_harm"])
            self.assertEqual(metrics["active_coverage"], 0.)

    def test_drift_first_block_is_not_erased(self):
        generated = sim.make_condition("conditional_drift", 40, n=70, B=19)
        layers = {}
        for layer in sim.cmb.LAYERS:
            layers[layer] = {"safe_prefix": [.25], "harm_suffix": [],
                             "certified_dose": .25, "reason_code": "now_fuse",
                             "audit_failure": False}
        fake = {"state": "complete", "layers": layers, "active_coverage": .8,
                "U": generated["certificate"]["U"], "L": generated["certificate"]["L"]}
        metrics = sim.evaluate_certificate(fake, generated)
        self.assertTrue(metrics["safe_false"])
        self.assertGreater(metrics["first_exposed_block_excess"], 0)
        self.assertAlmostEqual(metrics["expected_excess"],
                               metrics["first_exposed_block_excess"]/26)
        self.assertEqual(metrics["post_revocation_expected_excess"], 0.)

    def test_simultaneous_coverage_uses_zero_filled_nu(self):
        generated = sim.make_condition("independent_safe", 45, B=19)
        nu = sim.calibration_zero_filled_truth(generated)
        self.assertFalse(np.allclose(nu[:, 1:], generated["mu_cal"][:, 1:]))
        fake = dict(generated["certificate"])
        fake["U"] = nu + .01; fake["L"] = nu - .01
        metrics = sim.evaluate_certificate(fake, generated)
        self.assertTrue(metrics["simultaneous_coverage"])
        missing = sim.make_condition("missing_blocks_safe", 45, n=250, B=19)
        nu_missing = sim.calibration_zero_filled_truth(missing)
        base = sim.calibration_zero_filled_truth({**missing, "missing": np.zeros(250, dtype=bool)})
        np.testing.assert_allclose(nu_missing, base*(166/250))

    def test_per_cell_negative_control_has_harm_branch(self):
        generated = sim.make_condition("independent_unsafe", 50, B=99)
        cert = sim._per_cell_certificate(generated["daily"], generated["certificate"])
        metrics = sim.evaluate_certificate(cert, generated)
        self.assertTrue(metrics["any_harm"])
        self.assertTrue(metrics["stop_exact"])

    def test_repeated_look_selects_whole_certificate(self):
        main, repeated = sim._repeated_look_certificate(60, B=19)
        self.assertIn(repeated["selected_look"], (70, 140, 210, 280, 350))
        self.assertTrue(repeated["repeated_look_invalid"])
        self.assertIn("layers", repeated)

    def test_two_repetition_end_to_end_summary(self):
        report = sim.run_condition("independent_safe", 2, 19, 70)
        self.assertIn("CDR-CMB", report["methods"])
        self.assertEqual(report["methods"]["CDR-CMB"]["safe_false"]["n"], 2)
        self.assertEqual(len(report["exact_mu_cal"]), 12)

    def test_full_condition_cli_is_smoke_and_never_unlocks(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/"smoke.json"
            code = sim.main(["--conditions", "all", "--repetitions", "1",
                             "--bootstrap", "19", "--output", str(output)])
            self.assertEqual(code, 0)
            result = json.loads(output.read_text())
            self.assertTrue(result["metadata"]["screening_complete"])
            self.assertFalse(result["metadata"]["screening_pass"])
            self.assertFalse(result["metadata"]["real_replay_unlocked"])
            self.assertTrue(result["metadata"]["unlock_requires_reviewed_key_boundary_10000_receipt"])
            self.assertEqual(len(result["conditions"]), len(sim.CONDITIONS))


if __name__ == "__main__":
    unittest.main()
