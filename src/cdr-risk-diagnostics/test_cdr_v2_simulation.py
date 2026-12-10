
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cdr_v2_simulation as sim
from cdr_v2 import bentkus_lcb, bentkus_ucb

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


class StandardLibraryProtocolTests(unittest.TestCase):
    def test_defaults_are_1000_and_20261124(self):
        args = sim.build_parser().parse_args([])
        self.assertEqual(args.repetitions, 1000)
        self.assertEqual(args.seed, 20261124)
        self.assertEqual(sim.DEFAULT_REPETITIONS, 1000)
        self.assertEqual(sim.DEFAULT_SEED, 20261124)
        custom = sim.build_parser().parse_args([
            "--repetitions", "7", "--conditions", "all_unsafe,null_boundary",
            "--output", "-", "--seed", "9",
        ])
        self.assertEqual(custom.repetitions, 7)
        self.assertEqual(custom.seed, 9)
        self.assertEqual(custom.output, "-")
        self.assertEqual(sim.normalize_conditions([custom.conditions[0]]),
                         ["null_boundary", "all_unsafe"])

    def test_required_conditions_and_methods_are_registered(self):
        self.assertEqual(tuple(sim.CONDITIONS), (
            "beneficial_independent", "null_boundary", "all_unsafe",
            "mixed_safe_unsafe", "unsafe_serial_dependence",
            "unsafe_repeated_look", "conditional_drift_safe_to_harm",
            "low_dose_safe_high_dose_harm", "zero_effect", "heavy_tail_unsafe",
        ))
        for method in (
            "CDR-Tri", "equal-delta ablation", "Hoeffding-fixed-seq",
            "v1-H_simultaneous_argmax", "binary-Bentkus", "safe-only",
            "harm-only", "no_UCB_invalid", "repeated_look_invalid",
        ):
            self.assertIn(method, sim.METHODS)

    def test_calendar_support_and_joint_90_fields(self):
        protocol = sim.protocol_metadata()
        self.assertEqual(protocol["selection_days"], 364)
        self.assertEqual(protocol["calibration_days"], 364)
        self.assertEqual(protocol["complete_macroblocks"], 26)
        self.assertEqual(protocol["independent_K"], 26)
        self.assertEqual(protocol["synthetic_scenarios_within_day"], 4)
        self.assertFalse(protocol["scenarios_increase_independent_K"])
        self.assertEqual(protocol["selection_min_occupied_days"], 30)
        self.assertEqual(protocol["selection_min_rows"], 100)
        self.assertEqual(protocol["new_period_min_rows"], 100)
        self.assertEqual(protocol["new_period_min_occupied_blocks"], 5)
        self.assertEqual(protocol["delta_safe"], .05)
        self.assertEqual(protocol["delta_harm"], .05)
        self.assertEqual(protocol["joint_target"], .90)
        self.assertIn(">=0.90", protocol["joint_guarantee"])
        self.assertIn(">=0.90", sim.METHOD_GUARANTEES["CDR-Tri"])
        self.assertFalse(protocol["post_hoc_min_bound"])
        self.assertEqual(protocol["dose_grid"], [0., .25, .5, .75, 1.])
        self.assertEqual(protocol["lambda_min"], .25)

    def test_minimum_dose_harm_is_required_for_exact_stop(self):
        grid = [0., .25, .5, .75, 1.]
        ucb = {d: .1 for d in grid[1:]}
        all_harm = sim.fixed_sequence_decisions(grid, ucb, {d: .1 for d in grid[1:]})
        self.assertEqual(all_harm["reason_code"], "stop_exact_fusion")
        high_only = sim.fixed_sequence_decisions(
            grid, ucb, {.25: -.1, .5: -.1, .75: .1, 1.: .1}
        )
        self.assertEqual(high_only["reason_code"], "high_dose_harm_only")
        self.assertNotEqual(high_only["reason_code"], "stop_exact_fusion")
        self.assertEqual(high_only["certified_dose"], 0.)

    def test_safe_and_harm_first_failure_and_local_conflict(self):
        grid = [0., .25, .5, .75, 1.]
        out = sim.fixed_sequence_decisions(
            grid,
            {.25: -.1, .5: .2, .75: -.2, 1.: -.3},
            {.25: -.1, .5: -.1, .75: .2, 1.: .1},
        )
        self.assertEqual(out["safe_prefix"], [.25])
        self.assertEqual(out["harm_suffix"], [.75, 1.])
        conflict = sim.fixed_sequence_decisions(
            grid, {d: -.1 for d in grid[1:]}, {d: .1 for d in grid[1:]}
        )
        self.assertTrue(conflict["audit_failure"])
        self.assertEqual(conflict["certified_dose"], 0.)

    def test_repeated_look_is_never_compliant(self):
        self.assertEqual(sim.REPEATED_CALIBRATION_LOOKS, 5)
        for condition in sim.CONDITIONS:
            self.assertEqual(
                sim.assumption_status(condition, "repeated_look_invalid"),
                "noncompliant",
            )
        self.assertIn("NONCOMPLIANT", sim.protocol_metadata()["repeated_look_time_status"])
        self.assertIn("no anytime", sim.METHOD_GUARANTEES["repeated_look_invalid"])
        self.assertEqual(
            sim.assumption_status("unsafe_repeated_look", "CDR-Tri"), "compliant"
        )

    def test_revocation_does_not_erase_first_exposure(self):
        total = sim.delayed_revocation_excess(.4, 0., 26)
        self.assertAlmostEqual(total, .4 / 26)
        self.assertGreater(total, 0.)
        with self.assertRaises(ValueError):
            sim.delayed_revocation_excess(.4, 0., 0)

    def test_wilson_and_probability_vectors(self):
        interval = sim.wilson_interval(0, 20)
        self.assertEqual(interval[0], 0.)
        self.assertGreater(interval[1], 0.)
        self.assertLess(interval[1], .25)
        for probabilities in (
            sim.BASE_STATE_PROBS, sim.BASE_E_PROBS, sim.BASE_NOISE_PROBS,
            sim.NULL_NOISE_PROBS, sim.HEAVY_E_PROBS,
        ):
            self.assertAlmostEqual(sum(probabilities), 1., places=14)
            self.assertTrue(all(p >= 0. for p in probabilities))


@unittest.skipIf(np is None, "NumPy unavailable: run this numerical test remotely")
class NumericalExactRiskTests(unittest.TestCase):
    def test_exact_conditional_risk_matches_independent_scalar_enumeration(self):
        support = sim.make_support("mixed_safe_unsafe", "deployment")
        caps = np.array([[.8, 1.1, 1.4, 1.7], [1.5, .7, 1.2, .9]])
        doses = np.array([[.25, .5, .75, 1.], [1., 0., .5, .25]])
        actual = sim.exact_conditional_risk(support, caps, doses)
        expected = np.zeros_like(actual)
        for r in range(2):
            for h in range(4):
                for j in range(len(support["h"])):
                    if int(support["h"][j]) != h:
                        continue
                    e = float(support["e"][j])
                    noise = float(support["noise"][j])
                    raw = float(support["gamma_by_state"][h]) * e + noise
                    cap = float(caps[r, h])
                    direction = float(support["q_by_state"][h]) * max(
                        -cap, min(cap, raw)
                    )
                    loss = abs(e - float(doses[r, h]) * direction) - abs(e)
                    expected[r, h] += float(support["conditional_prob"][j]) * loss
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-13)
        for h in range(4):
            self.assertAlmostEqual(
                float(support["conditional_prob"][support["h"] == h].sum()), 1.
            )

    def test_null_and_all_unsafe_are_genuinely_adverse_dgps(self):
        null_mu = sim.exact_dose_risk(sim.make_support("null_boundary"))
        np.testing.assert_allclose(null_mu[:, 1], np.zeros(4), rtol=0., atol=1e-14)
        self.assertTrue(np.all(null_mu[:, 4] > 0.))
        # Equality at .25 is a false harm certificate, not a harmless approximation.
        safe = np.zeros((1, 4, 5), dtype=bool)
        harm = np.zeros_like(safe)
        harm[:, :, 1] = True
        _, harm_false, joint_false = sim.false_certificate_indicators(
            safe, harm, np.zeros((1, 4)), null_mu
        )
        self.assertTrue(np.all(harm_false))
        self.assertTrue(np.all(joint_false))

        for condition in (
            "all_unsafe", "unsafe_serial_dependence", "unsafe_repeated_look",
            "heavy_tail_unsafe",
        ):
            mu = sim.exact_dose_risk(sim.make_support(condition))
            self.assertTrue(np.all(mu[:, 1:] > 0.), condition)
        safe[:, :, 1:] = True
        safe_false, _, joint_false = sim.false_certificate_indicators(
            safe, np.zeros_like(harm), np.zeros((1, 4)),
            sim.exact_dose_risk(sim.make_support("all_unsafe")),
        )
        self.assertTrue(np.all(safe_false))
        self.assertTrue(np.all(joint_false))

    def test_other_exact_truth_profiles_and_conditional_drift(self):
        beneficial = sim.exact_dose_risk(sim.make_support("beneficial_independent"))
        self.assertTrue(np.all(beneficial[:, 1:] < 0.))
        mixed = sim.exact_dose_risk(sim.make_support("mixed_safe_unsafe"))
        self.assertTrue(np.all(mixed[:2, 1:] < 0.))
        self.assertTrue(np.all(mixed[2:, 1:] > 0.))
        low_high = sim.exact_dose_risk(sim.make_support("low_dose_safe_high_dose_harm"))
        self.assertTrue(np.all(low_high[:, 1:3] < 0.))
        self.assertTrue(np.all(low_high[:, 3:] > 0.))
        zero = sim.exact_dose_risk(sim.make_support("zero_effect"))
        np.testing.assert_array_equal(zero, np.zeros_like(zero))
        calibration = sim.exact_dose_risk(
            sim.make_support("conditional_drift_safe_to_harm", "calibration")
        )
        deployment = sim.exact_dose_risk(
            sim.make_support("conditional_drift_safe_to_harm", "deployment")
        )
        self.assertTrue(np.all(calibration[:, 1:] < 0.))
        self.assertTrue(np.all(deployment[:, 1:] > 0.))

    def test_safe_harm_joint_false_definitions_include_conflict_local_claims(self):
        # An unsafe safe claim remains false even when conflict forces local fallback.
        safe = np.zeros((1, 1, 5), dtype=bool)
        harm = np.zeros_like(safe)
        safe[0, 0, 1] = True
        harm[0, 0, 4] = True
        mu = np.array([[[0., .2, -.1, -.1, 0.]]])
        safe_false, harm_false, joint = sim.false_certificate_indicators(
            safe, harm, np.zeros((1, 1)), mu
        )
        self.assertTrue(safe_false[0, 0])
        self.assertTrue(harm_false[0, 0])  # mu(1)=0 is not harmful.
        self.assertTrue(joint[0, 0])
        harm[0, 0, 4] = False
        safe[0, 0, 1] = False
        safe_false, harm_false, joint = sim.false_certificate_indicators(
            safe, harm, np.zeros((1, 1)), mu
        )
        self.assertFalse(safe_false[0, 0])
        self.assertFalse(harm_false[0, 0])
        self.assertFalse(joint[0, 0])

    def test_heterogeneous_range_bentkus_matches_scalar_core(self):
        rng = np.random.default_rng(41)
        radii = rng.uniform(.05, .5, size=(1, 1, 5, 26))
        values = rng.uniform(-.2, .2, size=(1, 1, 5, 26))
        values = np.clip(values, -radii, radii)
        radii[..., 0] = 0.
        values[..., 0] = 0.
        alpha = np.full((1, 1, 5), .05 / 4)
        ucb, lcb, _ = sim.bentkus_bounds(values, radii, alpha)
        for g in range(1, 5):
            scalar_u = bentkus_ucb(
                values[0, 0, g].tolist(), (-radii[0, 0, g]).tolist(),
                radii[0, 0, g].tolist(), .05 / 4,
            )
            scalar_l = bentkus_lcb(
                values[0, 0, g].tolist(), (-radii[0, 0, g]).tolist(),
                radii[0, 0, g].tolist(), .05 / 4,
            )
            self.assertAlmostEqual(float(ucb[0, 0, g]), scalar_u["ucb"], places=10)
            self.assertAlmostEqual(float(lcb[0, 0, g]), scalar_l["lcb"], places=10)


@unittest.skipIf(np is None, "NumPy unavailable: run this numerical test remotely")
class NumericalProtocolAndSmokeTests(unittest.TestCase):
    def test_vectorized_fixed_sequence_matches_scalar_decisions(self):
        rng = np.random.default_rng(7)
        ucb = rng.normal(size=(2, 4, 5))
        lcb = rng.normal(size=(2, 4, 5))
        mean = np.zeros_like(ucb)
        eligible = np.ones((2, 4), dtype=bool)
        support = np.ones((2, 4), dtype=bool)
        alpha = np.full((2, 4), .05 / 4)
        out = sim.fixed_sequence_certificate(
            ucb, lcb, mean, eligible, support, alpha, alpha
        )
        for r in range(2):
            for h in range(4):
                scalar = sim.fixed_sequence_decisions(
                    list(sim.DOSE_GRID),
                    {d: float(ucb[r, h, g]) for g, d in enumerate(sim.DOSE_GRID)},
                    {d: float(lcb[r, h, g]) for g, d in enumerate(sim.DOSE_GRID)},
                )
                self.assertEqual(
                    out["safe_claims"][r, h, 1:].tolist(),
                    [d in scalar["safe_prefix"] for d in sim.DOSE_GRID[1:]],
                )
                self.assertEqual(
                    out["harm_claims"][r, h, 1:].tolist(),
                    [d in scalar["harm_suffix"] for d in sim.DOSE_GRID[1:]],
                )
                self.assertAlmostEqual(float(out["doses"][r, h]), scalar["certified_dose"])
                expected_reason = {
                    "insufficient_evidence": "inconclusive",
                }.get(scalar["reason_code"], scalar["reason_code"])
                self.assertEqual(sim.REASON_NAMES[int(out["reason"][r, h])], expected_reason)

    def test_whole_date_zero_fill_and_K_not_inflated_by_scenarios(self):
        support = sim.make_support("beneficial_independent", "calibration")
        data = {
            "h": np.zeros((1, 364, 4), dtype=int),
            "e": np.ones((1, 364, 4)),
            "noise": np.zeros((1, 364, 4)),
        }
        blocks = sim._daily_layer_arrays(data, support)
        self.assertEqual(blocks["values"].shape, (1, 4, 5, 26))
        self.assertEqual(blocks["radii"].shape, (1, 4, 5, 26))
        self.assertEqual(blocks["k"], 26)
        np.testing.assert_array_equal(blocks["values"][:, 1:], np.zeros((1, 3, 5, 26)))
        np.testing.assert_array_equal(blocks["radii"][:, 1:], np.zeros((1, 3, 5, 26)))
        selection = sim.build_selection_design(data)
        self.assertEqual(int(selection["occupied_days"][0, 0]), 364)
        self.assertEqual(int(selection["rows"][0, 0]), 364 * 4)
        self.assertTrue(selection["eligible"][0, 0])
        self.assertFalse(selection["eligible"][0, 1:].any())
        self.assertAlmostEqual(float(selection["safe_weights"][0, 0]), .05)
        self.assertAlmostEqual(float(selection["safe_weights"][0, 1:].sum()), 0.)

    def test_binomial_array_matches_naive_formula(self):
        for n in range(1, 9):
            for k in range(n):
                for p in (0., .1, .5, .9, 1.):
                    actual = float(sim.binomial_cdf_array(k, n, p))
                    expected = sum(
                        math.comb(n, j) * p**j * (1-p)**(n-j)
                        for j in range(k + 1)
                    )
                    self.assertAlmostEqual(actual, expected, places=12)

    def test_end_to_end_exact_special_report_and_revocation(self):
        report = sim.run_simulation(
            repetitions=2, seed=123,
            conditions=["all_unsafe", "conditional_drift_safe_to_harm"], batch_size=1,
        )
        self.assertEqual(report["metadata"]["repetitions"], 2)
        self.assertFalse(report["metadata"]["finite_test_sample_used"])
        self.assertEqual(report["protocol"]["joint_target"], .90)
        all_unsafe = report["conditions"]["all_unsafe"]
        self.assertTrue(all_unsafe["exact_dgp_truth"]["all_positive_doses_unsafe"])
        for method in sim.METHODS:
            output = all_unsafe["methods"][method]
            self.assertEqual(output["repetitions"], 2)
            self.assertEqual(output["joint_false"]["n"], 2)
            self.assertEqual(output["stop_exact"]["n"], 2)
            self.assertEqual(output["inconclusive"]["n"], 2)
            self.assertIn("P_stop_exact_given_all_unsafe",
                          report["special_reports"]["all_unsafe"]["methods"][method])
        drift = report["conditions"]["conditional_drift_safe_to_harm"]["methods"]["CDR-Tri"]
        first = drift["first_exposed_block_excess"]["mean"]
        post = drift["post_revocation_expected_excess"]["mean"]
        total = drift["expected_excess"]["mean"]
        self.assertIsNotNone(first)
        self.assertEqual(post, 0.)
        self.assertAlmostEqual(total, first / 26)
        self.assertEqual(drift["compliance"], "noncompliant")
        repeated = all_unsafe["methods"]["repeated_look_invalid"]
        self.assertEqual(repeated["compliance"], "noncompliant")
        self.assertIn("NONCOMPLIANT", repeated["time_protocol"])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
