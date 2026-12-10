
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cdr_simulation as sim

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


class StandardLibraryProtocolTests(unittest.TestCase):
    def test_defaults_are_preregistered_1000_and_20261122(self):
        args = sim.build_parser().parse_args([])
        self.assertEqual(args.repetitions, 1000)
        self.assertEqual(args.seed, 20261122)
        self.assertEqual(sim.DEFAULT_REPETITIONS, 1000)
        self.assertEqual(sim.DEFAULT_SEED, 20261122)

    def test_required_conditions_and_methods_are_registered(self):
        self.assertEqual(tuple(sim.CONDITIONS), (
            "independent_stationary", "state_occupancy_drift", "unseen_state",
            "heavy_tail", "weak_serial_dependence", "mnar_stable",
            "mnar_conditional_shift", "conditional_sign_flip_no_revocation",
            "conditional_sign_flip_delayed_revocation", "multiple_selection_candidates",
            "repeated_recalibration_invalid",
        ))
        for method in (
            "CDR-H", "CDR-EB", "binary-H", "no_UCB", "no_multiplicity_invalid",
            "global_certificate", "day_level_invalid", "fixed_R", "mono",
            "direct_C", "local", "no_cap_empirical_bound_invalid",
        ):
            self.assertIn(method, sim.METHODS)

    def test_revocation_is_not_retroactive(self):
        first = 0.40
        post = -0.01
        total = sim.delayed_revocation_excess(first, post, n_blocks=26)
        self.assertAlmostEqual(total, (first + 25 * post) / 26)
        self.assertGreater(total, post)
        self.assertGreater(total, 0.0)  # the single exposed block still matters
        with self.assertRaises(ValueError):
            sim.delayed_revocation_excess(first, post, n_blocks=0)

    def test_repeated_recalibration_is_not_labelled_compliant(self):
        for method in sim.NOMINALLY_VALID_METHODS:
            self.assertEqual(
                sim.assumption_status("repeated_recalibration_invalid", method),
                "noncompliant",
            )
        self.assertEqual(sim.REPEATED_CALIBRATION_LOOKS, 5)

    def test_realized_positive_error_is_not_the_violation_definition(self):
        self.assertFalse(sim.is_expected_violation(-0.2))
        self.assertTrue(sim.is_expected_violation(0.2))
        # The function has no realized-test argument by design.
        self.assertFalse(sim.is_expected_violation(-1e-13))
        self.assertTrue(sim.is_expected_violation(1e-11))

    def test_condition_assumption_classification(self):
        self.assertEqual(sim.assumption_status("state_occupancy_drift", "CDR-H"), "compliant")
        self.assertEqual(sim.assumption_status("multiple_selection_candidates", "CDR-EB"), "compliant")
        self.assertEqual(sim.assumption_status("weak_serial_dependence", "CDR-H"), "noncompliant")
        self.assertEqual(sim.assumption_status("independent_stationary", "fixed_R"), "reference")
        self.assertEqual(sim.assumption_status("independent_stationary", "no_UCB"), "noncompliant")

    def test_all_finite_distribution_probability_vectors_are_normalized(self):
        for probabilities in (
            sim.BASE_STATE_PROBS, sim.DRIFT_STATE_PROBS, sim.UNSEEN_STATE_PROBS,
            sim.BASE_E_PROBS, sim.BASE_NOISE_PROBS,
            sim.HEAVY_E_PROBS, sim.HEAVY_NOISE_PROBS,
        ):
            self.assertAlmostEqual(sum(probabilities), 1.0, places=14)
            self.assertTrue(all(p >= 0.0 for p in probabilities))

    def test_wilson_interval_and_protocol_constants(self):
        interval = sim.wilson_interval(0, 20)
        self.assertEqual(interval[0], 0.0)
        self.assertGreater(interval[1], 0.0)
        self.assertLess(interval[1], 0.25)
        self.assertEqual(sim.CALIBRATION_DAYS, 364)
        self.assertEqual(sim.N_CALIBRATION_BLOCKS, 26)
        self.assertEqual(sim.MIN_ROWS, 20)
        self.assertEqual(sim.MIN_BLOCKS, 3)
        self.assertEqual(sim.DOSE_GRID, (0.0, 0.25, 0.5, 0.75, 1.0))


@unittest.skipIf(np is None, "NumPy unavailable: run this numerical test remotely")
class NumericalSimulationTests(unittest.TestCase):
    def test_exact_risk_matches_pure_python_exhaustive_enumeration(self):
        support = sim.make_support("independent_stationary", "deployment")
        alpha = np.array([0.4, 0.7])
        caps = np.array([
            [0.8, 1.1, 1.4, 1.7, 2.0],
            [1.5, 0.7, 1.2, 0.9, 2.0],
        ])
        doses = np.array([
            [0.25, 0.5, 0.75, 1.0],
            [1.0, 0.0, 0.5, 0.25],
        ])
        actual = sim.exact_conditional_risk(support, alpha, caps, doses)
        expected = np.zeros_like(actual)
        # Deliberately independent, scalar implementation over every joint atom.
        for r in range(2):
            for h in range(4):
                for j in range(len(support["h"])):
                    if int(support["h"][j]) != h:
                        continue
                    e = float(support["e"][j])
                    noise = float(support["noise"][j])
                    raw = sim.SCALE * float(support["gamma_by_state"][h]) * e + noise
                    cap = float(caps[r, h])
                    direction = float(support["q_by_state"][h]) * max(
                        -cap, min(cap, float(alpha[r]) * raw)
                    )
                    loss = abs(e - float(doses[r, h]) * direction) - abs(e)
                    expected[r, h] += float(support["conditional_prob"][j]) * loss
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-13)
        # Check that the enumerated conditional probabilities really sum to one.
        for h in range(4):
            self.assertAlmostEqual(
                float(support["conditional_prob"][support["h"] == h].sum()), 1.0
            )

    def test_zero_occupancy_and_unseen_state_fall_back_to_local(self):
        repetitions, blocks, states, grid = 1, 26, 4, 5
        values = np.full((repetitions, blocks, states, grid), -0.1)
        values[..., 0] = 0.0
        data = {
            "values": values,
            "radii": np.ones_like(values),
            "eligible": np.array([[True, False, False, False]]),
            "k": blocks,
        }
        certificate = sim.certify_no_ucb(data)
        self.assertEqual(certificate["doses"][0, 0], 1.0)
        np.testing.assert_array_equal(certificate["doses"][0, 1:], np.zeros(3))

        support = sim.make_support("unseen_state", "deployment")
        doses = sim._deployment_doses(certificate, "CDR-H", 1, 5)
        self.assertEqual(doses[0, 4], 0.0)
        risk = sim.exact_conditional_risk(
            support, np.array([0.5]), np.ones((1, 5)), doses
        )
        self.assertAlmostEqual(risk[0, 4], 0.0)
        self.assertAlmostEqual(support["state_probs"][4] * risk[0, 4], 0.0)

    def test_state_occupancy_drift_preserves_every_conditional_risk(self):
        calibration = sim.make_support("state_occupancy_drift", "calibration")
        deployment = sim.make_support("state_occupancy_drift", "deployment")
        self.assertFalse(np.allclose(calibration["state_probs"], deployment["state_probs"]))
        alpha = np.array([0.6, 0.3])
        caps = np.array([
            [1.0, 1.3, 0.8, 1.5, 2.0],
            [0.9, 1.1, 1.4, 0.7, 2.0],
        ])
        doses = np.array([[1.0, 0.75, 0.5, 0.25], [0.25, 0.5, 0.75, 1.0]])
        risk_cal = sim.exact_conditional_risk(calibration, alpha, caps, doses)
        risk_dep = sim.exact_conditional_risk(deployment, alpha, caps, doses)
        np.testing.assert_allclose(risk_cal, risk_dep, rtol=0.0, atol=1e-14)
        self.assertFalse(np.allclose(
            risk_cal @ calibration["state_probs"],
            risk_dep @ deployment["state_probs"],
        ))

    def test_binary_budget_and_empirical_bernstein_formula(self):
        rng = np.random.default_rng(7)
        values = rng.normal(-0.2, 0.1, size=(2, 26, 4, 5))
        values[..., 0] = 0.0
        radii = np.full_like(values, 0.3)
        radii[..., 0] = 0.0
        data = {
            "values": values, "radii": radii,
            "eligible": np.ones((2, 4), dtype=bool), "k": 26,
        }
        binary = sim.certify_hoeffding(data, grid=sim.BINARY_GRID)
        self.assertAlmostEqual(binary["epsilon"], 0.05 / 4)
        self.assertAlmostEqual(binary["delta_allocated"], 0.05)
        eb = sim.certify_empirical_bernstein(data)
        self.assertAlmostEqual(eb["delta_allocated"], 0.05)
        r, h, g = 0, 0, 1
        mean = values[r, :, h, g].mean()
        variance = values[r, :, h, g].var(ddof=1)
        epsilon = 0.05 / 16
        expected_width = (
            math.sqrt(2 * variance * math.log(2 / epsilon) / 26)
            + 7 * (2 * 0.3) * math.log(2 / epsilon) / (3 * 25)
        )
        self.assertAlmostEqual(eb["width"][r, h, g], expected_width)

    def test_repeated_look_choice_does_not_change_delta(self):
        certificates = []
        for total_dose in (0.25, 1.0, 0.5):
            doses = np.full((1, 4), total_dose / 4)
            certificates.append({
                "doses": doses,
                "width": np.zeros((1, 4, 5)),
                "ucb": np.zeros((1, 4, 5)),
                "eligible": np.ones((1, 4), dtype=bool),
                "grid": sim.DOSE_GRID,
                "epsilon": 0.05 / 16,
                "delta_allocated": 0.05,
                "k": 26,
            })
        chosen = sim.choose_favorable_look(certificates)
        self.assertEqual(chosen["selected_look"][0], 1)
        self.assertAlmostEqual(chosen["doses"].sum(), 1.0)
        self.assertAlmostEqual(chosen["delta_allocated"], 0.05)

    def test_special_condition_smoke_and_revocation_accounting(self):
        conditions = [
            "unseen_state", "conditional_sign_flip_delayed_revocation",
            "multiple_selection_candidates", "repeated_recalibration_invalid",
        ]
        report = sim.run_simulation(repetitions=1, seed=321, conditions=conditions)
        unseen = report["conditions"]["unseen_state"]["methods"]["CDR-H"]
        self.assertEqual(unseen["false_certificate_by_layer"]["4"]["rate"], 0.0)
        self.assertEqual(unseen["conditional_excess_by_layer"]["4"]["mean"], 0.0)

        delayed = report["conditions"]["conditional_sign_flip_delayed_revocation"]
        record = delayed["methods"]["CDR-H"]
        first = record["first_exposed_block_excess"]["mean"]
        post = record["post_revocation_expected_excess"]["mean"]
        total = record["expected_excess"]["mean"]
        self.assertAlmostEqual(total, (first + 25 * post) / 26)
        self.assertEqual(record["compliance"], "noncompliant")

        multiple = report["conditions"]["multiple_selection_candidates"]
        self.assertEqual(multiple["protocol"]["selection_candidates"], 44)
        self.assertAlmostEqual(multiple["methods"]["CDR-H"]["delta_allocated"], 0.05)
        repeated = report["conditions"]["repeated_recalibration_invalid"]
        self.assertEqual(repeated["protocol"]["calibration_looks"], 5)
        self.assertEqual(repeated["methods"]["CDR-H"]["compliance"], "noncompliant")

    def test_two_repetition_end_to_end_smoke(self):
        report = sim.run_simulation(
            repetitions=2, seed=123, conditions=["independent_stationary"], batch_size=1
        )
        condition = report["conditions"]["independent_stationary"]
        self.assertEqual(condition["protocol"]["complete_macroblocks"], 26)
        self.assertEqual(condition["protocol"]["calibration_days"], 364)
        self.assertIn("CDR-H", condition["assumption_groups"]["compliant"])
        self.assertIn("no_UCB", condition["assumption_groups"]["noncompliant"])
        for method in sim.METHODS:
            output = condition["methods"][method]
            self.assertEqual(output["repetitions"], 2)
            self.assertEqual(output["expected_violation"]["n"], 2)
            self.assertEqual(output["realized_test_positive"]["n"], 2)
            self.assertIn("0", output["false_certificate_by_layer"])


if __name__ == "__main__":
    unittest.main()
