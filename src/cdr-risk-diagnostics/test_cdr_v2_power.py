
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cdr_v2_power as power

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def reports_with_lower(lowers=None, stop_exact=0.0):
    lowers = lowers or {}
    return {
        str(k): {
            "success": {"wilson95": [lowers.get(k, 0.0), 1.0]},
            "stop_exact": {"probability": stop_exact},
        }
        for k in power.K_CANDIDATES
    }


class StandardLibraryProtocolTests(unittest.TestCase):
    def test_cli_default_is_B2000_and_frozen_protocol_constants(self):
        args = power.build_parser().parse_args(["--unit", "u", "--run-root", "r"])
        self.assertEqual(args.repetitions, 2000)
        self.assertEqual(power.DEFAULT_REPETITIONS, 2000)
        self.assertEqual(power.POWER_SEED, 20261123)
        self.assertEqual(power.K_CANDIDATES, (25, 50, 100, 130, 200, 400))
        self.assertEqual(power.ACTIVE_COVERAGE_TARGET, 0.10)
        self.assertEqual(power.POWER_TARGET, 0.80)

    def test_selection_alpha_gates_and_no_reclaim(self):
        design = {
            "H0": {"occupied_days": 100, "rows": 1000},
            "H1": {"occupied_days": 50, "rows": 500},
            "H2": {"occupied_days": 100, "rows": 99},
            "H3": {"occupied_days": 20, "rows": 1000},
        }
        eligible, safe, harm = power.allocate_alphas(design, list(design))
        self.assertEqual(eligible, ["H0", "H1"])
        expected0 = 0.05 * 10.0 / (10.0 + math.sqrt(50.0))
        self.assertAlmostEqual(safe["H0"], expected0)
        self.assertAlmostEqual(harm["H0"], expected0)
        self.assertEqual(safe["H2"], 0.0)
        self.assertEqual(safe["H3"], 0.0)
        self.assertAlmostEqual(sum(safe.values()), 0.05)
        self.assertAlmostEqual(sum(harm.values()), 0.05)

    def test_decision_now_fuses_minimum_qualifying_K_and_freezes_it(self):
        report = reports_with_lower({25: 0.79, 50: 0.81, 100: 0.90}, stop_exact=1.0)
        decision = power.power_decision(report)
        self.assertEqual(decision["decision"], "now_fuse")
        self.assertEqual(decision["frozen_K"], 50)
        self.assertFalse(decision["stop_exact_used"])

    def test_decision_continue_is_planning_only(self):
        report = reports_with_lower({25: 0.7, 50: 0.7, 100: 0.79, 130: 0.79,
                                     200: 0.81, 400: 0.95})
        decision = power.power_decision(report)
        self.assertEqual(decision["decision"], "continue_collection")
        self.assertIsNone(decision["frozen_K"])
        self.assertEqual(decision["planning_K"], 200)

    def test_infeasibility_is_not_harm_and_ignores_stop_exact(self):
        decision = power.power_decision(reports_with_lower(stop_exact=1.0))
        self.assertEqual(decision["decision"], "stop_for_infeasibility")
        self.assertTrue(decision["not_a_harm_claim"])
        self.assertFalse(decision["stop_exact_used"])
        self.assertIsNone(decision["frozen_K"])

    def test_wilson_interval(self):
        interval = power.wilson_interval(0, 20)
        self.assertEqual(interval[0], 0.0)
        self.assertGreater(interval[1], 0.0)
        self.assertLess(interval[1], 0.25)


def tiny_design():
    layers = ["H0", "H1"]
    grid = [0.0, 0.25, 0.5]
    values = np.zeros((2, 3, 3), dtype=float)
    radii = np.zeros_like(values)
    values[:, 1:, :] = np.asarray([
        [[-0.03, 0.01, 0.02], [-0.02, 0.03, 0.01]],
        [[0.02, -0.01, 0.03], [0.01, 0.02, -0.02]],
    ])
    radii[:, 1:, :] = 0.08
    # H1 has selection eligibility but no rows in the hypothetical new period.
    row_counts = np.asarray([[100, 120, 80], [0, 0, 0]], dtype=int)
    active = np.asarray([[0.20, 0.20, 0.20], [0.30, 0.30, 0.30]])
    selection_design = {
        "H0": {"occupied_days": 100, "rows": 1000},
        "H1": {"occupied_days": 50, "rows": 500},
    }
    eligible, alpha_safe, alpha_harm = power.allocate_alphas(selection_design, layers)
    return {
        "unit": "tiny", "layers": layers, "grid": grid,
        "values": values, "radii": radii, "row_counts": row_counts,
        "active_weight": active, "selection_design": selection_design,
        "eligible_frozen": eligible, "alpha_safe": alpha_safe, "alpha_harm": alpha_harm,
    }


@unittest.skipIf(np is None, "NumPy/SciPy unavailable: run numerical tests remotely")
class NumericalPowerTests(unittest.TestCase):
    def test_vectorized_heterogeneous_U_L_match_scalar_cdr_v2(self):
        from cdr_v2 import bentkus_lcb, bentkus_ucb
        rng = np.random.default_rng(91)
        repetitions, k_blocks = 7, 5
        radii = rng.uniform(0.0, 0.6, size=(repetitions, k_blocks))
        values = (rng.uniform(-1.0, 1.0, size=radii.shape) * 0.9) * radii
        radii[0] = 0.0  # exercise the common-range-zero branch
        values[0] = 0.0
        table = power.bentkus_table(k_blocks, 0.05)
        ucb, lcb = power.bentkus_bounds_vectorized(values, radii, table)
        for b in range(repetitions):
            x = values[b].tolist()
            r = radii[b].tolist()
            scalar_u = bentkus_ucb(x, [-v for v in r], r, 0.05)["ucb"]
            scalar_l = bentkus_lcb(x, [-v for v in r], r, 0.05)["lcb"]
            self.assertAlmostEqual(ucb[b], scalar_u, places=11)
            self.assertAlmostEqual(lcb[b], scalar_l, places=11)

    def test_vector_sequence_matches_scalar_fixed_sequence(self):
        from cdr_v2 import fixed_sequence_decisions
        rng = np.random.default_rng(17)
        grid = (0.25, 0.5, 0.75, 1.0)
        ucb = rng.normal(size=(30, 4))
        lcb = rng.normal(size=(30, 4))
        qualified = rng.random(30) > 0.2
        result = power.sequence_decisions_vectorized(ucb, lcb, qualified, grid)
        for b in range(30):
            if not qualified[b]:
                self.assertEqual(result["final_safe_dose"][b], 0.0)
                self.assertFalse(result["conflict"][b])
                continue
            scalar = fixed_sequence_decisions(
                [0.0, *grid], dict(zip(grid, ucb[b])), dict(zip(grid, lcb[b]))
            )
            self.assertAlmostEqual(result["final_safe_dose"][b], scalar["certified_dose"])
            self.assertEqual(result["conflict"][b], scalar["audit_failure"])
            self.assertEqual(
                result["stop_exact"][b], scalar["reason_code"] == "stop_exact_fusion"
            )

    def test_same_whole_block_indices_reach_every_layer_and_dose(self):
        design = tiny_design()
        indices = np.asarray([[0, 1, 1, 2, 0, 2], [2, 2, 0, 1, 0, 1]])
        calls = []

        def fake_bounds(values, radii, table):
            calls.append((values.copy(), radii.copy()))
            shape = values.shape[:-1]
            return np.full(shape, -1.0), np.full(shape, -1.0)

        safe_before = dict(design["alpha_safe"])
        tables = {h: np.zeros(7) for h in design["layers"]}
        with mock.patch.object(power, "bentkus_bounds_vectorized", side_effect=fake_bounds):
            raw = power.evaluate_k(design, indices, tables)
        self.assertEqual(len(calls), 4)  # 2 layers x 2 positive doses
        for i in range(2):
            for j in range(2):
                np.testing.assert_array_equal(
                    calls[2 * i + j][0], design["values"][i, j + 1, indices]
                )
                np.testing.assert_array_equal(
                    calls[2 * i + j][1], design["radii"][i, j + 1, indices]
                )
        for i in range(2):
            expected_rows = design["row_counts"][i, indices].sum(axis=1)
            expected_blocks = (design["row_counts"][i, indices] > 0).sum(axis=1)
            np.testing.assert_array_equal(raw["resampled_rows"][:, i], expected_rows)
            np.testing.assert_array_equal(raw["resampled_occupied_blocks"][:, i], expected_blocks)
            np.testing.assert_allclose(
                raw["active_weight_mean"][:, i], design["active_weight"][i, indices].mean(axis=1)
            )
        # H1's new-period absence neither receives a dose nor reallocates alpha.
        self.assertFalse(raw["qualified_new_period"][:, 1].any())
        self.assertTrue((raw["final_safe_dose"][:, 1] == 0.0).all())
        self.assertGreater(design["alpha_safe"]["H1"], 0.0)
        self.assertEqual(design["alpha_safe"], safe_before)
        self.assertAlmostEqual(sum(design["alpha_safe"].values()), 0.05)

    def test_conflict_is_local_and_cannot_be_planning_success(self):
        design = tiny_design()
        design["layers"] = ["H0"]
        for key in ("values", "radii", "row_counts", "active_weight"):
            design[key] = design[key][:1]
        design["selection_design"] = {"H0": design["selection_design"]["H0"]}
        design["eligible_frozen"] = ["H0"]
        design["alpha_safe"] = {"H0": 0.05}
        design["alpha_harm"] = {"H0": 0.05}
        indices = np.zeros((2, 6), dtype=int)  # rows>=100, six occupied resampled blocks
        tables = {"H0": np.zeros(7)}
        def conflict_bounds(values, radii, table):
            shape = values.shape[:-1]
            return np.full(shape, -0.1), np.full(shape, 0.1)
        with mock.patch.object(
            power, "bentkus_bounds_vectorized", side_effect=conflict_bounds,
        ):
            raw = power.evaluate_k(design, indices, tables)
        self.assertTrue(raw["any_conflict"].all())
        self.assertTrue((raw["final_safe_dose"] == 0.0).all())
        self.assertTrue((raw["active_coverage"] == 0.0).all())
        self.assertFalse(raw["success"].any())

    def test_active_weight_excludes_q_zero_and_zero_direction(self):
        weight = np.full(5, 0.2)
        layers = np.asarray(["H0"] * 5)
        q = np.asarray([1.0, 0.0, 1.0, 1.0, 1.0])
        direction = np.asarray([1.0, 1.0, 0.0, 1e-13, 0.5])
        block_id = np.zeros(5, dtype=int)
        rows, active = power.block_support_arrays(
            weight, layers, q, direction, block_id, ["H0"], 1
        )
        self.assertEqual(rows[0, 0], 5)  # support counts rows even when inactive
        self.assertAlmostEqual(active[0, 0], 0.4 / 14.0)


if __name__ == "__main__":
    unittest.main()
