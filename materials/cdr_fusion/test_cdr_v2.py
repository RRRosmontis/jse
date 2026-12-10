import math
import unittest

from cdr_v2 import (
    bentkus_lcb, bentkus_normalized_ucb, bentkus_ucb, binomial_cdf,
    certify_tri_state, deploy_v2_row, fixed_sequence_decisions,
)


class BentkusTests(unittest.TestCase):
    def test_binomial_cdf_small_reference(self):
        for n in range(1, 9):
            for k in range(n):
                for p in [0., .1, .5, .9, 1.]:
                    expected = sum(math.comb(n, j) * p**j * (1-p)**(n-j) for j in range(k+1))
                    self.assertAlmostEqual(binomial_cdf(k, n, p), expected, places=12)

    def test_zero_sum_and_full_sum(self):
        alpha = .05
        self.assertAlmostEqual(bentkus_normalized_ucb(0, 25, alpha),
                               1 - (alpha / math.e) ** (1/25), places=10)
        self.assertEqual(bentkus_normalized_ucb(25, 25, alpha), 1.)

    def test_reviewed_midpoint_radius(self):
        radius = bentkus_normalized_ucb(12.5, 25, .05/48) - .5
        self.assertAlmostEqual(radius, .299268, places=5)

    def test_common_scale_ucb(self):
        out = bentkus_ucb([-1., 0., 1.], [-2., -1., -2.], [2., 3., 2.], .05)
        c = 4.
        s = sum((x-a)/c for x, a in zip([-1., 0., 1.], [-2., -1., -2.]))
        expected = c * bentkus_normalized_ucb(s, 3, .05) + (-2.-1.-2.)/3
        self.assertAlmostEqual(out['ucb'], expected)

    def test_heterogeneous_reflection_not_simple_one_minus(self):
        values, lower, upper = [-1., .5], [-2., -1.], [3., 3.]
        out = bentkus_lcb(values, lower, upper, .05)
        c = 5.
        sum_minus = sum((b-x)/c for x, b in zip(values, upper))
        expected = fmean(upper) - c * bentkus_normalized_ucb(sum_minus, 2, .05)
        self.assertAlmostEqual(out['lcb'], expected)
        y_plus = [(x-a)/c for x, a in zip(values, lower)]
        y_minus = [(b-x)/c for x, b in zip(values, upper)]
        self.assertFalse(all(abs(ym - (1-yp)) < 1e-12 for ym, yp in zip(y_minus, y_plus)))


def fmean(x):
    return sum(x)/len(x)


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.grid = [0., .25, .5, .75, 1.]

    def test_nonmonotonic_cannot_skip_failed_doses(self):
        u = {.25: -.1, .5: .2, .75: -.2, 1.: -.3}
        l = {.25: .3, .5: -.1, .75: .2, 1.: .1}
        out = fixed_sequence_decisions(self.grid, u, l)
        self.assertEqual(out['safe_prefix'], [.25])
        self.assertEqual(out['harm_suffix'], [.75, 1.])
        self.assertEqual(out['certified_dose'], .25)
        self.assertEqual(out['reason_code'], 'now_fuse')

    def test_minimum_dose_harm_required_for_exact_stop(self):
        u = {d: .1 for d in self.grid[1:]}
        all_harm = fixed_sequence_decisions(self.grid, u, {d: .1 for d in self.grid[1:]})
        self.assertEqual(all_harm['reason_code'], 'stop_exact_fusion')
        high_only = fixed_sequence_decisions(self.grid, u, {.25: .2, .5: -.1, .75: .1, 1.: .1})
        self.assertEqual(high_only['reason_code'], 'high_dose_harm_only')
        self.assertEqual(high_only['state'], 'insufficient')

    def test_conflict_is_local_audit_failure(self):
        out = fixed_sequence_decisions(self.grid, {d: -.1 for d in self.grid[1:]},
                                       {d: .1 for d in self.grid[1:]})
        self.assertTrue(out['audit_failure'])
        self.assertEqual(out['certified_dose'], 0.)
        self.assertEqual(out['reason_code'], 'audit_failure')


class FamilyTests(unittest.TestCase):
    def block_data(self):
        cells = {}
        for h in ['H0', 'H1']:
            for d in [0., .25, .5, .75, 1.]:
                cells[(h, d)] = [{'value': -.05 if d else 0., 'half_radius': .1 if d else 0.} for _ in range(5)]
        return {'cells': cells,
                'occupancy': {'H0': {'rows': 500, 'occupied_blocks': 5},
                              'H1': {'rows': 0, 'occupied_blocks': 0}}}

    def design(self):
        return {'H0': {'occupied_days': 100, 'rows': 1000},
                'H1': {'occupied_days': 50, 'rows': 500}}

    def test_weights_frozen_and_not_renormalized_when_new_layer_absent(self):
        cert = certify_tri_state(self.block_data(), ['H0', 'H1'], [0., .25, .5, .75, 1.], self.design())
        self.assertAlmostEqual(cert['delta_safe_allocated'], .05)
        self.assertAlmostEqual(cert['delta_harm_allocated'], .05)
        self.assertGreater(cert['layers']['H1']['alpha_safe'], 0.)
        self.assertEqual(cert['layers']['H1']['reason_code'], 'insufficient_new_period_support')
        self.assertIn('>=0.90', cert['joint_guarantee'])
        self.assertTrue(all(x['pointwise_only'] and not x['affects_deployment'] for x in cert['diagnostics']))

    def test_support_is_occupied_days_not_inflated_rows(self):
        design = self.design()
        design['H0']['rows'] = 1000000
        cert = certify_tri_state(self.block_data(), ['H0', 'H1'], [0., .25, .5, .75, 1.], design)
        expected = .05 * 10 / (10 + math.sqrt(50))
        self.assertAlmostEqual(cert['layers']['H0']['alpha_safe'], expected)

    def test_deploy_q_zero_and_unknown_layer(self):
        cert = {'layers': {'H0': {'certified_dose': .5, 'reason_code': 'now_fuse'}}}
        row = {'layer': 'H0', 'q': 1., 'local': 10., 'direction': 2.}
        self.assertEqual(deploy_v2_row(row, cert)['prediction'], 11.)
        self.assertEqual(deploy_v2_row({**row, 'q': 0.}, cert)['prediction'], 10.)
        self.assertEqual(deploy_v2_row({**row, 'layer': 'new'}, cert)['prediction'], 10.)


if __name__ == '__main__':
    unittest.main()
