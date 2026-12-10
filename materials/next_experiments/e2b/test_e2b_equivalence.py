import unittest
import numpy as np
from e2b_equivalence import tost


class TestTost(unittest.TestCase):
    def test_zero_difference_equivalent(self):
        r = tost(np.zeros(28), 0.5, 14, 100, 123)
        self.assertTrue(r["equivalent"])
        self.assertAlmostEqual(r["difference"], 0.0)
        self.assertLessEqual(r["tost_p"], 0.05)

    def test_large_effect_not_equivalent(self):
        r = tost(np.ones(28), 0.5, 14, 100, 123)
        self.assertFalse(r["equivalent"])
        self.assertGreaterEqual(r["tost_p"], 0.0)

    def test_margin_is_respected(self):
        r = tost(np.full(28, 0.2), 0.5, 14, 100, 123)
        self.assertTrue(r["equivalent"])
        self.assertAlmostEqual(r["ci90_low"], 0.2)
        self.assertAlmostEqual(r["ci90_high"], 0.2)

    def test_small_margin_can_reject_equivalence(self):
        r = tost(np.full(28, 0.2), 0.1, 14, 100, 123)
        self.assertFalse(r["equivalent"])
        self.assertAlmostEqual(r["tost_p"], 1.0)


if __name__ == "__main__":
    unittest.main()
