"""Unit tests for the fossil-census estimators (stdlib unittest; no pytest needed).

Run from the project root:   python tests/test_census.py
"""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import census, pip_crosscheck
from src import main as demo


class TestClassify(unittest.TestCase):
    def test_cause_mapping(self):
        cases = {
            "x No solution found when resolving dependencies": "unsatisfiable_dependencies",
            "tensorflow==0.12.1 has no wheels with a matching Python": "python_incompatible",
            "package was not found in the package registry": "not_found_or_no_release",
            "Failed to build `theano`": "build_failure",
            "something weird": "other",
        }
        for stderr, expected in cases.items():
            self.assertEqual(census.classify(stderr), expected, stderr)

    def test_yank(self):
        self.assertEqual(census.classify("the distribution was yanked"), "yanked")


class TestMcNemar(unittest.TestCase):
    def test_no_discordance(self):
        chi2, p = pip_crosscheck.mcnemar(0, 0)
        self.assertEqual(chi2, 0.0)
        self.assertAlmostEqual(p, 1.0)

    def test_known_value(self):
        # b=5, c=0 -> chi2 = (|5-0|-1)^2/5 = 16/5 = 3.2
        chi2, p = pip_crosscheck.mcnemar(5, 0)
        self.assertAlmostEqual(chi2, 3.2, places=6)
        self.assertTrue(0.0 < p < 1.0)

    def test_symmetric(self):
        self.assertAlmostEqual(pip_crosscheck.mcnemar(3, 7)[0],
                               pip_crosscheck.mcnemar(7, 3)[0])


class TestDemoEstimators(unittest.TestCase):
    def test_halflife_interpolation(self):
        # survival crosses 0.5 between age 2 (0.6) and 3 (0.4) -> 2.5
        xs, s = [0, 1, 2, 3], [0.9, 0.8, 0.6, 0.4]
        self.assertAlmostEqual(demo.fossil_halflife(xs, s), 2.5, places=6)

    def test_halflife_none_if_never_crosses(self):
        self.assertIsNone(demo.fossil_halflife([0, 1, 2], [0.9, 0.85, 0.8]))

    def test_prevalence_ci_contains_point(self):
        fossil = np.array([1, 0, 1, 0, 0, 1, 0, 0, 1, 0] * 5)
        point, lo, hi = demo.prevalence_ci(fossil, n_boot=500, seed=0)
        self.assertAlmostEqual(point, 0.4, places=6)
        self.assertLessEqual(lo, point)
        self.assertGreaterEqual(hi, point)

    def test_planted_signal_decays(self):
        # synthetic index with planted age->fossil signal should show decay
        age, closure, fossil, cause = demo.make_synthetic_index(n=8000, seed=0)
        xs, surv = demo.survival_by_age(age, fossil, n_years=15)
        # young packages install more often than old ones
        self.assertGreater(np.mean(surv[:3]), np.mean(surv[-3:]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
