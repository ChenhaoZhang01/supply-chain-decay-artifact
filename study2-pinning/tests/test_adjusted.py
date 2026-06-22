"""Unit tests for the pinning-paradox analysis (stdlib unittest; no network).

Run from the project root:   python tests/test_adjusted.py

The headline test guards the paper's #1 confound claim: when pinning truly drives non-install and
age is just noise, the age-adjusted odds ratio must still favor unpinned repos and stay significant.
The negative control checks the regression is not rigged to "find" pinning: when install depends on
age alone and pinning is random, the pinning coefficient must come back non-significant.
"""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.census import repo_from_text, classify
from src.adjusted import fit_adjusted


class TestRepoFromText(unittest.TestCase):
    def test_extracts_owner_repo(self):
        self.assertEqual(repo_from_text("code at https://github.com/foo/bar"), "foo/bar")

    def test_strips_git_suffix(self):
        self.assertEqual(repo_from_text("see github.com/foo/bar.git for code"), "foo/bar")

    def test_skips_non_repo_paths(self):
        # github.com/features is not a user repo; the sampling frame must reject it
        self.assertIsNone(repo_from_text("visit github.com/features/actions"))

    def test_none_when_absent(self):
        self.assertIsNone(repo_from_text("no link here, just gitlab.com/x/y"))


class TestClassify(unittest.TestCase):
    def test_cause_mapping(self):
        cases = {
            "x No solution found when resolving": "unsatisfiable_dependencies",
            "numpy==1.0 has no wheels with a matching Python": "python_incompatible",
            "package was not found": "missing_release",
            "Failed to build wheel for scipy": "build_failure",
            "some other message": "other",
        }
        for stderr, expected in cases.items():
            self.assertEqual(classify(stderr), expected, stderr)


class TestFitAdjusted(unittest.TestCase):
    def _rows(self, install_prob, pinned_of_age=False, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        for _ in range(240):
            pinned = bool(rng.integers(0, 2))
            age = float(rng.uniform(0, 8))
            p = install_prob(pinned, age)
            rows.append({"installs": bool(rng.random() < p),
                         "pinned": pinned, "age_years": age})
        return rows

    def test_pinning_survives_age_adjustment(self):
        # pinned installs rarely (0.15), unpinned often (0.80); age is independent noise
        rows = self._rows(lambda pinned, age: 0.15 if pinned else 0.80, seed=1)
        out = fit_adjusted(rows)
        self.assertGreater(out["adjusted_OR_unpinned_vs_pinned"], 1.0)
        self.assertLess(out["pinned_p"], 0.05)

    def test_age_only_leaves_pinning_nonsignificant(self):
        # install depends only on age; pinning is random -> pinning must NOT register as significant
        rows = self._rows(lambda pinned, age: max(0.02, min(0.98, 1.0 - age / 8.0)), seed=2)
        out = fit_adjusted(rows)
        self.assertGreater(out["pinned_p"], 0.05)

    def test_output_schema(self):
        rows = self._rows(lambda pinned, age: 0.15 if pinned else 0.80, seed=3)
        out = fit_adjusted(rows)
        for k in ("n", "pinned_coef", "pinned_p", "age_p",
                  "adjusted_OR_unpinned_vs_pinned", "adjusted_OR_ci95", "pseudo_r2"):
            self.assertIn(k, out)
        self.assertEqual(out["n"], 240)


if __name__ == "__main__":
    unittest.main(verbosity=2)
