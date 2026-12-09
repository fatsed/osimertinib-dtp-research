"""Regression checks for the archived source-only model input contract."""
import unittest
import numpy as np

from rankcert.models import fit_protected_rank, panel, geometry


class ModelContractTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(73)
        self.g = np.repeat(["A", "B", "C"], 9)
        self.y = np.tile(np.repeat([0, 1, 2], 3), 3)
        self.states = np.array(["Control", "Acute", "DTP"])[self.y]
        self.X = rng.normal(0, .1, (27, 120))
        self.X[self.y != 2, :60] -= 4
        self.X[self.y != 2, 60:] += 4
        self.X[self.y == 2, :60] += 4
        self.X[self.y == 2, 60:] -= 4

    def test_frozen_model_valid_panel_and_finite_scores(self):
        genes, w, b, means = fit_protected_rank(self.X, self.y, self.g)
        self.assertEqual(len(set(genes)), 100)
        self.assertEqual(w.shape, (100,))
        self.assertEqual(means.shape, (100,))
        self.assertTrue(np.isfinite(w).all() and np.isfinite(b))

    def test_recipes_retain_100_genes(self):
        for method in ("base_ols", "dual_plain", "protected",
                       "washout_protected", "sham_protected"):
            with self.subTest(method=method):
                self.assertEqual(len(set(panel(self.X, self.states, self.g, method))), 100)

    def test_short_panel_and_constant_features_rejected(self):
        for X in (self.X[:, :99], np.ones_like(self.X)):
            with self.subTest(shape=X.shape):
                with self.assertRaises(ValueError):
                    fit_protected_rank(X, self.y, self.g)
                with self.assertRaises(ValueError):
                    panel(X, self.states, self.g, "protected")
                with self.assertRaises(ValueError):
                    panel(X, self.states, self.g, "base_ols")

    def test_typo_missing_class_and_nonfinite_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown panel method"):
            panel(self.X, self.states, self.g, "protcted")
        keep = ~((self.g == "A") & (self.y == 2))
        with self.assertRaisesRegex(ValueError, "every treatment state"):
            fit_protected_rank(self.X[keep], self.y[keep], self.g[keep])
        with self.assertRaisesRegex(ValueError, "every treatment state"):
            geometry(self.X[keep], self.states[keep], self.g[keep])
        broken = self.X.copy()
        broken[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            panel(broken, self.states, self.g, "base_ols")


if __name__ == "__main__":
    unittest.main()
