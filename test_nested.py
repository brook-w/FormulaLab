import itertools
import unittest

import numpy as np
from formulas import compare, dictionary
from hybrid import canonical, INDEX, evaluate, search


class NestedChecks(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(43).uniform(0.5, 3, (200, 4))
        x, z, u, v = self.X.T
        self.y = 4 + 1.8 * (x + z) / (u + v)
        self.g = np.arange(200) // 2
        self.mask = self.g >= 80
        self.names = ["x", "z", "u", "v"]

    def run_search(self, y):
        return compare(self.X, y, self.names, self.g, self.mask, nested=True)

    def test_nested_ratio_and_label_isolation(self):
        info, pred = self.run_search(self.y)
        self.assertEqual(info["terms"], 1)
        self.assertIn("((x+z)/(u+v))", info["equation"])
        np.testing.assert_allclose(pred["search"], self.y[self.mask])
        changed = self.y.copy()
        changed[self.mask] *= 20
        info2, pred2 = self.run_search(changed)
        self.assertEqual(info["equation"], info2["equation"])
        np.testing.assert_array_equal(pred["search"], pred2["search"])

    def test_invalid_denominator(self):
        self.X[-1, 3] = -self.X[-1, 2]
        with self.assertRaisesRegex(ValueError, "undefined"):
            self.run_search(self.y)

    def test_size_guard(self):
        with self.assertRaisesRegex(ValueError, "2 to 6"):
            dictionary(np.ones((10, 7)), list("abcdefg"), nested=True)

    def test_baseline_prefix(self):
        basic, names, q = dictionary(self.X, self.names)
        extra, labels, q2 = dictionary(self.X, self.names, nested=True)
        self.assertEqual(names, labels[: len(names)])
        self.assertEqual(q, q2)
        np.testing.assert_array_equal(basic, extra[:, : len(names)])

    def test_grammar(self):
        keys = {canonical(c) for c in itertools.product(range(4), repeat=7)}
        self.assertEqual(keys, set(INDEX))
        for row in [
            (1, 0, 0, 3, 2, 2, 0),
            (1, 0, 1, 2, 3, 3, 3),
            (3, 1, 0, 0, 2, 0, 2),
        ]:
            np.testing.assert_allclose(
                evaluate(row, self.X.T), evaluate(canonical(row), self.X.T)
            )

    def test_search_reproducible(self):
        args = (self.X.T, self.y, 15, False, True)
        self.assertEqual(search(*args), search(*args))
