from formulas import *
import unittest


class Safeguards(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(341).uniform(0.2, 2, (240, 3))
        self.x = x
        self.y = 1.6 + 4 * x[:, 0] * x[:, 1]
        self.g = np.arange(len(x)) // 4
        self.test = self.g % 5 == 0

    def calc(self, x, y):
        return compare(x, y, ["a", "b", "c"], self.g, self.test)

    def test_holdout_labels(self):
        y = self.y.copy()
        y[self.test] += 100000
        a, p = self.calc(self.x, self.y)
        b, q = self.calc(self.x, y)
        self.assertEqual(a["equation"], b["equation"])
        for k in p:
            np.testing.assert_array_equal(p[k], q[k])

    def test_holdout_features(self):
        x = self.x.copy()
        x[np.flatnonzero(self.test)[-1]] = 50
        a, p = self.calc(self.x, self.y)
        b, q = self.calc(x, self.y)
        self.assertEqual(a["equation"], b["equation"])
        for k in p:
            np.testing.assert_allclose(p[k][:-1], q[k][:-1])

    def test_no_group_overlap(self):
        self.test[0] = False
        with self.assertRaises(ValueError):
            self.calc(self.x, self.y)

    def test_scale_and_order(self):
        a, p = self.calc(self.x, self.y)
        self.assertLess(a["scores"]["search"]["rmse"], 1e-8)
        b, q = compare(
            self.x[::-1], self.y[::-1], ["a", "b", "c"], self.g[::-1], self.test[::-1]
        )
        np.testing.assert_allclose(p["search"], q["search"][::-1])

    def test_bad_inputs(self):
        x = self.x.copy()
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.calc(x, self.y)

    def test_constant(self):
        a, p = self.calc(self.x, np.full(240, 3.0))
        self.assertEqual(a["terms"], 0)


if __name__ == "__main__":
    unittest.main()
