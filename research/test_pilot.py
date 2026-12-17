import unittest

import numpy as np

from pilot import plate, score


class Checks(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((3, 2, 2))
        self.x[:, 0, 0] = [1, 1, -3]
        self.g = ["p", "p", "q"]

    def test_equal_families(self):
        r = score(self.x, self.g)
        self.assertAlmostEqual(r["delta_nats"], -1)
        self.assertEqual(r["mean_absolute_family_delta"], 2)

    def test_swap(self):
        for x in [self.x[:, ::-1], self.x[:, :, ::-1]]:
            self.assertEqual(score(x, self.g)["delta_nats"], 1)

    def test_null(self):
        self.assertEqual(score(self.x * 0, self.g)["interval95"], [0, 0])

    def test_shift(self):
        self.assertEqual(score(self.x + 10, self.g), score(self.x, self.g))

    def test_invalid(self):
        for x in [self.x * np.nan, self.x[:, 0]]:
            self.assertRaises(ValueError, score, x, self.g)
        self.assertRaises(ValueError, score, self.x, ["p"] * 3)

    def test_independent_layout(self):
        f = np.random.default_rng(12).normal(size=(12, 4))
        self.assertEqual(plate(f, [1] * 12)[1], plate(f, [-1] * 12)[1])
        self.assertRaises(ValueError, plate, f * 0, [0] * 12)
