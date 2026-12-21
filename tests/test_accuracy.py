"""Regression tests for area-adjusted map accuracy."""

import unittest

import numpy as np

from pyxccd import assess_accuracy


class TestAccuracy(unittest.TestCase):
    def test_published_matrix(self):
        counts = [[66, 0, 5, 4], [0, 55, 8, 12], [1, 0, 153, 11], [2, 1, 9, 313]]
        weights = [0.02, 0.015, 0.32, 0.645]
        result = assess_accuracy(counts, weights)
        self.assertAlmostEqual(result["oa"], 0.9465118881118881)
        np.testing.assert_allclose(result["area"], [.023508625, .012984615, .317522145, .645984615])
        self.assertAlmostEqual(result["pa"][2] - result["pa_ci"][2, 0], .03432442266661105)

    def test_small_matrix(self):
        counts = np.array([[4, 1, 0], [0, 3, 1], [1, 0, 4]], dtype=np.int64)
        weights = np.array([.5, .3, .2], dtype=np.float64)
        r = assess_accuracy(counts, weights, 10000)
        self.assertAlmostEqual(r["oa"], .785)
        np.testing.assert_allclose(r["area"], [4400, 3250, 2350])
        np.testing.assert_allclose(r["ua"], [.8, .75, .8])
        np.testing.assert_allclose(r["pa"], [.4/.44, .225/.325, .16/.235])
        np.testing.assert_allclose(r["oa_ci"], [.785 - 1.96 * np.sqrt(.017225), 1.0])
        np.testing.assert_allclose(r["area_ci"], r["area_proportions_ci"] * 10000)

    def test_twenty_classes(self):
        r = assess_accuracy(2 * np.eye(20), np.full(20, .05))
        np.testing.assert_allclose(r["oa_ci"], [1, 1])

    def test_missing_reference_class(self):
        r = assess_accuracy([[2, 0], [3, 0]], [.4, .6])
        self.assertTrue(np.isnan(r["pa_ci"][1]).all())

    def test_invalid_inputs(self):
        for matrix, weights in [([[1, 0], [0, 2]], [.5, .5]), ([[2.5]], [1]), ([[3]], [.9])]:
            with self.assertRaises(ValueError):
                assess_accuracy(matrix, weights)


if __name__ == "__main__":
    unittest.main()
