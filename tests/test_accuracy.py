"""Tests for area-adjusted map accuracy."""

import unittest

import numpy as np

from pyxccd import assess_accuracy

Z95 = 1.959963984540054


class TestAccuracy(unittest.TestCase):

    def test_published_matrix(self):
        counts = [
            [66, 0, 5, 4],
            [0, 55, 8, 12],
            [1, 0, 153, 11],
            [2, 1, 9, 313],
        ]
        weights = [0.02, 0.015, 0.32, 0.645]

        r = assess_accuracy(counts, weights)

        self.assertAlmostEqual(r["oa"], 0.9465118881118881)

        np.testing.assert_allclose(
            r["area"],
            [0.023508625, 0.012984615, 0.317522145, 0.645984615],
        )

        self.assertAlmostEqual(
            r["pa"][2] - r["pa_ci"][2, 0],
            0.03432379194728974,
        )

    def test_small_matrix(self):
        counts = np.array(
            [[4, 1, 0], [0, 3, 1], [1, 0, 4]],
            dtype=np.int64,
        )
        weights = np.array([0.5, 0.3, 0.2], dtype=np.float64)

        r = assess_accuracy(counts, weights, 10000)

        self.assertAlmostEqual(r["oa"], 0.785)

        np.testing.assert_allclose(r["area"], [4400, 3250, 2350])

        np.testing.assert_allclose(r["ua"], [0.8, 0.75, 0.8])

        np.testing.assert_allclose(r["pa"], [0.4 / 0.44, 0.225 / 0.325, 0.16 / 0.235])

        np.testing.assert_allclose(
            r["oa_ci"],
            [0.785 - Z95 * np.sqrt(0.017225), 1.0],
        )

        np.testing.assert_allclose(
            r["area_ci"],
            r["area_proportions_ci"] * 10000,
        )

    def test_confidence_levels(self):
        counts = [[4, 1, 0], [0, 3, 1], [1, 0, 4]]
        weights = [0.5, 0.3, 0.2]

        default = assess_accuracy(counts, weights, 10000)

        z_values = {
            0.90: 1.6448536269514722,
            0.95: Z95,
            0.99: 2.5758293035489004,
        }

        interval_keys = (
            "pa_ci",
            "ua_ci",
            "oa_ci",
            "area_proportions_ci",
            "area_ci",
        )

        results = {}

        for level, z in z_values.items():
            with self.subTest(confidence_level=level):
                r = assess_accuracy(
                    counts,
                    weights,
                    total_area=10000,
                    confidence_level=level,
                )

                results[level] = r

                # Verify the overall accuracy confidence interval.
                margin = z * np.sqrt(0.017225)

                expected_ci = np.clip(
                    [0.785 - margin, 0.785 + margin],
                    0,
                    1,
                )

                np.testing.assert_allclose(r["oa_ci"], expected_ci)

                # Point estimates must not depend on confidence level.
                for key in ("pa", "ua", "oa", "area"):
                    np.testing.assert_allclose(r[key], default[key])

                # Explicit 95% must match the default.
                if level == 0.95:
                    for key in interval_keys:
                        np.testing.assert_allclose(r[key], default[key])

        # Higher confidence levels produce wider intervals.
        for key in interval_keys:
            with self.subTest(interval=key):
                ci90 = results[0.90][key]
                ci95 = results[0.95][key]
                ci99 = results[0.99][key]

                self.assertTrue(np.all(ci99[..., 0] <= ci95[..., 0]))
                self.assertTrue(np.all(ci95[..., 0] <= ci90[..., 0]))
                self.assertTrue(np.all(ci99[..., 1] >= ci95[..., 1]))
                self.assertTrue(np.all(ci95[..., 1] >= ci90[..., 1]))

    def test_twenty_classes(self):
        r = assess_accuracy(
            2 * np.eye(20),
            np.full(20, 0.05),
        )

        np.testing.assert_allclose(r["oa_ci"], [1, 1])

    def test_missing_reference_class(self):
        r = assess_accuracy(
            [[2, 0], [3, 0]],
            [0.4, 0.6],
        )

        self.assertTrue(np.isnan(r["pa"][1]))
        self.assertTrue(np.isnan(r["pa_ci"][1]).all())

    def test_invalid_inputs(self):
        cases = [
            ([[1, 0], [0, 2]], [0.5, 0.5]),
            ([[2.5]], [1]),
            ([[3]], [0.9]),
        ]

        for matrix, weights in cases:
            with self.subTest(matrix=matrix, weights=weights):
                with self.assertRaises(ValueError):
                    assess_accuracy(matrix, weights)

    def test_invalid_confidence_levels(self):
        invalid_levels = [
            0,
            1,
            -0.1,
            1.1,
            95,
            np.nan,
            np.inf,
            "0.95",
            [0.95],
        ]

        for level in invalid_levels:
            with self.subTest(confidence_level=level):
                with self.assertRaises(ValueError):
                    assess_accuracy(
                        [[2]],
                        [1],
                        confidence_level=level,
                    )


if __name__ == "__main__":
    unittest.main()
