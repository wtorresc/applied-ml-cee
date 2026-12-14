"""Check the concrete strength models against small analytical examples."""

import unittest

import cee_l10_calibration_quantiles as quantiles
import numpy as np
import pandas as pd


class QuantileTest(unittest.TestCase):
    """Exercise loss alignment, residual degrees of freedom and design limits."""

    def test_residual_spread(self) -> None:
        """Duplicate intercepts cost one degree of freedom."""
        y = np.array([1, 2, 3])
        _, spread = quantiles.fit_mean(np.ones((3, 2)), y)
        self.assertAlmostEqual(spread, 1.0)
        with self.assertRaisesRegex(ValueError, "degrees of freedom"):
            quantiles.fit_mean(np.eye(3), y)

    def test_unsigned_errors(self) -> None:
        """A negative residual should carry the overprediction penalty."""
        y = np.array([1, 3], dtype=np.uint8)
        q = np.array([3, 1], dtype=np.uint8)
        np.testing.assert_allclose(quantiles.pinball_each(y, q, 0.25), [1.5, 0.5])
        with self.assertRaises(ValueError):
            quantiles.pinball(y, q[:, None], 0.25)
        with self.assertRaises(ValueError):
            quantiles.pinball(np.array([2**53 + 1]), np.zeros(1), 0.5)

    def test_quantile_inputs(self) -> None:
        """Reject invalid levels and a column of responses before fitting."""
        x = np.ones((2, 1))
        for tau in (0, 1, np.nan):
            with self.assertRaises(ValueError):
                quantiles.fit_quantile(x, np.arange(2), tau)
        with self.assertRaises(ValueError):
            quantiles.fit_quantile(x, x, 0.5)

    def test_interpolation(self) -> None:
        """Locate the target only inside a rising, aligned grid."""
        grid = np.array([300, 400])
        strength = np.array([30, 40])
        self.assertEqual(quantiles.cement_for_fc(grid, strength, "test"), 350)
        for x, y in ((grid[::-1], strength), (grid, strength[:1]), (grid, strength + 10)):
            with self.assertRaises(ValueError):
                quantiles.cement_for_fc(x, y, "test")

    def test_full_band_partition(self) -> None:
        """Extreme predictions and both cut points each belong to a single band."""
        means = [-9, 0, 29, 30, 49, 50, 200, 300]
        rows = pd.DataFrame({"mean": means, "y": np.arange(len(means))})
        masks = np.stack([quantiles.in_band(rows, band) for band in quantiles.BANDS])
        np.testing.assert_array_equal(masks.sum(axis=0), np.ones(len(means)))
        result = quantiles.attempt(rows)
        self.assertEqual([result[k]["tests"] for k in quantiles.BAND_NAMES], [3, 2, 3])
        with self.assertRaises(ValueError):
            quantiles.attempt(rows.assign(mean=np.nan))

    def test_perfect_predictions(self) -> None:
        """Report a zero gap and an undefined loss ratio for a perfect fit."""
        y = [10, 40, 60]
        rows = pd.DataFrame(
            {"mean": y, "y": y, "design": "one", **dict.fromkeys(quantiles.METHODS, y)}
        )
        stats = quantiles.design_bootstrap(rows)["pinball_gap"]["none_minus_qr"]
        self.assertEqual(stats["gap"], 0)
        self.assertIsNone(stats["ratio"])
        with self.assertRaises(ValueError):
            quantiles.design_bootstrap(rows.assign(design=None))
