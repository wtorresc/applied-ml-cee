"""Check the concrete strength models against small analytical examples."""

import unittest

import cee_l10_calibration_quantiles as quantiles
import numpy as np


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
