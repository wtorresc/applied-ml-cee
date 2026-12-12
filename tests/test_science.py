"""Small numerical and experimental checks that need no course datasets."""

import unittest

import numpy as np

import common


class MetricTest(unittest.TestCase):
    """Protect scores from accidental array broadcasting and truncation."""

    def test_integer_rmse(self) -> None:
        """Subtract and square only after promotion."""
        for dtype in (np.uint8, np.int16, np.float16):
            self.assertEqual(common.rmse(np.array([0], dtype), np.array([255], dtype)), 255)
        with self.assertRaises(ValueError):
            common.rmse(np.array([2**53 + 1]), np.array([2**53]))

    def test_invalid_rmse(self) -> None:
        """Reject undefined scores and unintentional broadcasting."""
        with self.assertRaises(ValueError):
            common.rmse(np.ones((3, 1)), np.ones(3))
        for array in (np.array([]), np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                common.rmse(array, array)
        with self.assertRaises(TypeError):
            common.rmse(np.array([1j]), np.array([1.0]))
