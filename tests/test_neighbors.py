"""Small checks for the concrete and bridge nearest-neighbor experiments."""

import unittest

import cee_l03_generalization as bridges_cv
import numpy as np


class BridgeValidationTest(unittest.TestCase):
    """A prediction belongs to one held-out row and uses only its training block."""

    def test_invalid_folds(self) -> None:
        """Even a complete prediction vector can conceal overlap or overwritten rows."""
        a, b = np.array([0, 1]), np.array([2, 3])
        valid = [(a, b), (b, a)]
        for folds in (
            [*valid, (a, b)],
            [(np.array([0, 1, 2]), b), (b, a)],
            [(a, np.array([2, 3, 3])), (b, a)],
            [(np.array([0, 0]), b), (b, a)],
            [(a, np.array([-2, -1])), (b, a)],
            [(a, np.array([2, 4])), (b, a)],
            [(a.astype(float), b), (b, a)],
            [(a, b)],
        ):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                bridges_cv.check_folds(folds, 4)

    def test_fold_predictions(self) -> None:
        """Unsorted k values use the right prefix and holdouts cannot train the scaler."""
        X = np.array([[0, 0], [1, 1], [0, 0.8], [1000, 0]])
        y = np.array([2, 6, 3, 9])
        a, b = np.array([0, 1]), np.array([2, 3])
        pred = bridges_cv.cv_predict(X, y, [(a, b), (b, a)], np.array([2, 1]))
        np.testing.assert_array_equal(pred[b], [[4, 2], [4, 6]])
        np.testing.assert_array_equal(pred[a], [[6, 3], [6, 3]])

    def test_invalid_inputs(self) -> None:
        """Reject fractional, impossible and boolean k values and broadcast targets."""
        X, y = np.arange(3)[:, None], np.arange(3)
        for ks in ([], [0], [-1], [1.5], [4], [True], [[1]]):
            with self.subTest(ks=ks), self.assertRaises(ValueError):
                bridges_cv.holdout_predict(X, y, X, np.array(ks))
        with self.assertRaises(ValueError):
            bridges_cv.holdout_predict(X, y[:, None], X, np.array([2]))

    def test_unsigned_rmse(self) -> None:
        """Promote unsigned values before subtracting or squaring."""
        errors = bridges_cv.rmse_per_k(np.array([[0, 255]], np.uint8), np.array([200], np.uint8))
        np.testing.assert_array_equal(errors, [200, 55])

    def test_lossy_ratings(self) -> None:
        """Reject lossy integer conversion and invalid targets before fitting."""
        X = np.arange(2)[:, None]
        for value, error in [(2**53 + 1, ValueError), (np.inf, ValueError), (1j, TypeError)]:
            with self.subTest(value=value), self.assertRaises(error):
                bridges_cv.holdout_predict(X, np.array([0, value]), X, np.array([1]))
