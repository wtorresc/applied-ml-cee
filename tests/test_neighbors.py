"""Small checks for the concrete and bridge nearest-neighbor experiments."""

import unittest

import cee_l02_nearest_neighbors as neighbors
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


class ConcreteNeighborsTest(unittest.TestCase):
    """Neighbor selection, sample spreads and the retrospective margin comparison."""

    def test_stable_distances(self) -> None:
        """Integer squares can wrap and a large common offset can erase differences."""
        for offset, dtype in [(0, np.uint8), (1e12, np.float64)]:
            with self.subTest(offset=offset):
                X = np.array([[16], [1], [2]], dtype=dtype) + offset
                y = np.array([99, 10, 20])
                pred, spread = neighbors.knn_regress(X, y, np.array([[offset]], dtype=dtype), 2)
                np.testing.assert_array_equal(pred, [15])
                np.testing.assert_allclose(spread, [np.sqrt(50)])

    def test_tied_cutoff(self) -> None:
        """The listing retains training order for exactly equal distances."""
        X = np.array([[0], [1], [-1], [0]])
        y = np.array([10, 20, 50, 100])
        pred, _ = neighbors.knn_regress(X[:3], y[:3], X[3:], 2)
        np.testing.assert_array_equal(pred, [15])
        fit = neighbors.knn_fit(X, y, np.arange(3), np.array([3]), 2, scale=True)
        strengths = y[fit.neighbors]
        np.testing.assert_array_equal(fit.pred, strengths.mean(axis=1))
        np.testing.assert_array_equal(fit.spread, strengths.std(axis=1, ddof=1))

    def test_sample_spread_inputs(self) -> None:
        """A sample spread needs two real observations and an attainable count."""
        X, y = np.arange(3)[:, None], np.arange(3)
        for k in (True, 1, 2.5, 4):
            with self.subTest(k=k), self.assertRaises(ValueError):
                neighbors.knn_regress(X, y, X, k)
        with self.assertRaises(ValueError):
            neighbors.knn_regress(X, y[:, None], X, 2)
        with self.assertRaises(TypeError):
            neighbors.knn_regress(X * 1j, y, X, 2)

    def test_draw_counts(self) -> None:
        """A 400-count total must survive multiplication with a boolean mask."""
        x, s, y = np.array([36, 36, 36, 38]), np.array([2, 2, 0, 0]), np.array([30, 30, 38, 38])
        gap, margin = neighbors.spread_vs_fixed(x, s, y, np.full((1, 4), 200, np.uint8))
        np.testing.assert_allclose(gap, [-0.5])
        np.testing.assert_allclose(margin, [1.01])

    def test_invalid_draws(self) -> None:
        """Both error rates require positive class counts in every resample."""
        y = np.array([30, 40])
        for counts in ([0, 1], [1, 0], [1, -1], [1, 0.5], [np.nan, 1], [1, 1, 1]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                neighbors.spread_vs_fixed(y, y * 0, y, np.array([counts]))
