"""Numerical and holdout checks for the tree and explanation examples."""

import unittest

import cee_l08_trees_explanations as trees
import numpy as np
from sklearn.tree import DecisionTreeRegressor


class TreeTest(unittest.TestCase):
    """CART gains and Shapley values retain the units of their inputs."""

    def test_integer_and_shifted_targets(self) -> None:
        """Squaring a large integer or subtracting large sums must not erase a split."""
        x = np.array([[120], [120], [125], [125]], dtype=np.int8)
        for y in (
            np.array([0, 0, 65536, 65536], dtype=np.int32),
            np.array([0, 0, 1, 1]) + 10**12,
            np.array([0, 0, 1, 1]) * 1e-9,
        ):
            with self.subTest(y=y):
                feature, threshold, gain = trees.best_split(x, y)
                self.assertEqual((feature, threshold), (0, 122.5))
                self.assertAlmostEqual(gain / float(y[-1] - y[0]) ** 2, 1)
                np.testing.assert_array_equal(trees.predict_tree(trees.grow(x, y, 1), x), y)

    def test_tree_matches_reference(self) -> None:
        """Verify the complete fitted tree on data with a unique best split per node."""
        x = np.arange(8).reshape(-1, 1)
        y = np.array([1, 1, 4, 4, 12, 12, 14, 14])
        ref = DecisionTreeRegressor(max_depth=2, min_samples_leaf=2).fit(x, y)
        np.testing.assert_array_equal(trees.predict_tree(trees.grow(x, y, 2, 2), x), ref.predict(x))

    def test_unrepresentable_targets(self) -> None:
        """Adjacent large integers must not become the same response."""
        with self.assertRaises(ValueError):
            trees.best_split(np.arange(2)[:, None], np.array([2**53, 2**53 + 1]))

    def test_fractional_explanation(self) -> None:
        """Integer background rows must preserve the explained row's fractional inputs."""
        background = np.array([[0, 2], [2, 4]])
        x = np.array([1.5, 3.25])
        base, phi = trees.shapley(lambda a: a[:, 0] + 3 * a[:, 1], x, background)
        self.assertEqual(base, 10)
        np.testing.assert_array_equal(phi, [0.5, 0.75])
        with self.assertRaises(ValueError):
            trees.shapley(lambda a: a[:, :1], x, background)

    def test_out_of_fold_partition(self) -> None:
        """Require each test row once and hold out all members of each group."""
        a, b = np.arange(2), np.arange(2, 4)
        splits = [(a, b), (b, a)]
        trees.validate_folds(splits, 4, np.array([0, 0, 1, 1]))
        with self.assertRaisesRegex(ValueError, "group"):
            trees.validate_folds(splits, 4, np.array([0, 1, 0, 1]))
        for bad in (splits * 2, splits[:1], [(a, a)], [(a, -b)], [(a, b.astype(float))]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trees.validate_folds(bad, 4)

    def test_bracket_tie_and_failure(self) -> None:
        """Equal scores favor the simpler model, and invalid scores stop the search."""
        ladder = (0, 1, 2)
        self.assertEqual(trees.bracket(lambda _: 0.5, ladder, ladder)[0], 0)
        with self.assertRaises(ValueError):
            trees.bracket(lambda _: np.nan, ladder, ladder)
