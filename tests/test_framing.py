"""Regression checks for grouped model selection in Lecture 1."""

import unittest

import cee_l01_framing as framing
import numpy as np


class GroupedSelectionTest(unittest.TestCase):
    """Use small synthetic designs to test the split protocol without course data."""

    def test_validation_holds_out_all_ages(self) -> None:
        """Each design must be predicted from the other design."""
        design = np.repeat([0, 1], 2)
        x = np.column_stack([design, [7, 28, 7, 28]])
        strength = np.repeat([20, 40], 2)
        self.assertEqual(framing.val_rmse(x, strength, design, k=1, folds=2), 20)

    def test_invalid_design_splits(self) -> None:
        """Reject overlap and a test set that cannot form two independent groups."""
        x = np.ones((6, 8))
        y = np.ones(6)
        design = np.repeat([0, 1, 2], 2)
        for boundary in (3, 4):
            with self.subTest(boundary=boundary), self.assertRaisesRegex(ValueError, "design"):
                framing.search_one_split(
                    x, y, design, np.arange(boundary), np.arange(boundary, 6), halves_seed=0
                )
        with self.assertRaisesRegex(ValueError, "split"):
            framing.search_all_splits(x, y, design, [])

    def test_validation_rejects_broadcasts_and_lossy_integers(self) -> None:
        """A column of strengths would produce a matrix of pairwise errors."""
        x = np.ones((6, 1))
        for y in (np.ones((6, 1)), np.full(6, 2**53 + 1)):
            with self.subTest(shape=y.shape), self.assertRaises(ValueError):
                framing.val_rmse(x, y, np.arange(6), k=1, folds=2)

    def test_normal_order_statistic(self) -> None:
        """For two independent draws the selection gain is sigma / sqrt(pi)."""
        self.assertAlmostEqual(framing.expected_min(1, 10, 2), 10)
        self.assertAlmostEqual(framing.expected_min(2, 10, 2), 10 - 2 / np.sqrt(np.pi))
        for m, sd in ((0, 1), (1, -1), (1, np.nan)):
            with self.subTest(m=m, sd=sd), self.assertRaises(ValueError):
                framing.expected_min(m, 10, sd)
