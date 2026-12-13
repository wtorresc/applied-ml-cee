"""Check the information available to the neighbouring-tile diagnostic."""

import unittest

import cee_l15_convolutional_networks as cnn
import numpy as np
import pandas as pd


class SiblingTest(unittest.TestCase):
    """The labels of held tiles cannot influence the score of another held tile."""

    def setUp(self) -> None:
        """Use adjacent tiles, a duplicate and a separate photo with no labelled neighbour."""
        self.tiles = pd.DataFrame(
            {
                "photo": ["a", "a", "a", "a", "b"],
                "row": [0, 0, 0, 0, 0],
                "col": [0, 1, 2, 1, 1],
                "dup": [0, 0, 0, 1, 0],
                "cracked": [1, 1, 0, 0, 1],
            },
            index=[7, 8, 9, 10, 11],
        )

    def test_unseen_labels_cannot_affect_predictions(self) -> None:
        """Flipping every held label keeps the feature vector exactly the same."""
        known = np.array([0, 3])
        held = np.array([1, 2, 4])
        expected, missing = cnn.sibling_scores(self.tiles, known, held, 0.25)
        np.testing.assert_array_equal(expected, [1.0, 0.25, 0.25])
        self.assertEqual(missing, 2)
        self.tiles.loc[self.tiles.index[held], "cracked"] ^= 1
        actual, _ = cnn.sibling_scores(self.tiles, known, held, 0.25)
        np.testing.assert_array_equal(actual, expected)

    def test_diagonal_counts_once(self) -> None:
        """The eight surrounding positions have equal weight."""
        self.tiles.loc[9, ["row", "col"]] = [1, 2]
        pred, missing = cnn.sibling_scores(self.tiles, np.array([0, 2]), np.array([1]), 0.25)
        np.testing.assert_array_equal(pred, [0.5])
        self.assertEqual(missing, 0)

    def test_disjoint_integer_positions(self) -> None:
        """Reject duplicate, negative, fractional or overlapping tile positions."""
        for known in ([0, 0], [-1], [1], [0.5]):
            with self.subTest(known=known), self.assertRaises((TypeError, ValueError)):
                cnn.sibling_scores(self.tiles, np.array(known), np.array([1]), 0.25)
