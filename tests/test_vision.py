"""Test the tile features and neighbouring-label diagnostic in the vision lectures."""

import unittest
from unittest import mock

import cee_l15_convolutional_networks as cnn
import numpy as np
import pandas as pd
import torch

import sdnet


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


class FeatureTest(unittest.TestCase):
    """Check the model outputs before a probe can learn from them."""

    def test_float32_batches(self) -> None:
        """Reject promotion, missing rows and non-finite values even in the last batch."""
        first = np.zeros((2, 3), dtype=np.float32)
        last = np.ones((1, 3), dtype=np.float32)
        actual = sdnet.feature_rows([first, last], 3, 3)
        np.testing.assert_array_equal(actual, np.vstack([first, last]), strict=True)
        for invalid in (last.astype(np.float64), last[:, :2], first, last[0], last * np.nan):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                sdnet.feature_rows([first, invalid], 3, 3)

    def test_cache_alignment(self) -> None:
        """Broadcastable arrays and NaN gaps cannot pass the reproduction check."""
        batch = np.ones((2, 3), dtype=np.float32)
        self.assertEqual(sdnet.cache_gap(batch, batch.copy()), 0)
        for cache in (batch[:1], batch.astype(np.float64), batch * np.nan, batch + 0.1):
            with self.subTest(cache=cache), self.assertRaises(ValueError):
                sdnet.cache_gap(batch, cache)

    def test_tile_scale(self) -> None:
        """Reject factors that would be silently rounded or leave the image unchanged."""
        for factor in (0, -1, True, 1.5, 3, 512):
            with self.subTest(factor=factor), self.assertRaisesRegex(ValueError, "divisor"):
                cnn._tile_at(("unused", factor))


class GradientTest(unittest.TestCase):
    """Test the from-scratch derivatives and the lifetime of activation hooks."""

    def test_derivatives(self) -> None:
        """Compare the input, filter and bias derivatives to PyTorch in float64."""
        check = cnn.verify_conv()
        for key in ("y", "dx", "dw", "db"):
            self.assertLess(check[key], 1e-10, key)

    def test_hook_removed_on_error(self) -> None:
        """Rerunning after a failed forward pass must not keep stale activations."""
        model = torch.nn.Module()
        model.layer1 = torch.nn.Identity()
        with (
            mock.patch.object(model, "forward", side_effect=RuntimeError("failed")),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            cnn.effective_rf(model, torch.zeros((1, 3, 8, 8)))
        self.assertFalse(model.layer1._forward_hooks)
