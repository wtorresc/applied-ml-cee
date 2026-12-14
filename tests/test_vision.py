"""Test the tile features and neighbouring-label diagnostic in the vision lectures."""

import unittest
from unittest import mock

import cee_l15_convolutional_networks as cnn
import cee_l16_segmentation as segmentation
import cee_l18_vision_foundation as vision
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


class FoundationTest(unittest.TestCase):
    """Protect CLIP scoring and SAM comparisons without downloading either model."""

    def test_surface_coverage(self) -> None:
        """Every tile must receive the prompt for exactly one known surface."""
        encoder = mock.Mock(scale=1.0)
        encoder.text.return_value = np.eye(2, dtype=np.float32)
        features = np.eye(2, dtype=np.float32)
        prompts = ("clean {s}", "cracked {s}")
        for surfaces in (["wall"], ["wall", "other"]):
            with self.subTest(surfaces=surfaces), self.assertRaisesRegex(ValueError, "surface"):
                vision.zero_shot(encoder, features, np.array(surfaces), prompts)
        encoder.text.assert_not_called()
        p = vision.zero_shot(encoder, features, np.array(["wall", "deck"]), prompts)
        np.testing.assert_allclose(p, [0.26894142, 0.73105858], atol=1e-7)

    def test_invalid_cosine_inputs(self) -> None:
        """Reject zero vectors, non-finite values and implicit conversion of integers."""
        for features in (np.zeros((1, 2)), np.array([[np.nan, 1.0]]), np.array([[1, 2]])):
            with self.subTest(features=features), self.assertRaises(ValueError):
                vision.unit_rows(features)

    def test_aligned_masks(self) -> None:
        """Mask overlap counts pixels in a common frame and rejects empty unions."""
        a = np.eye(3, dtype=bool)
        self.assertEqual(vision.iou(a, a), 1.0)
        self.assertEqual(vision.iou(a, ~a), 0.0)
        for b in (a[:1], a.astype(np.uint8), a[:, None]):
            with self.subTest(shape=b.shape), self.assertRaises(ValueError):
                vision.iou(a, b)
        empty = np.zeros_like(a)
        with self.assertRaisesRegex(ValueError, "undefined"):
            vision.iou(empty, empty)

    def test_click_coordinates(self) -> None:
        """Catch fractional and off-image clicks before the processor rescales them."""
        sam = vision.Sam(mock.Mock(), mock.Mock())
        image = np.zeros((2, 4, 3), dtype=np.uint8)
        for point in ([0, 2], [4, 0], [-1, 0], [1, 0.5]):
            with self.subTest(point=point), self.assertRaises((ValueError, TypeError)):
                sam.masks(image, [[point]], [])
        with self.assertRaisesRegex(ValueError, "interior"):
            vision.along(np.eye(3, dtype=bool), 2)


class SegmentationTest(unittest.TestCase):
    """Check pixel scoring and the cost of upsampling in Lecture 16."""

    def test_tolerance_and_empty_masks(self) -> None:
        """A nearby mark on another image cannot match a missing crack."""
        pred = np.zeros((3, 3, 4), dtype=bool)
        truth = np.zeros_like(pred)
        pred[[0, 1], 0, 0] = True
        truth[0, 0, 1] = truth[2, 0, 0] = True
        counts = segmentation.image_counts(pred, truth, tol=1)
        self.assertEqual(counts.pooled()["f1"], 0)
        self.assertEqual(counts.pooled()["tol_f1"], 0.5)
        self.assertEqual(counts.pooled(np.array([0, 0]))["tol_f1"], 1)
        self.assertEqual(segmentation.tolerant(pred, truth, tol=0), (0, 0))
        with self.assertRaises(ValueError):
            counts.pooled(np.array([-1]))
        with self.assertRaises(ValueError):
            segmentation.paired(counts, counts, np.array([[0, 1]]))

    def test_invalid_masks(self) -> None:
        """Refuse bitwise inversion of integers and broadcasting across images."""
        b = np.zeros((2, 3, 4), dtype=bool)
        with self.assertRaises(TypeError):
            segmentation.counts(b, b.astype(np.uint8))
        with self.assertRaises(ValueError):
            segmentation.image_counts(b, b[:, :1])
        with self.assertRaises(ValueError):
            segmentation.image_counts(b, b, tol=-1)
        with self.assertRaises(ValueError):
            segmentation.f1_by_threshold(torch.full(b.shape, np.nan), torch.from_numpy(b))

    def test_training_inputs_and_loss(self) -> None:
        """A loss typo must never fall back to cross-entropy alone."""
        x = np.zeros((1, 16, 16), dtype=np.uint8)
        y = np.zeros_like(x, dtype=bool)
        with self.assertRaisesRegex(ValueError, "loss"):
            segmentation.train_unet(x, y, x, y, loss="dice")
        with self.assertRaises(TypeError):
            segmentation.train_unet(x, x, x, y)
        logits = torch.full((1, 1, 2, 2), -torch.inf)
        self.assertEqual(segmentation.dice_loss(logits, torch.zeros_like(logits)).item(), 0)

    def test_grouped_convolution_cost(self) -> None:
        """Count only the channels connected to each input and restore training mode."""
        net = torch.nn.Sequential(
            torch.nn.Conv2d(4, 4, 1, groups=2),
            torch.nn.ConvTranspose2d(4, 6, 3, stride=2, groups=2),
        ).double()
        net[0].eval()
        cost = segmentation.macs(net, (1, 4, 3, 5))
        self.assertEqual(cost, 4 * 3 * 5 * (2 + 3 * 9))
        self.assertTrue(net.training)
        self.assertFalse(net[0].training)
        with self.assertRaises(RuntimeError):
            segmentation.macs(net, (1, 3, 3, 5))
        self.assertTrue(net.training)
        self.assertEqual(segmentation.macs(net, (1, 4, 3, 5)), cost)

    def test_transpose_accumulation(self) -> None:
        """Products must widen before einsum multiplies two bytes."""
        x = np.full((2, 1, 1), 200, np.uint8)
        w = np.full((2, 1, 1, 1), 2, np.uint8)
        np.testing.assert_array_equal(segmentation.conv_transpose2d(x, w, 1), [[[800]]])
        check = segmentation.verify_transpose()
        self.assertLess(check["vs_pytorch"], 1e-12)
        self.assertLess(check["vs_backward"], 1e-12)
