"""Check point selection, neighborhood geometry and held-out classification."""

import unittest
from unittest import mock

import cee_l22_point_clouds as clouds
import numpy as np
import torch
from matplotlib.figure import Figure
from scipy.spatial import cKDTree

import craslab


class CloudTest(unittest.TestCase):
    """Use a regular grid with tied nearest neighbors."""

    def setUp(self) -> None:
        """Build a small scan with a point on a voxel boundary."""
        self.xyz = np.indices((4, 4, 4)).reshape(3, -1).T.astype(float)
        n = len(self.xyz)
        self.cloud = clouds.Cloud(
            self.xyz, np.ones((n, 7), np.float32), np.arange(n) % 6, np.zeros(n, int)
        )
        self.mask = np.ones(n, bool)

    def test_neighborhood_order(self) -> None:
        """Preserve all 24 neighboring indices, including ties."""
        old = cKDTree(self.xyz).query(self.xyz, k=24)
        new = clouds.point_index(self.xyz).query(self.xyz, k=24)
        for a, b in zip(old, new, strict=True):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            clouds.eigen_features(self.xyz[:2])

    def test_selection(self) -> None:
        """Voxel coordinates must fit in int64 and the stride must tile the column."""
        grid = np.array([[-0.1, 0, 0], [0, 0, 0], [0.1, 0, 0]])
        np.testing.assert_array_equal(clouds.voxel_first(grid, 1), [0, 1])
        for size in (0, np.nan, 1e-30):
            with self.assertRaises(ValueError):
                clouds.voxel_first(grid, size)
        with self.assertRaises(ValueError):
            clouds.blocks(self.cloud, self.mask, 1.1)
        with self.assertRaises(ValueError):
            clouds.blocks(self.cloud, self.mask.astype(int), clouds.BLOCK)

    def test_covariance_inputs(self) -> None:
        """Keep full precision for trees and reduce only the network batch."""
        with self.assertRaises(ValueError):
            clouds.tree_inputs(self.cloud)
        c = self.cloud.with_eig()
        self.assertEqual(clouds.tree_inputs(c).shape, (64, 11))
        blocks = clouds.blocks(c, self.mask, clouds.BLOCK)[:2]
        picks = [b.idx[:2] for b in blocks]
        reference = np.hstack([c.feat, c.eig.astype(np.float32)])[np.stack(picks)]
        reference[:, :, :2] -= np.stack([b.centre for b in blocks])[:, None].astype(np.float32)
        batch = clouds.columns(c, blocks, picks, "cpu", 13)
        np.testing.assert_array_equal(batch.numpy(), reference)
        self.assertEqual(c.eig.dtype, np.float64)
        with self.assertRaises(ValueError):
            clouds.columns(c, blocks[:1], [np.array([-1])], "cpu")

    def test_padding_policy(self) -> None:
        """Each original point keeps the prediction of its final appearance."""
        block = clouds.Block(np.arange(7), np.zeros(2))
        model = mock.Mock(n_in=7)
        model.return_value = torch.eye(2)[:, None, :].expand(2, 4, 2)
        with mock.patch.object(clouds, "NPTS", 4):
            pred = clouds.predict_pointnet(model, self.cloud, [block], "cpu")
        rng = np.random.default_rng(clouds.SEED)
        perm = rng.permutation(block.idx)
        last = rng.choice(perm, 1)
        expected = np.full(len(self.xyz), -1)
        expected[perm[:4]] = 0
        expected[perm[4:]] = 1
        expected[last] = 1
        np.testing.assert_array_equal(pred, expected)

    def test_confusion_indices(self) -> None:
        """Reject invalid bin indices before two different classes alias."""
        with self.assertRaises(ValueError):
            craslab.target_of(np.array([-1]))
        for bad in (np.array([-1]), np.array([6]), np.array([1.5]), np.array([[1]])):
            with self.assertRaises(ValueError):
                clouds.confusion(np.array([1]), bad)
        cm = clouds.confusion(np.array([-1, 0]), np.array([-1, 0]))
        self.assertEqual(cm.sum(), 1)
        self.assertAlmostEqual(clouds.scores(cm)["miou"], 1 / 6)
        with self.assertRaises(ValueError):
            clouds.scores(np.zeros_like(cm))

    def test_plot_and_stopping(self) -> None:
        """Exercise 3D heights, fractional sizes and explicit early stopping."""
        axes = Figure().add_subplot(projection="3d")
        clouds._scatter3(axes, self.xyz / 4, "blue", 0.8)
        marks = axes.collections[0]
        np.testing.assert_allclose(marks.get_sizes(), [0.8])
        np.testing.assert_allclose(marks._offsets3d[2], self.xyz[:, 2] / 4)
        rng = np.random.default_rng(11)
        with mock.patch.object(clouds, "TREE_ROUNDS", 2):
            fitted = clouds.fit_trees(rng.normal(size=(120, 11)), np.arange(120) % 6, rng)
        self.assertTrue(fitted.do_early_stopping_)
