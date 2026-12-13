"""Check when matched points determine a rigid motion in three dimensions."""

import unittest

import numpy as np
import registration
from scipy.spatial import cKDTree


class RegistrationTest(unittest.TestCase):
    """Distinguish a planar match from a line or a missing match."""

    def setUp(self) -> None:
        """Use three points on a horizontal plane."""
        self.points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 2, 0]])

    def test_plane_recovers_proper_rotation(self) -> None:
        """Recover a quarter turn and a translation from a triangle."""
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        target = self.points @ rotation.T + [0.1, -0.1, 0.3]
        r, t = registration.kabsch(self.points, target)
        np.testing.assert_allclose(r, rotation, atol=1e-12)
        np.testing.assert_allclose(t, [0.1, -0.1, 0.3], atol=1e-12)

    def test_line_leaves_rotation_undetermined(self) -> None:
        """Reject a line even when four points match."""
        line = np.arange(12).reshape(4, 3)
        with self.assertRaisesRegex(ValueError, "noncollinear"):
            registration.kabsch(line, line)

    def test_distance_cap_removes_all_pairs(self) -> None:
        """Stop before averaging an empty correspondence set."""
        target = self.points + 10
        with self.assertRaisesRegex(ValueError, "three pairs"):
            registration.icp(
                self.points, cKDTree(target), target, np.eye(3), np.zeros(3), caps=(0.1,)
            )

    def test_uncapped_alignment(self) -> None:
        """Keep the uncapped comparison used to assess trimming."""
        target = self.points + 0.1
        r, t, history = registration.icp(
            self.points, cKDTree(target), target, np.eye(3), np.zeros(3), caps=(np.inf,)
        )
        np.testing.assert_allclose(self.points @ r.T + t, target, atol=1e-12)
        self.assertEqual(history[0]["paired"], 1.0)
