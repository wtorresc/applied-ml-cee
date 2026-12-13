"""Check how the valve optimization handles the limits of a pressure scan."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import cee_l12_gaussian_processes as gp


class ScanTest(unittest.TestCase):
    """Exercise boundary selection without launching a simulator or a worker process."""

    def setUp(self) -> None:
        """Use three pressures with a known interior optimum."""
        self.town = mock.Mock(n1=1.0)
        self.town.run.side_effect = lambda a, b: SimpleNamespace(leak=(a - 2) ** 2 + b)
        with mock.patch.object(gp, "ProcessPoolExecutor"):
            self.pool = gp.Pool(self.town)

    def test_infeasible_edges(self) -> None:
        """A feasible interior point is still interior when both edge settings fail."""
        with mock.patch.object(self.pool, "map", return_value=[None, 4.0, None]):
            self.assertEqual(self.pool._best("lattice", [1, 2, 3], 1.0), (2, 4.0))
        self.town.run.assert_called_once_with(2, 4.0)

    def test_infeasible_scan(self) -> None:
        """An empty feasible set gives no numerical optimum."""
        with (
            mock.patch.object(self.pool, "map", return_value=[None] * 3),
            self.assertRaisesRegex(RuntimeError, "no feasible"),
        ):
            self.pool._best("boundary", [1, 2, 3], 1.0)
        self.town.run.assert_not_called()

    def test_edge_and_invalid_result(self) -> None:
        """Distinguish a truncated search from a failed simulation."""
        with mock.patch.object(self.pool, "map", return_value=[1.0, 5.0, 7.0]):
            with self.assertRaisesRegex(RuntimeError, "edge"):
                self.pool._best("lattice", [1, 2, 3], 1.0)
            self.town.run.side_effect = lambda _a, _b: SimpleNamespace(leak=math.nan)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                self.pool._best("lattice", [1, 2, 3], 1.0)
