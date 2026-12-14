"""Check recovery, routing and volume accounting for Lecture 24."""

import unittest

import cee_l24_learning_dynamics as dynamics
import numpy as np


class SparseRegressionTest(unittest.TestCase):
    """Exercise the active library with and without a column mask."""

    def test_inactive_terms(self) -> None:
        """A zero column and a forbidden term stay out of every refit."""
        x = np.column_stack([np.ones(3), [-1, 0, 1], np.zeros(3)])
        y = np.array([1, 3, 5])
        np.testing.assert_allclose(dynamics.stlsq(x, y, 0), [3, 2, 0])
        keep = np.array([False, True, True])
        np.testing.assert_allclose(dynamics.stlsq(x, y, 0.2, keep), [0, 2, 0])
        np.testing.assert_array_equal(keep, [False, True, True])

    def test_input_contract(self) -> None:
        """Integer index arrays are ambiguous as boolean masks."""
        x, y = np.eye(2), np.ones(2)
        for mask in (np.ones(2, dtype=int), np.ones(1, dtype=bool)):
            with self.assertRaisesRegex(ValueError, "boolean mask"):
                dynamics.stlsq(x, y, 0.1, mask)
        with self.assertRaises(ValueError):
            dynamics.stlsq(x, y[:, None], 0.1)
        with self.assertRaises(ValueError):
            dynamics.stack(np.array([0, 0]), x, x)


class RoutingTest(unittest.TestCase):
    """Integrate flow rates over intervals, including both endpoint weights."""

    def test_flow_integral(self) -> None:
        """A triangle and a constant excess each carry two flow-hours."""
        q = dynamics.BASE + np.array([[0, 2, 0], [1, 1, 1]])
        np.testing.assert_array_equal(dynamics.flood_volume(q), [7200, 7200])
        parts = dynamics.flood_volume(q[:, :2]) + dynamics.flood_volume(q[:, 1:])
        np.testing.assert_array_equal(parts, dynamics.flood_volume(q))

    def test_volume_ratios_and_offsets(self) -> None:
        """An excess of 1 m³/s over 72 hours adds 259,200 m³."""
        q = np.full((1, 73), dynamics.BASE + 2)
        data = {"test_in": q, "test_out": q - 0.5}
        result = dynamics.water_balance(q + 1, data)
        self.assertEqual(result["volume"]["max"], 1.5)
        self.assertEqual(result["most_water"]["excess_m3"], 259200)
        self.assertEqual(result["most_water"]["excess_m3s"], 1)
        self.assertEqual(result["volume_vs_solver"]["max"], 2)
        self.assertEqual(result["offset_vs_solver_m3s"]["max"], 1.5)

    def test_integer_flood(self) -> None:
        """A whole-number hydrograph still produces fractional discharges."""
        q = np.full((1, 24), int(dynamics.BASE))
        q[:, 2:8] += 50
        out = dynamics.route(q)
        np.testing.assert_array_equal(out, dynamics.route(q.astype(float)))
        self.assertTrue(np.any(out != np.trunc(out)))

    def test_undefined_balance_and_invalid_grids(self) -> None:
        """A zero flood volume has no ratio and the reaches must tile the channel."""
        q = np.full((1, 3), dynamics.BASE)
        with self.assertRaisesRegex(ValueError, "positive"):
            dynamics.water_balance(q, {"test_in": q, "test_out": q})
        with self.assertRaisesRegex(ValueError, "same floods"):
            dynamics.water_balance(q[:, :2], {"test_in": q, "test_out": q})
        with self.assertRaisesRegex(ValueError, "reaches"):
            dynamics.route(q, reach=dynamics.LENGTH / 2.1)
        with self.assertRaises(ValueError):
            dynamics.route(q, sub=1.5)
