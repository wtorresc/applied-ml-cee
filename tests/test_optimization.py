"""Check how the valve optimization handles the limits of a pressure scan."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import cee_l12_gaussian_processes as gp
import numpy as np
import pandas as pd

import ltown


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


class HydraulicsTest(unittest.TestCase):
    """Verify time alignment before computing flow or pressure summaries."""

    def setUp(self) -> None:
        """Use one five-minute interval including both endpoints."""
        self.table = pd.DataFrame({"n1": [10.0, 20.0]}, index=[0, ltown.STEP_S])
        self.node = dict.fromkeys(("pressure", "head", "demand"), self.table)
        self.link = dict.fromkeys(("status", "flowrate"), self.table)

    def test_complete_report(self) -> None:
        """Valid reports preserve the simulator's data and precision."""
        result = ltown.checked_hydraulics(self.node, self.link, ltown.STEP_S)
        self.assertIs(result.node["pressure"], self.table)

    def test_missing_or_shifted_reports(self) -> None:
        """A complete node table cannot compensate for a gap in link reports."""
        with self.assertRaisesRegex(RuntimeError, "omitted"):
            ltown.checked_hydraulics(self.node, None, ltown.STEP_S)
        for table in (self.table.iloc[:1], self.table.set_axis([0, 301])):
            with self.subTest(table=table), self.assertRaisesRegex(RuntimeError, "flowrate"):
                ltown.checked_hydraulics(self.node, self.link | {"flowrate": table}, ltown.STEP_S)

    def test_bad_pressure_does_not_disappear_in_minimum(self) -> None:
        """Reject NaNs before pandas can skip them when finding the minimum."""
        self.node["pressure"] = self.table.replace(10.0, math.nan)
        with self.assertRaisesRegex(RuntimeError, "pressure"):
            ltown.checked_hydraulics(self.node, self.link, ltown.STEP_S)

    def test_nonfinite_key(self) -> None:
        """Invalid settings never enter the cache."""
        with self.assertRaisesRegex(ValueError, "finite"):
            ltown.key(40, math.inf)


class SurrogateTest(unittest.TestCase):
    """Check the GP independently of the hydraulic solver."""

    def setUp(self) -> None:
        """Prepare a two-observation example with a single predictor."""
        self.x = np.array([[0], [1]], dtype=np.uint8)
        self.y = np.array([1.0, 2.0])

    def test_design_and_covariance(self) -> None:
        """Preserve the published design and subtract coordinates without wrapping."""
        self.assertEqual(gp.initial_design(0)[0], (48.5, 58.1))
        x = np.column_stack((self.x, 1 - self.x))
        scales = np.array([1.0, 3.0])
        ref = ltown.gp_kernel(scales, 2.0, fixed=True)
        self.assertEqual(ref.n_dims, 0)
        np.testing.assert_allclose(gp.matern52(x, x, scales, 2.0), ref(x.astype(float)))

    def test_failed_restarts(self) -> None:
        """Only a finite, converged optimum can supply the covariance parameters."""
        failed = SimpleNamespace(success=False, fun=-1, x=np.zeros(2))
        invalid = SimpleNamespace(success=True, fun=math.nan, x=np.zeros(2))
        valid = SimpleNamespace(success=True, fun=1.0, x=np.log([2.0, 3.0]))
        with mock.patch.object(gp, "minimize", side_effect=[failed, invalid, valid]):
            fit = gp.fit_gp(self.x, self.y)
            np.testing.assert_allclose(fit.ell, [2.0])
        with (
            mock.patch.object(gp, "minimize", return_value=failed),
            self.assertRaises(RuntimeError),
        ):
            gp.fit_gp(self.x, self.y)

    def test_deterministic_predictions(self) -> None:
        """At zero uncertainty equality is feasible and has zero improvement."""
        pressures = np.array([9.0, 10.0, 11.0])
        s = np.zeros(3)
        model = mock.Mock()
        model.predict.return_value = (pressures, s)
        np.testing.assert_array_equal(gp.probability_feasible(model, self.x, 10), [0, 1, 1])
        np.testing.assert_array_equal(gp.expected_improvement(pressures, s, 10), [1, 0, 0])

    def test_invalid_shapes_and_spread(self) -> None:
        """Stop broadcasting a column against a vector."""
        with self.assertRaises(ValueError):
            gp.fit_gp(self.x, self.y[:, None])
        for sd in (self.y[:, None], -self.y):
            with self.assertRaises(ValueError):
                gp.expected_improvement(self.y, sd, 1)
