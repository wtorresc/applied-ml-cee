"""Check the reference solutions, discrete grids and training in Lecture 23."""

import unittest
from unittest import mock

import cee_l23_physics_informed as physics
import numpy as np
import torch


class ConsolidationTest(unittest.TestCase):
    """Use the drained-top boundary, depth average and characteristic times."""

    def test_initial_condition(self) -> None:
        """The surface is drained immediately and the interior starts undrained."""
        depths = np.array([0, 0.00001, 0.5, 1])
        np.testing.assert_array_equal(physics.series_u(depths, 0), [0, 1, 1, 1])
        self.assertEqual(physics.series_degree(0), 0)
        z, u = physics.fd_consolidation(10, 1, 0)
        np.testing.assert_array_equal(u, physics.series_u(z, 0))

    def test_depth_average_across_time_scales(self) -> None:
        """Resolve the early drainage layer and compare both sides of the switch."""
        z = np.linspace(0, 1, 10001) ** 2
        for time in (1e-8, 0.99999 * physics.EARLY_TIME, physics.EARLY_TIME, 0.25):
            with self.subTest(time=time):
                degree = np.trapezoid(1 - physics.series_u(z, time), x=z)
                self.assertAlmostEqual(degree, float(physics.series_degree(time)), places=7)

    def test_inverse(self) -> None:
        """Round trips include small degrees and a late target outside the usual bracket."""
        for degree in (0, 1e-6, 0.01, 0.5, 0.9, 0.99999999):
            with self.subTest(degree=degree):
                time = physics.time_factor_at(degree)
                self.assertAlmostEqual(float(physics.series_degree(time)), degree, places=12)
        self.assertAlmostEqual(physics.time_factor_at(0.9), 0.848, places=3)
        for invalid in (-1, 1, np.nan):
            with self.assertRaises(ValueError):
                physics.time_factor_at(invalid)

    def test_finite_difference_reference(self) -> None:
        """Compare the solved pressure field and check the grid contract."""
        z, u = physics.fd_consolidation(40, 100, 0.25)
        np.testing.assert_allclose(u, physics.series_u(z, 0.25), atol=2e-4)
        for args in ((0, 10, 1), (10, 0, 1), (10, 10, -1)):
            with self.assertRaises(ValueError):
                physics.fd_consolidation(*args)


class TransportTest(unittest.TestCase):
    """Check the inlet and time coordinates independently of network accuracy."""

    def test_exact_limits_and_solver(self) -> None:
        """The analytical solution is finite at high Pe and agrees at requested times."""
        x = np.linspace(0, 1, 51)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            np.testing.assert_array_equal(physics.ogata_banks(x, 0, 10000), x == 0)
            self.assertAlmostEqual(float(physics.ogata_banks(0, 0.1, 10000)), 1)
        times = np.array([0.05, 0.1, 0.2])
        x, c, _ = physics.fd_transport(10, times)
        np.testing.assert_allclose(c, physics.ogata_banks(x, times[:, None], 10), atol=0.004)

    def test_reject_unrepresentable_times(self) -> None:
        """Never skip a requested field or silently move it to a different time."""
        for times in ([], [0], [0.0011], [0.02, 0.01], [0.01, 0.01], [0.01, 0.01 + 1e-16]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                physics.fd_transport(10, np.array(times))

    def test_first_sampled_hit(self) -> None:
        """A threshold hit is reported at its sample time."""
        times = np.array([0, 1, 2])
        c = np.array([0.1, 0.3, 0.2])
        self.assertEqual(physics.first_crossing(times, c, 0.3), 1)
        self.assertIsNone(physics.first_crossing(times, c, 0.4))
        with self.assertRaises(ValueError):
            physics.first_crossing(times, c[:, None], 0.2)

    def test_parameters_only(self) -> None:
        """A differentiable coordinate should never accumulate optimizer gradients."""
        x = torch.tensor(2.0, requires_grad=True, dtype=torch.float64)
        w = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

        def objective() -> torch.Tensor:
            return (w * x - 3).square()

        with (
            mock.patch.object(physics, "ADAM_STEPS", 2),
            mock.patch.object(physics, "LBFGS_ITERS", 5),
        ):
            final = physics.train([w], objective)
        self.assertLess(final, 1e-12)
        self.assertIsNone(x.grad)
