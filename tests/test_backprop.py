"""Check the network exercise, surrogate design and candidate selection."""

import unittest

import cee_l14_neural_networks as nets
import numpy as np


class BackpropTest(unittest.TestCase):
    """Exercise the same graph twice and check a shared parent's derivative."""

    def test_repeated_pass(self) -> None:
        """For loss x**4 at x=2, the two parent paths contribute 16 each."""
        x = nets.Var(np.array([[2]]))
        product = nets.matmul(x, x)
        loss = nets.mse(product, np.zeros((1, 1)))
        for _ in range(2):
            nets.backward(loss)
            np.testing.assert_array_equal(x.grad, [[32.0]])
            np.testing.assert_array_equal(product.grad, [[8.0]])

    def test_shape_contracts(self) -> None:
        """Broadcasting would change both the objective and its derivative."""
        x = nets.Var(np.ones((2, 1)))
        with self.assertRaises(ValueError):
            nets.add(x, x)
        with self.assertRaises(ValueError):
            nets.mse(x, np.ones(2))
        with self.assertRaises(ValueError):
            nets.matmul(x, nets.Var(np.ones(1)))
        with self.assertRaises(TypeError):
            nets.Var(x.value * 1j)
        with self.assertRaises(ValueError):
            nets.train(np.ones((3, 1)), np.ones((2, 1)), 0, steps=1)


class DecisionTest(unittest.TestCase):
    """Check the experimental design and pressure constraint."""

    def test_published_design_and_anisotropy(self) -> None:
        """Reproduce the simulator coordinates and keep one length scale per valve."""
        x = nets.sobol_design(0, 8)
        unit = (x[0] - nets.LO) / (nets.HI - nets.LO)
        np.testing.assert_allclose(unit, [0.85058547, 0.931366], atol=1e-7)
        model, _, _ = nets._fit_gp((x, x[:, 0] + 0.2 * x[:, 1]))
        self.assertEqual(model.kernel_.k2.length_scale.shape, (2,))

    def test_integer_quantile_rank(self) -> None:
        """A decimal miscoverage level can put the rank exactly on an integer."""
        values = np.arange(1, 50)
        self.assertEqual(nets.conformal_margin(values, 0.42), 29)
        with self.assertRaises(ValueError):
            nets.conformal_margin(values[:, None])
        with self.assertRaises(ValueError):
            nets.conformal_margin(values[:2])

    def test_margin_can_change_the_pick(self) -> None:
        """Minimize leakage only after applying the service constraint."""
        pred = np.array([[1, nets.P_SERVICE], [2, nets.P_SERVICE + 1]])
        cand = np.array([[30, 32], [32, 35]])
        self.assertEqual(nets.choose(pred, cand), (30, 32))
        self.assertEqual(nets.choose(pred, cand, margin=0.1), (32, 35))
        with self.assertRaises(ValueError):
            nets.choose(pred, cand, margin=2)
        pred[1, 0] = np.nan
        with self.assertRaises(ValueError):
            nets.choose(pred, cand)
