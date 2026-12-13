"""Numerical and methodological checks for the traffic mixture experiments."""

import unittest
from unittest import mock

import cee_l07_mixtures_bayes as mixtures
import numpy as np
import pandas as pd


class MixtureTest(unittest.TestCase):
    """Check EM on small problems with known answers and failure modes."""

    def test_single_component(self) -> None:
        """One Gaussian has the empirical mean and population standard deviation."""
        x = np.array([1, 2, 4, 9], dtype=np.uint8)
        mu, sd, pi, history = mixtures.em_gmm_1d(x, np.array([1]), np.array([3]), np.ones(1))
        np.testing.assert_allclose(mu, [x.mean()])
        np.testing.assert_allclose(sd, [x.std()])
        np.testing.assert_allclose(pi, [1])
        self.assertTrue(np.all(np.diff(history) >= 0))

    def test_tail_probabilities(self) -> None:
        """For equal densities the posterior must recover even unequal priors."""
        x, mu = np.array([1e10, -1e10]), np.array([0.0, 0.0])
        pi = np.array([0.25, 0.75])
        r, ll = mixtures.expectation(x, mu, np.ones(2), pi)
        np.testing.assert_allclose(r, [pi, pi])
        self.assertTrue(np.isfinite(ll).all())

    def test_posterior_crossing(self) -> None:
        """Equal priors and scales give a boundary halfway between the means."""
        params = np.array([6, 2]), np.ones(2), np.full(2, 0.5)
        self.assertAlmostEqual(mixtures.posterior_crossing(*params, 0.5), 4)
        for level in (0, 1, np.nan):
            with self.subTest(level=level), self.assertRaises(ValueError):
                mixtures.posterior_crossing(*params, level)

    def test_degenerate_components(self) -> None:
        """An empty component and a variance collapse both invalidate an EM fit."""
        with self.assertRaisesRegex(ValueError, "collapsed"):
            mixtures.em_step(np.ones(3), np.zeros(1), np.ones(1), np.ones(1))
        with self.assertRaisesRegex(ValueError, "no effective"):
            mixtures.em_step(np.arange(3), np.array([1, 1e5]), np.ones(2), np.full(2, 0.5))

    def test_invalid_parameters(self) -> None:
        """Reject invalid shapes, scales, probabilities and silent complex casts."""
        x, mu, sd, pi = np.arange(3), np.zeros(2), np.ones(2), np.full(2, 0.5)
        for args in (
            (x[:, None], mu, sd, pi),
            (x, mu, sd[:1], pi),
            (x, mu, np.zeros(2), pi),
            (x, mu, sd, np.ones(2)),
            (x, mu, sd, np.array([-1, 2])),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                mixtures.em_step(*args)
        with self.assertRaises(TypeError):
            mixtures.em_gmm_1d(x, mu + 1j, sd, pi)
        with self.assertRaises(ValueError):
            mixtures.em_gmm_1d(x, mu, sd, pi, tol=np.inf)
        with self.assertRaises(ValueError):
            mixtures.em_steps(x, mu, sd, pi, -1)

    def test_likelihood_decrease(self) -> None:
        """A negative gain can be smaller than the tolerance without being convergence."""
        params = np.zeros(1), np.ones(1), np.ones(1)
        steps = [(*params, -10.0), (*params, -10.1)]
        with (
            mock.patch.object(mixtures, "em_step", side_effect=steps),
            self.assertRaisesRegex(RuntimeError, "decreased"),
        ):
            mixtures.em_gmm_1d(np.arange(4), *params)

    def test_unfitted_mixture(self) -> None:
        """Access to a fit's weights requires actual convergence."""
        with self.assertRaises(RuntimeError):
            mixtures.fitted_parameters(mixtures.mixture_2d(2, 0))

    def test_bic_selection(self) -> None:
        """Two BICs can round to the same integer before selecting the winner."""
        model = mock.Mock(converged_=True, means_=np.array([[1.0], [5.0]]))
        model.fit.return_value = model
        model.bic.side_effect = [4.4, 4.2]
        with (
            mock.patch.object(mixtures, "KS", (1, 2)),
            mock.patch.object(mixtures, "mixture_2d", return_value=model),
        ):
            result = mixtures.bic_by_k(np.ones((4, 2)), 3)
        self.assertEqual(result["bic"], [4, 4])
        self.assertEqual(result["bic_min_k"], 2)
        self.assertTrue(result["bic_falls_every_k"])

    def test_ambiguous_reading(self) -> None:
        """The worked example needs exactly one observation for each timestamp."""
        frame = pd.DataFrame({"station": [mixtures.GLISAN] * 2, "time": [pd.Timestamp(0)] * 2})
        with self.assertRaises(ValueError):
            mixtures.glisan_readings(frame)
