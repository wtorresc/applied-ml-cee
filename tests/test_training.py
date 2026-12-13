"""Check that training and calibration reject invalid experiments."""

import unittest
from unittest import mock

import cee_l13_stochastic_gradient as sgd
import cee_l26_reinforcement_learning as signals
import numpy as np


class MiniBatchTest(unittest.TestCase):
    """Exercise both orderings with one complete batch per pass."""

    def test_empty_pass(self) -> None:
        """Too few rows for an update must not return an empty checkpoint map."""
        with self.assertRaisesRegex(ValueError, "complete minibatch"):
            sgd.fit(np.ones((1, 2)), np.ones(1), sgd.Run("sgd", 0.1), 1, [1])

    def test_initial_batch(self) -> None:
        """Both orderings use the same gradient when one batch contains every row."""
        a, y = np.ones((sgd.BATCH, 2)), np.ones(sgd.BATCH)
        for order in ("shuffle", "file"):
            run = sgd.Run("sgd", 0.1, order=order)
            w = sgd.fit(a, y, run, 1, [1])
            np.testing.assert_allclose(w[1], -0.1 * sgd.gradient(np.zeros(2), a, y))


class SignalTuningTest(unittest.TestCase):
    """Check fixed-plan selection without running SUMO."""

    def test_invalid_experiment(self) -> None:
        """Reject missing factors or a held-out seed before submitting simulation jobs."""
        with mock.patch.object(signals, "TUNE_START", ()), self.assertRaises(ValueError):
            signals.tune_fixed({}, 1.0)
        with (
            mock.patch.object(signals, "TUNE_HOURS", 1),
            mock.patch.object(signals, "episode_seeds", return_value=[signals.EVAL_SEEDS[0]]),
            self.assertRaisesRegex(ValueError, "disjoint"),
        ):
            signals.tune_fixed({}, 1.0)

    def test_finite_interior_optimum(self) -> None:
        """Keep an interior choice and reject an invalid score in the same sweep."""
        with (
            mock.patch.object(signals, "TUNE_HOURS", 1),
            mock.patch.object(signals, "TUNE_START", (1.0, 1.2, 1.4)),
            mock.patch.object(signals, "webster_plans", return_value={"15 min": []}),
            mock.patch.object(signals, "run_jobs") as jobs,
        ):
            jobs.return_value = [{"delay_s": d} for d in (4, 3, 5)]
            self.assertEqual(signals.tune_fixed({}, 1.0)["factor"], 1.2)
            jobs.return_value[0]["delay_s"] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                signals.tune_fixed({}, 1.0)
