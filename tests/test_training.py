"""Check that training and calibration reject invalid experiments."""

import unittest
from unittest import mock

import cee_l13_stochastic_gradient as sgd
import cee_l26_reinforcement_learning as signals
import numpy as np
import pandas as pd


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

    def test_checkpoints_sharing_an_update(self) -> None:
        """Two pass fractions can map to the same step on a small dataset."""
        a, y = np.ones((2 * sgd.BATCH, 2)), np.ones(2 * sgd.BATCH)
        weights = sgd.fit(a, y, sgd.Run("sgd", 0.1, average=True), 1, [0.4, 0.5, 1])
        np.testing.assert_array_equal(weights[0.4], weights[0.5])
        self.assertFalse(np.shares_memory(weights[0.4], weights[0.5]))
        self.assertTrue(np.all(weights[1] > weights[0.5]))

    def test_impossible_checkpoints(self) -> None:
        """Reject empty passes and checkpoints with no corresponding update."""
        a, y = np.ones((sgd.BATCH, 2)), np.ones(sgd.BATCH)
        for passes, mark in ((0.1, 0.1), (1, 0.1), (1, np.nan), (1, 2)):
            with self.subTest(passes=passes, mark=mark), self.assertRaises(ValueError):
                sgd.fit(a, y, sgd.Run("sgd", 0.1), passes, [mark])

    def test_labels_and_steps(self) -> None:
        """Catch accidental broadcasting, invalid classes and a failed search."""
        a, y = np.ones((sgd.BATCH, 2)), np.ones(sgd.BATCH)
        for bad in (y[:, None], y + 1):
            with self.assertRaisesRegex(ValueError, "binary label"):
                sgd.fit(a, bad, sgd.Run("sgd", 0.1), 1, [1])
        with self.assertRaisesRegex(ValueError, "step size"):
            sgd.fit(a, y, sgd.Run("sgd", np.nan), 1, [1])
        for bad_score in (np.nan, -np.inf):
            with self.assertRaises(ValueError):
                sgd.choose_step({1: 3, 2: bad_score, 3: 4}, "test")
        self.assertEqual(sgd.choose_step({1: 3, 2: 2, 3: np.inf}, "test"), 2)

    def test_torch_comparison_across_passes(self) -> None:
        """Check reshuffling and the skipped tail across three training passes."""
        rng = np.random.default_rng(8)
        a = rng.normal(size=(2 * sgd.BATCH + 7, 3)).astype(np.float32)
        y = rng.integers(2, size=len(a))
        with mock.patch.object(sgd, "TORCH_STEPS", 5):
            for name, error in sgd.check_torch(a, y).items():
                with self.subTest(name=name):
                    self.assertLess(error, 1e-12)


class InspectionIntervalTest(unittest.TestCase):
    """Hold the fitted population and training transformation fixed."""

    def test_scenario_changes_only_test_intervals(self) -> None:
        """A change in test timing cannot alter the scale estimated in training."""
        records = pd.DataFrame({"state": ["17", "17", "17", "01"], "months": [12, 36, 18, 12]})
        train = np.array([True, True, False, False])
        with (
            mock.patch.object(sgd, "NUMERIC", ["months"]),
            mock.patch.object(sgd, "CODED", []),
            mock.patch.object(sgd, "numeric_inputs", side_effect=lambda t, _raw: t[["months"]]),
        ):
            w = np.array([0.0, 1.0])
            self.assertEqual(sgd.fixed_interval_count(records, train, w, 24), 0.5)
            self.assertAlmostEqual(
                sgd.fixed_interval_count(records, train, w, 36), 1 / (1 + np.exp(-1))
            )
        self.assertEqual(records["months"].tolist(), [12, 36, 18, 12])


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
