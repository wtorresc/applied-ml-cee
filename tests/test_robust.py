"""Check robust fitting and the five-minute pressure alarm."""

import unittest

import cee_l09_robust_estimation as robust
import numpy as np
import pandas as pd


class RobustTest(unittest.TestCase):
    """Test exact fits, degenerate pairs and missed events."""

    def test_zero_residuals(self) -> None:
        """A point on the Huber line has unit weight, including at zero scale."""
        design = np.column_stack([np.ones(5), np.arange(5)])
        with np.errstate(all="raise"):
            weights, steps, scale = robust.huber_irls(design, np.zeros(5))
        np.testing.assert_array_equal(weights, [0, 0])
        self.assertEqual(steps, 1)
        self.assertGreater(scale, 0)

    def test_invalid_regression_inputs(self) -> None:
        """Reject rank deficiency, accidental broadcasting and invalid Huber cutoffs."""
        design = np.column_stack([np.ones(5), np.arange(5)])
        with self.assertRaises(ValueError):
            robust.huber_irls(design, np.ones((5, 1)))
        with self.assertRaises(ValueError):
            robust.huber_irls(design, np.ones(5), t=0)
        with self.assertRaises(ValueError):
            robust.ransac_line(np.ones((5, 2)), np.ones(5), 1, 1, np.random.default_rng(0))

    def test_no_usable_consensus(self) -> None:
        """Sampling only equal predictors must never produce an empty least-squares fit."""
        design = np.column_stack([np.ones(5), [0, 1, 1, 1, 1]])
        with self.assertRaisesRegex(RuntimeError, "consensus"):
            robust.ransac_line(design, np.arange(5), 1, 1, np.random.default_rng(0))

    def test_nominal_trial_count(self) -> None:
        """Check the lecture table and the all-inlier limit."""
        self.assertEqual([robust.trials_needed(e) for e in (0, 0.3, 0.5, 0.7)], [1, 7, 17, 49])
        for eps in (-1, 1, np.nan):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                robust.trials_needed(eps)

    def test_alarm_must_occur_during_the_burst(self) -> None:
        """Neither an all-clear series nor a post-repair alarm counts as a detection."""
        start = pd.Timestamp(robust.BURST_START)
        times = pd.date_range(start - pd.Timedelta(days=7), robust.AFTER_REPAIR, freq="5min")
        on = pd.Series(False, index=times)
        for late in (False, True):
            on.iloc[-1] = late
            with self.assertRaisesRegex(ValueError, "during the burst"):
                robust.alarm_counts(on)
        on.at[start + pd.Timedelta(minutes=5)] = True
        self.assertEqual(robust.alarm_counts(on)["minutes_after"], 5)
