"""Check sequence alignment and model selection on a synthetic stream gauge."""

import unittest
from unittest import mock

import cee_l20_time_series as series
import numpy as np
import torch


class SequenceTest(unittest.TestCase):
    """The input window must end exactly one day before the forecast target."""

    def setUp(self) -> None:
        """Make each day's index its value so a misplaced lag is visible."""
        x = torch.arange(260, dtype=torch.float32)[None, :]
        self.data = series.Basins(
            x=x[:, :, None],
            y=x,
            scale=np.ones(1),
            flow=x.numpy(),
            weather_sd=np.ones(1),
            unknown=np.zeros((1, 261), int),
            task=series.FORECAST,
            gauges=("gauge",),
        )

    def test_unsigned_targets_and_missing_history(self) -> None:
        """The first forecast needs a complete sequence, with no wraparound at zero."""
        days = np.array([0, 1, 2, 3, 4, 255], dtype=np.uint8)
        pairs = series.samples(self.data, days, 3)
        x, y = series.gather(self.data, pairs, 3)
        np.testing.assert_array_equal(x[:, :, 0], [[0, 1, 2], [1, 2, 3], [252, 253, 254]])
        np.testing.assert_array_equal(y, [3, 4, 255])
        self.data.unknown[0, 2:] = 1
        np.testing.assert_array_equal(series.samples(self.data, days, 3), [[0, 254]])

    def test_invalid_target_days(self) -> None:
        """Duplicates could overwrite the first prediction for the same target."""
        for days in ([-1], [260], [9, 9]):
            with self.subTest(days=days), self.assertRaises(ValueError):
                series.samples(self.data, np.array(days), 3)
        with self.assertRaises(TypeError):
            series.samples(self.data, np.array([8.5]), 3)
        with self.assertRaises(ValueError):
            series.samples(self.data, np.array([8]), 0)

    def test_no_training_steps(self) -> None:
        """Fail before optimization if no window fits or the periods overlap."""
        for days in (([0, 1], [4, 5], [6, 7]), ([2, 3], [3, 4], [5, 6])):
            with self.subTest(days=days), self.assertRaises(ValueError):
                series.train(self.data, "lstm", 0, 0.01, days=tuple(map(np.array, days)), seq=3)

    def test_training_dates_in_cache_key(self) -> None:
        """Equal length and first training date do not identify a training set."""
        with (
            mock.patch.dict(series._RUNS, clear=True),
            mock.patch.object(series, "log"),
            mock.patch.object(series, "train") as train,
        ):
            train.return_value = mock.Mock(val_nse=0.5, seconds=0.1, best_step=1, steps=2)
            for days in ([4, 5], [4, 7], [4, 5]):
                series.run(self.data, "lstm", 0, 0.01, cam=mock.Mock(), train_days=np.array(days))
            self.assertEqual(train.call_count, 2)

    def test_scratch_lstm_matches_pytorch(self) -> None:
        """Compare the whole hidden sequence and last cell state in double precision."""
        model = torch.nn.LSTM(1, 3).double()
        x = torch.arange(8, dtype=torch.float64)[:, None]
        h, c = series.lstm_scratch(x, model)
        expected, (_, cell) = model(x)
        torch.testing.assert_close(h, expected)
        torch.testing.assert_close(c[-1], cell[0])

    def test_chronos_rejects_missing_forecasts(self) -> None:
        """A failed forecast must not silently shrink the set of days scored."""
        days = np.arange(10)
        r = series.River(days, days, days, days[:4], days[4:6], days[6:])
        pipe = mock.Mock()
        pipe.predict_quantiles.return_value = ([torch.full((1, 1, 1), np.nan)], None)
        with self.assertRaisesRegex(ValueError, "finite forecast"):
            series.chronos_forecast(pipe, r, days[5:6], 2, rain=False)

    def test_invalid_rate_score(self) -> None:
        """NaN cannot win a learning-rate search by appearing first."""
        with self.assertRaisesRegex(ValueError, "validation NSE"):
            series.bracket(lambda _: np.nan)
