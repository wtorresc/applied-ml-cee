"""Small numerical and experimental checks that need no course datasets."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cee_l06_linear_classifiers as classifier
import cee_l11_conformal_shift as river
import cee_l20_time_series as series
import cee_l28_ai_infrastructure as energy
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import aml_style
import camels
import common
import probes


class ForecastTest(unittest.TestCase):
    """Forecasts may only use labels available before issue time."""

    def test_invalid_calendar(self) -> None:
        """Reject missing, reversed and duplicated labels before restoring daily spacing."""
        for index in (
            pd.RangeIndex(2),
            pd.to_datetime(["2001-01-01", None]),
            pd.to_datetime(["2001-01-02", "2001-01-01"]),
            pd.to_datetime(["2001-01-01", "2001-01-01"]),
        ):
            with self.subTest(index=index), self.assertRaises(ValueError):
                river.design(pd.Series([2.0, 3.0], index=index))

    def test_split_boundaries(self) -> None:
        """Missing rows must not change the gap measured in calendar days."""
        days = pd.date_range("1950-01-01", "1980-02-01")
        flow = pd.Series(np.linspace(1, 10, len(days)), index=days)
        flow.loc["1969-11-01"] = np.nan
        forecast = river.setup(flow)
        sparse = flow.dropna()
        pd.testing.assert_frame_equal(river.setup(sparse).d, forecast.d)
        train = river.period(forecast.d, river.FIT)
        cal = river.period(forecast.d, river.CAL)
        lag = pd.Timedelta(days=river.H)
        self.assertEqual(train.index[-1] + lag, pd.Timestamp("1969-12-31"))
        self.assertLess(train.index[-1] + lag, cal.index[0])
        self.assertEqual(cal.index[-1] + lag, pd.Timestamp("1979-12-31"))
        # Perturb the first week of deployment. Neither fitted component moves.
        flow.loc["1980-01-01":"1980-01-07"] *= 1000
        updated = river.setup(flow)
        np.testing.assert_array_equal(forecast.w, updated.w)
        np.testing.assert_array_equal(forecast.s_cal, updated.s_cal)

    def test_finite_sample_rank(self) -> None:
        """The ninth of nine is the 90% cutoff and eight scores are too few."""
        scores = np.arange(9)[::-1]
        self.assertEqual(river.conformal_quantile(scores), 8)
        self.assertEqual(river.conformal_quantile(scores, 0.7), 2)
        self.assertEqual(river.conformal_quantile(scores[:8]), np.inf)
        self.assertEqual(river.conformal_quantile(scores, 1), -np.inf)

    def test_feedback_is_delayed(self) -> None:
        """A miss cannot affect any of the next six intervals."""
        dates = pd.date_range("1980-01-01", periods=river.H + 1)
        scores = np.full(len(dates), 902)
        scores[0] = 999
        covered = river.adaptive(scores, dates, np.arange(1000))
        self.assertFalse(covered.iloc[: river.H].any())
        self.assertTrue(covered.iloc[river.H])


class MetricTest(unittest.TestCase):
    """Protect scores from accidental array broadcasting and truncation."""

    def test_integer_rmse(self) -> None:
        """Subtract and square only after promotion."""
        for dtype in (np.uint8, np.int16, np.float16):
            self.assertEqual(common.rmse(np.array([0], dtype), np.array([255], dtype)), 255)
        with self.assertRaises(ValueError):
            common.rmse(np.array([2**53 + 1]), np.array([2**53]))

    def test_invalid_rmse(self) -> None:
        """Reject undefined scores and unintentional broadcasting."""
        with self.assertRaises(ValueError):
            common.rmse(np.ones((3, 1)), np.ones(3))
        for array in (np.array([]), np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                common.rmse(array, array)
        with self.assertRaises(TypeError):
            common.rmse(np.array([1j]), np.array([1.0]))

    def test_nse(self) -> None:
        """Use paired days only, with a nonzero observed variance."""
        obs = np.array([1, 2, np.nan, 3])
        self.assertEqual(camels.nse(obs, obs), 1)
        self.assertEqual(camels.nse(obs, np.full(4, 2)), 0)
        with self.assertRaises(ValueError):
            camels.nse(np.ones(4), obs)

    def test_recall_rank(self) -> None:
        """Round decimal targets up exactly and include ties at the cutoff."""
        p = np.linspace(0, 1, 100)
        y = np.ones(100)
        self.assertEqual(probes.threshold_for(p, y, 0.07), p[-7])
        self.assertEqual(probes.threshold_for(p, y, 0.070000000001), p[-8])
        self.assertEqual(probes.threshold_for(np.array([0.4, 0.4, 0.8]), y[:3], 0.5), 0.4)

    def test_invalid_probe_inputs(self) -> None:
        """Reject overlapping splits and invalid target populations."""
        mask = np.array([True, False])
        with self.assertRaisesRegex(ValueError, "overlap"):
            probes.fit_probe(np.ones((2, 1)), np.array([0, 1]), mask, mask)
        for labels in ([0, 0], [1, 2], [1]):
            with self.assertRaises(ValueError):
                probes.threshold_for(np.array([0.1, 0.2]), np.array(labels))
        with self.assertRaises(ValueError):
            probes.threshold_for(np.array([0.5]), np.ones(1), 0)


class LedgerTest(unittest.TestCase):
    """Distinguish the recorded experiment from the checkout that reads it."""

    def test_run_windows_survive_copy(self) -> None:
        """Two runs half an hour apart share the board for 30 minutes."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lectures = {"a": ("first", "busy"), "b": ("second", "busy")}
            for stem, end in (("first", 7200), ("second", 9000)):
                (root / stem).mkdir()
                record = {"minutes": 60, "run_end_unix_seconds": end}
                (root / stem / "numbers.json").write_text(json.dumps(record))
            with mock.patch.multiple(energy, FIG_DIR=root, GPU_LECTURES=lectures):
                runs = energy.gpu_runs()
        board = {"training_w": 400, "inference_w": 100, "limit_w": 450}
        ledger = energy.gpu_ledger(runs, board)
        self.assertEqual(ledger["overlap_minutes"], 30)
        self.assertAlmostEqual(ledger["kwh"], 0.625)
        self.assertAlmostEqual(ledger["kwh_sum"], 0.8)

    def test_no_file_time_fallback(self) -> None:
        """A legacy record cannot silently acquire a fictitious end time."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "numbers.json").write_text('{"minutes": 10}')
            with (
                mock.patch.multiple(energy, FIG_DIR=root, GPU_LECTURES={"a": (".", "busy")}),
                self.assertRaisesRegex(ValueError, "run_end_unix_seconds"),
            ):
                energy.gpu_runs()


class WindowTest(unittest.TestCase):
    """Check the dates used to build training inputs and test labels."""

    def test_water_year_boundary(self) -> None:
        """A valid calendar grouping can still expose held-out targets."""
        dates = np.arange("2000-09-28", "2000-10-04", dtype="datetime64[D]")
        years = series.water_year(dates)
        early = series.issued(np.flatnonzero(years == 2000))
        late = series.issued(np.flatnonzero(years == 2001))
        self.assertEqual(series.flow_overlap(early, late, 2), 0)
        self.assertEqual(series.flow_overlap(late, early, 2), 2)

    def test_invalid_history(self) -> None:
        """Negative indices would silently fill early histories with future data."""
        values = np.arange(6, dtype=float)
        days = np.arange(6)
        basin = series.River(values, values, days, days[:2], days[2:4], days[4:])
        with self.assertRaisesRegex(ValueError, "full history"):
            series.window(basin, np.array([0]), 2)
        with self.assertRaisesRegex(ValueError, "next-day"):
            series.window(basin, np.array([5]), 2)
        np.testing.assert_array_equal(series.window(basin, np.array([2]), 2), [[2, 1, 2, 1]])

    def test_window_length(self) -> None:
        """Do not coerce booleans or fractional lengths into integer day counts."""
        for k in (True, 2.5, 0):
            with self.subTest(k=k), self.assertRaises(ValueError):
                series.setting_of({"model": "forest", "target": "change", "k": k})


class ClassifierTest(unittest.TestCase):
    """Check the denominator and cost assumptions in the screening example."""

    def test_no_positives(self) -> None:
        """A sample without any new poor ratings has undefined recall."""
        with self.assertRaisesRegex(ValueError, "at least one"):
            classifier.thresholds(np.array([0.1, 0.2]), np.zeros(2), np.array([5, 6]))

    def test_cost_threshold(self) -> None:
        """The lecture uses a strict inequality and counts only newly poor bridges."""
        p = np.array([1 / 21, 0.06, 0.09])
        rates = classifier.thresholds(p, np.array([1, 1, 0]), np.array([5, 6, 7]))
        point = rates["per_ratio"]["20"]
        self.assertEqual(point["caught"], 1)
        self.assertEqual(point["missed"], 1)
        self.assertEqual(point["caught_pct"], 50.0)
        self.assertEqual(point["flagged_pct"], 66.7)


class PlotTest(unittest.TestCase):
    """Check the 3D box shared by lecture diagrams."""

    def test_fractional_zoom(self) -> None:
        """Leave room for labels without changing the relative lengths of the axes."""
        ax = Figure().add_subplot(projection="3d")
        aml_style.style3d(ax)
        original = ax.get_box_aspect().copy()
        aml_style.box3d(ax)
        np.testing.assert_allclose(ax.get_box_aspect(), 0.85 * original)
        with self.assertRaises(ValueError):
            aml_style.box3d(ax, zoom=float("nan"))
