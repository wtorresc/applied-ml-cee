"""Exercise sensor masking, evaluation and simulation state without the town files."""

import unittest
from types import SimpleNamespace
from unittest import mock

import cee_l21_graph_networks as graph
import numpy as np
import pandas as pd
import torch


def example_graph() -> graph.Graph:
    """Return a path with sensors at both ends and a separate one-sensor zone."""
    edges = np.zeros((4, graph.EDGE_F), dtype=np.float32)
    edges[:, 1] = 1
    return graph.Graph(
        nodes=["a", "b", "c", "d"],
        kind=np.zeros(4, dtype=int),
        elev=np.zeros(4),
        sensors=np.array([0, 2, 3]),
        src=np.array([0, 1, 1, 2]),
        dst=np.array([1, 0, 2, 1]),
        edge=edges,
        prv={},
        link_of=["ab", "ab", "bc", "bc"],
        hops=np.array([0, 1, 0, 0]),
        xy=np.zeros((4, 2)),
        area=np.array([0, 0, 0, 1]),
    )


class SensorTest(unittest.TestCase):
    """Check coverage on a graph with both a tie and an isolated zone."""

    def setUp(self) -> None:
        """Only the hidden node has missing head measurements."""
        self.g = example_graph()
        self.snaps = graph.Snapshots(
            np.array([[30, np.nan, 40, 35], [31, np.nan, 41, 36]], dtype=np.float32),
            np.ones((2, 2), dtype=np.float32),
            np.arange(2),
        )
        self.obs = graph.observe(self.g, 2, None)
        self.scale = graph.Scale(35, 5)
        self.zones = graph.zones(self.g)

    def test_nearest_tie_and_disconnected_zone(self) -> None:
        """A hidden NaN cannot contaminate a mean of observed heads."""
        self.obs[:, 3] = False
        pred = graph.nearest_predict(self.g, self.zones, self.snaps, self.obs)
        np.testing.assert_array_equal(pred[:, 1], [35, 36])
        self.assertTrue(np.isnan(pred[:, 3]).all())
        self.obs[0, 0] = False
        with self.assertRaises(ValueError):
            graph.nearest_predict(self.g, self.zones, self.snaps, self.obs)

    def test_missing_estimate_is_reported(self) -> None:
        """Count the isolated sensor and keep both errors from the connected path."""
        report = graph.leave_one_out(self.g, self.scale, self.snaps, {}, self.zones)
        nearest = report["nearest in zone"]
        self.assertEqual(nearest["per_sensor"], [10, 10, None])
        self.assertEqual(nearest["no_estimate"], 1)
        self.assertEqual(nearest["rmse"], 10)

    def test_failed_model_is_not_dropped(self) -> None:
        """A failed prediction is different from a structurally missing neighbor."""
        pred = self.snaps.heads.copy()
        pred[0, 0] = np.nan
        models = {"test": torch.nn.Identity()}
        with mock.patch.object(graph, "predict", return_value=pred), self.assertRaises(ValueError):
            graph.leave_one_out(self.g, self.scale, self.snaps, models, self.zones)
        with self.assertRaises(ValueError):
            graph.leave_one_out(self.g, self.scale, self.snaps, {}, self.zones, alone=pred[:1])

    def test_no_flags(self) -> None:
        """Recall can be zero while the precision denominator is empty."""
        truth = np.array([[0, 20, 0, 0], [0, 30, 0, 0]], dtype=np.uint8)
        pred = np.full_like(truth, 30)
        scores = graph.scores(self.g, pred, truth, self.obs)
        self.assertEqual(scores["flags"], 0)
        self.assertIsNone(scores["low_precision"])
        self.assertEqual(scores["low_recall"], 0)
        self.assertEqual(scores["low_share"], 0.5)
        self.assertAlmostEqual(scores["rmse"], np.sqrt(50))
        self.assertIsNone(graph.scores(self.g, pred, pred, self.obs)["low_recall"])

    def test_mask_alignment(self) -> None:
        """Neither integer indices nor a single broadcast row represent a batch mask."""
        for mask in (self.obs.astype(int), self.obs[:1]):
            with self.assertRaises(ValueError):
                graph.scores(self.g, self.snaps.heads, self.snaps.heads, mask)
            with self.assertRaises(ValueError):
                graph.predict(torch.nn.Identity(), self.g, self.scale, self.snaps, mask)
        self.snaps.heads[1, 0] = np.nan
        with self.assertRaises(ValueError):
            graph.predict(torch.nn.Identity(), self.g, self.scale, self.snaps, self.obs)

    def test_timestamp_alignment(self) -> None:
        """A shifted level series must fail before it is joined to pressure readings."""
        times = pd.date_range("2019-01-01", periods=288, freq="5min")
        pressures = pd.DataFrame(1.0, index=times, columns=["a", "c", "d"])
        levels = pd.DataFrame(2.0, index=times.shift(1), columns=["T1"])
        with (
            mock.patch.object(graph, "require"),
            mock.patch.object(pd, "read_csv", side_effect=[pressures, levels]),
            self.assertRaisesRegex(ValueError, "timestamps"),
        ):
            graph.scada(self.g, 2019, 1, 12)

    def test_closed_pipe_has_two_directions(self) -> None:
        """A closure removes the pipe exactly once in each direction."""
        cut = self.g.without("ab")
        self.assertEqual(cut.link_of, ["bc", "bc"])
        self.assertEqual(len(self.g.link_of), 4)
        with self.assertRaises(ValueError):
            self.g.without("missing")
        self.g.dst[0] = 3
        with self.assertRaises(ValueError):
            self.g.without("ab")

    def test_learning_rates_share_initial_weights(self) -> None:
        """Changing the rate must not also change initialization."""
        starts = []

        def fake_train(
            model: torch.nn.Linear, *_args: object, lr: float, **_kwargs: object
        ) -> dict[str, float]:
            starts.append(model.weight.detach().clone())
            return {
                "val_rmse": abs(lr - 1e-3),
                "epochs": 2,
                "best_epoch": 1,
                "seconds": 1,
                "lr": lr,
            }

        args = (lambda: torch.nn.Linear(2, 2), self.g, self.scale, self.snaps, self.snaps)
        with (
            torch.random.fork_rng(devices=[]),
            mock.patch.object(graph, "train", side_effect=fake_train),
            mock.patch.object(graph, "log"),
        ):
            _, record = graph.fit_best(*args, seed=42, rates=graph.LRS)
            with self.assertRaises(ValueError):
                graph.fit_best(*args, seed=42, rates=())
        self.assertEqual(record["lr"], 1e-3)
        self.assertEqual(len(starts), 3)
        for weights in starts[1:]:
            torch.testing.assert_close(weights, starts[0], rtol=0, atol=0)


class WorkerTest(unittest.TestCase):
    """Check cleanup when the hydraulic solver refuses a scenario."""

    def test_solver_failure_restores_worker(self) -> None:
        """A failed day must leave the next day's model unchanged."""
        demand = SimpleNamespace(base_value=0.25)
        pipe = SimpleNamespace(initial_status=graph.wntr.network.LinkStatus.Closed)
        town = mock.Mock()
        town.wn.junction_name_list = ["a"]
        town.wn.options.time.pattern_start = 100
        town.wn.get_link.return_value = pipe
        town.wn.get_node.return_value.demand_timeseries_list = [demand]
        town._simulate.side_effect = RuntimeError("solver failed")
        scenario = graph.Scenario(2, 35, 40, 1.5, 1, closed="ab")
        with (
            mock.patch.object(graph.ltown, "worker", return_value=town),
            self.assertRaisesRegex(RuntimeError, "solver failed"),
        ):
            graph.simulate(scenario)
        self.assertEqual(pipe.initial_status, graph.wntr.network.LinkStatus.Closed)
        self.assertEqual(demand.base_value, 0.25)
        self.assertEqual(town.wn.options.time.pattern_start, 100)
