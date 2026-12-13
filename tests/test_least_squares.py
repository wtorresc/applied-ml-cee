"""Exercise grouped tuning and the regression comparisons in Lecture 5."""

import unittest
from unittest import mock

import cee_l05_least_squares as least
import numpy as np
from sklearn.model_selection import GroupKFold

import aml_style


class RegressionTest(unittest.TestCase):
    """Keep each observation aligned with its design and target."""

    def test_fit_and_predict(self) -> None:
        """Reject broadcast targets, imaginary data and incompatible coefficients."""
        x = np.arange(6)[:, None]
        y = 2 + 3 * x[:, 0]
        for fit in (least.fit_least_squares, least.fit_normal_inverse, least.fit_lstsq):
            with self.subTest(solver=fit.__name__):
                np.testing.assert_allclose(least.predict(fit(x, y), x), y)
                with self.assertRaises(ValueError):
                    fit(x, y[:, None])
                with self.assertRaises(TypeError):
                    fit(x * 1j, y)
        with self.assertRaises(ValueError):
            least.fit_least_squares(x.T, y[:1])
        with self.assertRaises(ValueError):
            least.predict(np.ones((2, 1)), x)

    def test_lasso_uses_only_training_designs(self) -> None:
        """Each path must start at its own training fold's zeroing penalty."""
        rng = np.random.default_rng(4)
        groups = np.repeat(np.arange(10), 2)
        x = rng.normal(size=(len(groups), 3))
        y = 2 * x[:, 0] + rng.normal(size=len(groups))
        with mock.patch.object(least, "lasso_path", wraps=least.lasso_path) as path:
            result = least.lasso_cv(x, y, groups)
        folds = GroupKFold(least.CV_FOLDS).split(x, groups=groups)
        for call, (train, _) in zip(path.call_args_list[: least.CV_FOLDS], folds, strict=True):
            features, target = call.args
            expected = (x[train] - x[train].mean(0)) / x[train].std(0)
            np.testing.assert_allclose(features, expected)
            np.testing.assert_allclose(target, y[train] - y[train].mean())
            maximum = np.abs(expected.T @ target).max() / len(train)
            self.assertAlmostEqual(call.kwargs["alphas"][0], maximum)
        features, target = path.call_args.args
        self.assertEqual(len(features), len(x))
        maximum = np.abs(features.T @ target).max() / len(x)
        self.assertAlmostEqual(path.call_args.kwargs["alphas"][0], maximum * result["alpha_rel"])

    def test_invalid_penalties(self) -> None:
        """Do not optimize an undefined path or silently reorder a grid."""
        x = np.arange(10)[:, None]
        with self.assertRaises(ValueError):
            least.lasso_cv(x, np.ones(10), np.arange(10))
        with self.assertRaises(ValueError):
            least.ridge_cv_alpha(x, x[:, 0], np.arange(10), [1, 0.1])

    def test_bootstrap_error_sign(self) -> None:
        """A negative prediction error must survive resampling a whole design."""
        truth = np.array([255, 255], dtype=np.uint8)
        preds = {"raw, ln age": np.zeros_like(truth), "Lecture 2 groups": truth}
        interval = least.design_bootstrap(preds, truth, np.zeros(2))
        self.assertEqual(interval["bias_ci"], [-255, -255])
        self.assertEqual(interval["rmse_gap_ci"], [255, 255])
        with self.assertRaises(ValueError):
            least.design_bootstrap(preds, truth, np.zeros((2, 1)))

    def test_loss_height(self) -> None:
        """The marker height is the actual continuous loss."""
        axis = mock.Mock()
        aml_style.point3d(axis, 1.0, 2.0, 0.125, size=10, zorder=1)
        self.assertEqual(axis.scatter.call_args.kwargs["zs"], 0.125)
