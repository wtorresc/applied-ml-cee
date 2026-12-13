"""Linear probes on frozen features, with the inspector's recall target (Lectures 15, 17 and 18).

A probe is Lecture 6's logistic regression (L2 penalty, standardized inputs) fitted on frozen
features of a pretrained network; its strength C is chosen on validation by average precision.
The decision threshold is set on validation so that a target share of the cracked tiles is
flagged, and the test set is scored once at that threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

C_GRID: tuple[float, ...] = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0)  # inverse L2 strengths tried
RECALL: float = 0.90  # the inspector's target: flag 9 of every 10 cracked tiles


@dataclass(frozen=True)
class Probe:
    """Logistic regression with an L2 penalty on standardized features (Lecture 6)."""

    scaler: StandardScaler
    model: LogisticRegression
    C: float
    val_ap: float

    def score(self, feats: np.ndarray) -> np.ndarray:
        """Probability of "cracked" for each row of ``feats``."""
        return self.model.predict_proba(self.scaler.transform(feats))[:, 1]

    def logit(self, feats: np.ndarray) -> np.ndarray:
        """Log-odds of "cracked" (exact, where a probability would round to 0 or 1)."""
        return self.model.decision_function(self.scaler.transform(feats))


def fit_probe(feats: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray) -> Probe:
    """Fit on ``train`` for each C in ``C_GRID``; keep the best average precision on ``val``.

    Args:
        feats: Features, one row per tile.
        y: 1 if cracked.
        train: Boolean mask of training rows.
        val: Boolean mask of validation rows.

    Returns:
        The chosen probe.

    Raises:
        ValueError: For overlapping or invalid splits, or a missing class.
    """
    if feats.ndim != 2 or y.shape != (len(feats),):
        raise ValueError("expected one label per feature row")
    if any(mask.shape != y.shape or mask.dtype != np.bool_ for mask in (train, val)):
        raise ValueError("expected one boolean per tile in each mask")
    if (train & val).any():
        raise ValueError("training and validation overlap")
    for mask in (train, val):
        if not np.array_equal(np.unique(y[mask]), [0, 1]):
            raise ValueError("training and validation each need both binary labels")
    scaler = StandardScaler().fit(feats[train])
    zt, zv = scaler.transform(feats[train]), scaler.transform(feats[val])
    best: tuple[float, float, LogisticRegression] | None = None
    for c in C_GRID:
        # l1_ratio=0 is the L2 penalty (scikit-learn 1.8 deprecates penalty="l2")
        m = LogisticRegression(C=c, l1_ratio=0.0, solver="lbfgs", max_iter=5000)
        m.fit(zt, y[train])
        ap = float(average_precision_score(y[val], m.predict_proba(zv)[:, 1]))
        if best is None or ap > best[0]:
            best = (ap, c, m)
    assert best is not None
    return Probe(scaler, best[2], best[1], best[0])


def _check_predictions(p: np.ndarray, y: np.ndarray) -> None:
    """Reject misaligned or invalid data before thresholding or scoring."""
    if p.ndim != 1 or p.shape != y.shape:
        raise ValueError("expected one probability per label")
    if p.dtype.kind not in "iuf" or not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("expected finite probabilities in [0, 1]")
    if y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all() or not (y == 1).any():
        raise ValueError("expected binary labels with at least one positive")


def _is_real_scalar(value: object) -> bool:
    """Only integer and real floating-point scalars can define an operating point."""
    return np.isscalar(value) and np.asarray(value).dtype.kind in "iuf"


def threshold_for(p: np.ndarray, y: np.ndarray, recall: float = RECALL) -> float:
    """Return the highest threshold reaching the requested validation recall.

    Args:
        p: Predicted probabilities, one per tile.
        y: Binary labels, with 1 for cracked tiles.
        recall: Required fraction of positives flagged, in (0, 1].

    Returns:
        Cutoff for the inclusive comparison p >= cutoff. Ties can raise recall.

    Raises:
        ValueError: For invalid inputs or when there are no positive cases.
    """
    _check_predictions(p, y)
    if not _is_real_scalar(recall) or not 0 < recall <= 1:
        raise ValueError("recall must be in (0, 1]")
    positives = np.sort(p[y == 1])
    # A decimal target such as 0.07 times 100 must flag seven, not eight.
    required = math.ceil(Fraction(str(recall)) * len(positives))
    return float(positives[-required])


def scores(p: np.ndarray, y: np.ndarray, t: float) -> dict[str, float]:
    """Compute recall and review share at ``t``, and accuracy at the fixed 0.5 baseline.

    ROC AUC and average precision use the probabilities before thresholding.
    """
    _check_predictions(p, y)
    if not (y == 0).any():
        raise ValueError("ROC AUC requires both classes")
    if not _is_real_scalar(t) or not np.isfinite(t):
        raise ValueError("threshold must be one finite real number")
    flag = p >= t
    return {
        "auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "recall": float(flag[y == 1].mean()),
        "review": float(flag.mean()),
        "acc": float(((p >= 0.5) == y).mean()),
        "prevalence": float(y.mean()),
        "n": int(len(y)),
    }
