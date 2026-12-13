"""Fit rigid motions between 3D point clouds using paired or nearest neighbours."""

from typing import Protocol

import numpy as np

CAPS = (1.0, 0.5, 0.2, 0.1)  # m: ICP's shrinking distance cap
ICP_ITERS = 100  # per cap


class PointIndex(Protocol):
    """The nearest-point query required by the alignment algorithm."""

    def query(
        self, x: np.ndarray, *, distance_upper_bound: float, workers: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return each source point's nearest distance and target index."""
        ...


def kabsch(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and shift that best move points ``p`` onto ``q`` (least squares, via SVD).

    Args:
        p: Points (n, 3).
        q: Their partners (n, 3).

    Returns:
        R (3, 3) and t (3,) minimising sum |R p_i + t - q_i|^2, with det R = +1.
    """
    if p.ndim != 2 or p.shape != q.shape or p.shape[1] != 3 or len(p) < 3:
        raise ValueError("registration needs at least three pairs of 3D points")
    pc, qc = p.mean(0), q.mean(0)
    h = (p - pc).T @ (q - qc)  # (3, 3) cross-covariance
    u, singular, vt = np.linalg.svd(h)
    # A plane fixes the rotation. A line leaves rotation about its axis free.
    if singular[1] <= 3 * np.finfo(singular.dtype).eps * singular[0]:
        raise ValueError("registration needs noncollinear matches")
    d = np.sign(np.linalg.det(vt.T @ u.T))  # -1 would be a reflection: flip the last axis
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, qc - r @ pc


def icp(
    src: np.ndarray,
    tree: PointIndex,
    tgt: np.ndarray,
    r: np.ndarray,
    t: np.ndarray,
    *,
    caps: tuple[float, ...] = CAPS,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Iterative closest point (Besl & McKay, 1992), with a shrinking distance cap.

    Pair each moved point with its nearest target point within the cap, solve for the motion
    (Kabsch), and repeat until the motion stops changing; then the next, smaller cap.

    Returns:
        R, t (the motion from the start), and per cap: iterations, share of points paired,
        median paired distance.
    """
    if ICP_ITERS < 1 or not caps or any(not cap > 0 for cap in caps):
        raise ValueError("registration needs positive caps and an iteration budget")
    hist = []
    for cap in caps:
        it = 0
        while True:
            it += 1
            moved = src @ r.T + t
            dist, idx = tree.query(moved, distance_upper_bound=cap, workers=-1)
            ok = np.isfinite(dist)
            dr, dt = kabsch(moved[ok], tgt[idx[ok]])
            r, t = dr @ r, dr @ t + dt
            angle = np.arccos(np.clip((np.trace(dr) - 1) / 2, -1, 1))
            if it >= ICP_ITERS or (np.linalg.norm(dt) < 1e-6 and angle < 1e-7):
                break
        hist.append(
            {
                "cap": cap,
                "iterations": it,
                "paired": float(ok.mean()),
                "median": float(np.median(dist[ok])),
            }
        )
    return r, t, hist
