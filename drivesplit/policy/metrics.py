"""Member 3 metrics (plan: budget control error, small-hazard fine recall, waypoint ADE/FDE vs rho).

Definitions (docs/m3/design.md section M):

* Budget control error at target ``rho``: ``|P_bar - rho|`` with ``P_bar`` the mean realised budget
  over the evaluation frames (the plan's quantity, target < 0.03). The per-frame mean absolute
  error ``mean |rho_real - rho|`` is reported next to it.
* Fine recall of a hazard: the share of its projected box area that stays in kept (28 px) regions.
  A hazard is *recalled* when that share is at least ``recall_threshold`` (0.5). Recall = recalled /
  all small hazards; the mean share is reported too.
* Waypoint drift: ADE / FDE of the compressed model's path (``q_p``) and speed waypoints (``q_w``)
  against the dense 512-token model on the same frame (M5's ``metrics.ade_fde``).

Confidence intervals: percentile bootstrap over frames (paired when two methods are compared on the
same frames), 10,000 resamples by default, as the rest of the team (M6's ``paired_bootstrap_ci``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np


@dataclass
class BudgetStats:
    rho: float
    n_frames: int
    mean_realised: float
    budget_error: float  # |P_bar - rho|
    mean_abs_frame_error: float
    p95_abs_frame_error: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def budget_stats(rho_real: Sequence[float], rho: float) -> BudgetStats:
    r = np.asarray(rho_real, dtype=np.float64)
    if r.size == 0:
        raise ValueError("no frames")
    err = np.abs(r - float(rho))
    return BudgetStats(rho=float(rho), n_frames=int(r.size), mean_realised=float(r.mean()),
                       budget_error=float(abs(r.mean() - float(rho))), mean_abs_frame_error=float(err.mean()),
                       p95_abs_frame_error=float(np.quantile(err, 0.95)))


def hazard_fine_share(keep: np.ndarray, table: Dict[str, np.ndarray]) -> np.ndarray:
    """Per hazard: area share inside kept regions. ``keep [n_frames, n_regions]`` bool."""
    keep = np.asarray(keep, dtype=np.float64)
    if table["frame"].size == 0:
        return np.zeros(0)
    return np.einsum("hn,hn->h", table["coverage"], keep[table["frame"]])


def hazard_recall(keep: np.ndarray, table: Dict[str, np.ndarray], threshold: float = 0.5) -> Dict[str, float]:
    share = hazard_fine_share(keep, table)
    if share.size == 0:
        return {"n_hazards": 0, "recall": float("nan"), "mean_fine_share": float("nan")}
    return {"n_hazards": int(share.size), "recall": float((share >= threshold).mean()),
            "mean_fine_share": float(share.mean())}


def per_frame_recall(keep: np.ndarray, table: Dict[str, np.ndarray], n_frames: int,
                     threshold: float = 0.5) -> np.ndarray:
    """Per frame: (recalled hazards, hazards) as ``[n_frames, 2]`` (frames without hazards: 0, 0)."""
    share = hazard_fine_share(keep, table)
    out = np.zeros((n_frames, 2), dtype=np.float64)
    if share.size:
        np.add.at(out[:, 0], table["frame"], (share >= threshold).astype(np.float64))
        np.add.at(out[:, 1], table["frame"], 1.0)
    return out


def _ratio_of_sums(x: np.ndarray) -> float:
    den = x[:, 1].sum()
    return float(x[:, 0].sum() / den) if den > 0 else float("nan")


def bootstrap_ci(per_frame: np.ndarray, stat: Callable[[np.ndarray], float], *, n_resamples: int = 10_000,
                 confidence: float = 0.95, seed: int = 42) -> Dict[str, float]:
    """Percentile CI of ``stat`` over frames (rows of ``per_frame``)."""
    arr = np.asarray(per_frame, dtype=np.float64)
    n = arr.shape[0]
    est = stat(arr)
    if n == 0 or n_resamples <= 0:
        return {"estimate": est, "ci_low": float("nan"), "ci_high": float("nan"), "n": n}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples)
    for i in range(n_resamples):
        vals[i] = stat(arr[rng.integers(0, n, n)])
    a = (1.0 - confidence) / 2.0
    return {"estimate": est, "ci_low": float(np.nanquantile(vals, a)), "ci_high": float(np.nanquantile(vals, 1 - a)),
            "n": n}


def recall_ci(keep: np.ndarray, table: Dict[str, np.ndarray], n_frames: int, *, threshold: float = 0.5,
              n_resamples: int = 10_000, seed: int = 42) -> Dict[str, float]:
    """Hazard recall with a frame-bootstrap CI (hazards stay with their frame)."""
    return bootstrap_ci(per_frame_recall(keep, table, n_frames, threshold), _ratio_of_sums,
                        n_resamples=n_resamples, seed=seed)


def paired_recall_diff_ci(keep_a: np.ndarray, keep_b: np.ndarray, table: Dict[str, np.ndarray], n_frames: int, *,
                          threshold: float = 0.5, n_resamples: int = 10_000, seed: int = 42) -> Dict[str, float]:
    """Recall(A) - Recall(B) on the same frames, paired frame bootstrap."""
    pa = per_frame_recall(keep_a, table, n_frames, threshold)
    pb = per_frame_recall(keep_b, table, n_frames, threshold)
    both = np.concatenate([pa, pb], axis=1)

    def diff(x: np.ndarray) -> float:
        return _ratio_of_sums(x[:, :2]) - _ratio_of_sums(x[:, 2:])

    return bootstrap_ci(both, diff, n_resamples=n_resamples, seed=seed)


def mean_ci(values: Sequence[float], *, n_resamples: int = 10_000, seed: int = 42) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    return bootstrap_ci(arr, lambda x: float(x.mean()) if x.size else float("nan"), n_resamples=n_resamples, seed=seed)


def waypoint_drift(pred: Any, ref: Any) -> Dict[str, float]:
    """ADE / FDE of path and speed waypoints of action ``pred`` against ``ref`` (M5 ``Action``s)."""
    from drivesplit.causal.metrics import ade_fde

    ade_p, fde_p = ade_fde(pred.q_p, ref.q_p)
    ade_w, fde_w = ade_fde(pred.q_w, ref.q_w)
    return {"ade_path": ade_p, "fde_path": fde_p, "ade_speed": ade_w, "fde_speed": fde_w}


def summarise_drift(rows: Sequence[Dict[str, float]], *, n_resamples: int = 10_000, seed: int = 42) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_frames": len(rows)}
    for key in ("ade_path", "fde_path", "ade_speed", "fde_speed"):
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        out[key] = mean_ci(vals, n_resamples=n_resamples, seed=seed) if vals else None
    return out


def check_budget_target(stats: Sequence[BudgetStats], max_error: float = 0.03) -> Dict[str, Any]:
    worst = max(stats, key=lambda s: s.budget_error) if stats else None
    return {"max_error": max_error, "passed": bool(stats) and all(s.budget_error < max_error for s in stats),
            "worst_rho": None if worst is None else worst.rho,
            "worst_error": None if worst is None else worst.budget_error}


def optional_float(x: Optional[float]) -> Optional[float]:
    return None if x is None or not np.isfinite(x) else float(x)
