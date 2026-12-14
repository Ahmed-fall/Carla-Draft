"""Audit metrics (handoff Section 5.2). Phase 0: ADE/FDE and the injection check.

D = ADE or FDE in metres, computed separately for q_p and q_w. Drift is always
measured against the model's own action (a_self / a_orig), never expert ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from drivesplit.causal.types import Action, to_numpy_points

INJECTION_THRESHOLD_M = 1e-3


def ade_fde(pred: Any, ref: Any) -> Tuple[float, float]:
    """Average and final Euclidean displacement (m) between two [N, 2] point sequences."""
    p = to_numpy_points(pred)
    r = to_numpy_points(ref)
    if p.ndim != 2 or p.shape[-1] != 2 or r.ndim != 2 or r.shape[-1] != 2:
        raise ValueError(f"Expected [N, 2] point arrays, got {p.shape} and {r.shape}")
    if p.shape != r.shape:
        raise ValueError(f"Length mismatch: {p.shape} vs {r.shape}")
    if p.shape[0] == 0:
        raise ValueError("Empty trajectories")
    if not (np.isfinite(p).all() and np.isfinite(r).all()):
        raise ValueError("Trajectories contain NaN or Inf")
    dists = np.linalg.norm(p - r, axis=-1)
    return float(dists.mean()), float(dists[-1])


def action_drift(a: Action, b: Action) -> Dict[str, float]:
    """ADE/FDE of a vs b, separately for path (q_p) and speed waypoints (q_w)."""
    ade_p, fde_p = ade_fde(a.q_p, b.q_p)
    ade_w, fde_w = ade_fde(a.q_w, b.q_w)
    return {"ade_p": ade_p, "fde_p": fde_p, "ade_w": ade_w, "fde_w": fde_w}


@dataclass(frozen=True)
class InjectionResult:
    """Injection check for one frame.

    A trajectory passes iff both D=ADE and D=FDE are below the threshold (the strictest
    reading of "D(a_reinject, a_orig) < 1e-3 m"); the frame passes iff q_p AND q_w pass.
    """

    drift: Dict[str, float]
    max_abs_m: float
    threshold_m: float = INJECTION_THRESHOLD_M
    passed_p: bool = field(init=False)
    passed_w: bool = field(init=False)
    passed: bool = field(init=False)

    def __post_init__(self) -> None:
        t = self.threshold_m
        p_ok = self.drift["ade_p"] < t and self.drift["fde_p"] < t
        w_ok = self.drift["ade_w"] < t and self.drift["fde_w"] < t
        object.__setattr__(self, "passed_p", bool(p_ok))
        object.__setattr__(self, "passed_w", bool(w_ok))
        object.__setattr__(self, "passed", bool(p_ok and w_ok))


def injection_check(a_orig: Action, a_reinject: Action, threshold_m: float = INJECTION_THRESHOLD_M) -> InjectionResult:
    """Compare the re-injected action against the original one."""
    drift = action_drift(a_reinject, a_orig)
    max_abs = float(
        max(np.abs(a_reinject.q_p - a_orig.q_p).max(), np.abs(a_reinject.q_w - a_orig.q_w).max())
    )
    return InjectionResult(drift=drift, max_abs_m=max_abs, threshold_m=threshold_m)


def injection_pass_rates(results: Sequence[InjectionResult]) -> Dict[str, float]:
    """Fraction of frames passing on q_p, on q_w, and on both (the Phase 0 gate uses `both`)."""
    if len(results) == 0:
        raise ValueError("No injection results")
    n = len(results)
    return {
        "q_p": sum(r.passed_p for r in results) / n,
        "q_w": sum(r.passed_w for r in results) / n,
        "both": sum(r.passed for r in results) / n,
        "n": n,
    }
