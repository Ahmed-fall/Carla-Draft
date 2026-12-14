"""Audit metrics (handoff Section 5.2). Phase 0: ADE/FDE and the injection check.

D = ADE or FDE in metres, computed separately for q_p and q_w. Drift is always
measured against the model's own action (a_self / a_orig), never expert ground truth.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Sequence, Tuple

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


# --------------------------------------------------------------------------- Section 5.2 aggregates
DENOMINATOR_FLAG_M = 0.05


@dataclass(frozen=True)
class RatioResult:
    """value = numerator / denominator over the frames present in every input.

    ``flagged`` is set when the median d_CAMBLANK denominator is < 0.05 m (Section 5.2); the raw
    value is kept and the report decides how to show it. A zero denominator gives NaN.
    """

    value: float
    numerator: float
    denominator: float
    n: int
    frames_dropped: int
    flagged: bool

    @property
    def log2(self) -> float:
        return math.log2(self.value) if self.value > 0 and math.isfinite(self.value) else float("nan")

    def as_dict(self, prefix: str) -> Dict[str, Any]:
        return {
            prefix: self.value,
            f"{prefix}_log2": self.log2,
            f"{prefix}_num": self.numerator,
            f"{prefix}_den": self.denominator,
            f"{prefix}_n": self.n,
            f"{prefix}_dropped": self.frames_dropped,
            f"{prefix}_flagged": self.flagged,
        }


def _paired(*per_frame: Mapping[str, float]) -> tuple:
    keys = set(per_frame[0])
    union = set(per_frame[0])
    for d in per_frame[1:]:
        keys &= set(d)
        union |= set(d)
    if not keys:
        raise ValueError("no frame is present in every input")
    order = sorted(keys)
    arrays = [np.array([float(d[k]) for k in order], dtype=np.float64) for d in per_frame]
    for a in arrays:
        if np.isnan(a).any():
            raise ValueError("per-frame distances contain NaN")
    return arrays, len(order), len(union) - len(order)


def _ratio(num: float, den: float, n: int, dropped: int) -> RatioResult:
    value = num / den if den > 0 else float("nan")
    return RatioResult(float(value), float(num), float(den), n, dropped, bool(den < DENOMINATOR_FLAG_M))


def rho_op(d_op: Mapping[str, float], d_para: Mapping[str, float], d_camblank: Mapping[str, float]) -> RatioResult:
    """rho_op = median_x[d_op(x) - d_PARA(x)] / median_x[d_CAMBLANK(x)]  (no clipping)."""
    (op, para, cb), n, dropped = _paired(d_op, d_para, d_camblank)
    return _ratio(np.median(op - para), np.median(cb), n, dropped)


def shortcut_ratio(d_esswap: Mapping[str, float], d_camblank: Mapping[str, float]) -> RatioResult:
    """SR = median d_ESSWAP / median d_CAMBLANK; report ``.log2``."""
    (es, cb), n, dropped = _paired(d_esswap, d_camblank)
    return _ratio(np.median(es), np.median(cb), n, dropped)


def modality_share(d_camblank_held: Mapping[str, float], d_camblank_regen: Mapping[str, float]) -> RatioResult:
    """MS = 1 - median d_CAMBLANK^held / median d_CAMBLANK^regen. numerator/denominator are the medians."""
    (held, regen), n, dropped = _paired(d_camblank_held, d_camblank_regen)
    r = _ratio(np.median(held), np.median(regen), n, dropped)
    return dataclasses.replace(r, value=1.0 - r.value)
