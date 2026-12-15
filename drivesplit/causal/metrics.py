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


def command_influence_share(d_cmdswap: Mapping[str, float], d_camblank: Mapping[str, float],
                            d_esswap: Mapping[str, float]) -> RatioResult:
    """CIS = med d_CMD / (med d_CMD + med d_CAMBLANK + med d_ESSWAP)  (metrics.md C.11).

    The command's share of the action shift among the three inputs the model drives from:
    navigation command, camera, ego speed. In [0, 1]. Flagged like the other ratios when the
    median d_CAMBLANK is < 0.05 m (Section 8).
    """
    (cmd, cb, es), n, dropped = _paired(d_cmdswap, d_camblank, d_esswap)
    m_cmd, m_cb = float(np.median(cmd)), float(np.median(cb))
    r = _ratio(m_cmd, m_cmd + m_cb + float(np.median(es)), n, dropped)
    return dataclasses.replace(r, flagged=bool(m_cb < DENOMINATOR_FLAG_M))


# --------------------------------------------------------------------------- CIs (FLAGGED)
# FLAGGED (handoff Section 5.2): M6's paired_bootstrap_ci only covers the mean of paired
# differences; rho_op, SR and MS are ratios of medians. This is M5's own bootstrap: resample
# frames with replacement (the same frames for every input, so pairing is kept), recompute the
# whole ratio, take percentile bounds. Swap for M6's version if they add one (metrics.md C.10).
BOOTSTRAP_METHOD = "M5 frame bootstrap, percentile (flagged: not M6's paired_bootstrap_ci)"
_BOOT_CHUNK = 500


def _k_rho(op, para, cb):
    return np.median(op - para, axis=1), np.median(cb, axis=1), False


def _k_sr(es, cb):
    return np.median(es, axis=1), np.median(cb, axis=1), False


def _k_ms(held, regen):
    return np.median(held, axis=1), np.median(regen, axis=1), True


def _k_cis(cmd, cb, es):
    m = np.median(cmd, axis=1)
    return m, m + np.median(cb, axis=1) + np.median(es, axis=1), False


_KERNELS = {"rho_op": _k_rho, "shortcut_ratio": _k_sr, "modality_share": _k_ms,
            "command_influence_share": _k_cis}


@dataclass(frozen=True)
class BootstrapCI:
    point: float
    low: float
    high: float
    n: int
    n_resamples: int
    n_invalid: int  # resamples whose denominator was 0 (dropped)
    confidence: float
    method: str = BOOTSTRAP_METHOD

    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def bootstrap_distribution(metric, *per_frame: Mapping[str, float], n_resamples: int = 10_000,
                           seed: int = 42) -> np.ndarray:
    """Resampled values of ``metric`` (rho_op, shortcut_ratio or modality_share); NaN = zero denominator."""
    name = getattr(metric, "__name__", "")
    if name not in _KERNELS:
        raise ValueError(f"no bootstrap kernel for {metric!r}")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    arrays, n, _ = _paired(*per_frame)
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, _BOOT_CHUNK):
        k = min(_BOOT_CHUNK, n_resamples - start)
        idx = rng.integers(0, n, size=(k, n))
        num, den, one_minus = _KERNELS[name](*(a[idx] for a in arrays))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        out[start:start + k] = 1.0 - r if one_minus else r
    return out


def _ci(metric, *per_frame, n_resamples, confidence, seed) -> BootstrapCI:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    point = metric(*per_frame)
    dist = bootstrap_distribution(metric, *per_frame, n_resamples=n_resamples, seed=seed)
    valid = dist[np.isfinite(dist)]
    alpha = 1.0 - confidence
    if valid.size:
        low, high = (float(np.quantile(valid, q)) for q in (alpha / 2, 1 - alpha / 2))
    else:
        low = high = float("nan")
    return BootstrapCI(point.value, low, high, point.n, n_resamples, int(dist.size - valid.size), confidence)


def rho_op_ci(d_op, d_para, d_camblank, *, n_resamples: int = 10_000, confidence: float = 0.95,
              seed: int = 42) -> BootstrapCI:
    return _ci(rho_op, d_op, d_para, d_camblank, n_resamples=n_resamples, confidence=confidence, seed=seed)


def shortcut_ratio_ci(d_esswap, d_camblank, *, n_resamples: int = 10_000, confidence: float = 0.95,
                      seed: int = 42) -> BootstrapCI:
    return _ci(shortcut_ratio, d_esswap, d_camblank, n_resamples=n_resamples, confidence=confidence, seed=seed)


def modality_share_ci(d_camblank_held, d_camblank_regen, *, n_resamples: int = 10_000,
                      confidence: float = 0.95, seed: int = 42) -> BootstrapCI:
    return _ci(modality_share, d_camblank_held, d_camblank_regen, n_resamples=n_resamples,
               confidence=confidence, seed=seed)


def command_influence_share_ci(d_cmdswap, d_camblank, d_esswap, *, n_resamples: int = 10_000,
                               confidence: float = 0.95, seed: int = 42) -> BootstrapCI:
    return _ci(command_influence_share, d_cmdswap, d_camblank, d_esswap, n_resamples=n_resamples,
               confidence=confidence, seed=seed)
