"""D4 utilities: SPLIT warm-start calibration/budget math (independently testable).

Scope (Stage 2, D4 only): pure math helpers for cosine-dissimilarity targets,
pseudo-label construction, retained-token fraction measurement, and a
threshold dual-ascent update primitive.

This module intentionally does NOT:
- run training/calibration on real data,
- load datasets/checkpoints,
- modify selection/inference behavior,
- connect tau updates to the Phase A sequential selector,
- implement PPO (Member 3).

Mathematical contract (SPLIT paper, arXiv:2611.05742v1 Sec. 3.3-3.4):
- Cosine dissimilarity: d_{i,k} = (1 - cos(z_i^c, z_{i,k}^f)) / 2, in [0,1]
- Pseudo-label: mtilde_i = 1[max_k d_{i,k} > tau_split]
- Retained fraction: P(x,M)=||T(x,M)||/||T_fine(x)|| (all-fine denominator)
- Batch aggregate: Pbar_t = (1/BL) * sum_b sum_l P(x_b, M_b^(l)) (mean of per-sample fractions)
- Lambda dual ascent (paper): lambda_{t+1} = [lambda_t + eta_lambda*(Pbar_t-rho)]_+
- Tau update (paper text): "updated by dual ascent on the same budget gap Pbar_t-rho".
  The tau helper below implements this direction as a project-specific utility.
  Bounds/init/cadence are NOT decided here.

Provenance notes:
- eta_tau=1e-3 is a project constraint (not a numeric value printed in the paper text above).
- tau range [0,1] is a mathematically natural candidate because d in [0,1], but paper does not
  explicitly state tau bounds. No bounds are imposed by default.
- tau_init is unresolved (requires real calibration on canonical D5 data).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for drivesplit.vision.split_calibration")


def _as_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return v


def _as_positive_finite_eps(name: str, value: Any) -> float:
    # Reject bool explicitly (bool is subclass of int) and all non-numeric types.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return v


def cosine_dissimilarity(
    parent_features: Any,
    child_features: Any,
    *,
    eps: float = 1e-8,
    zero_norm_policy: str = "error",
) -> Any:
    """Compute SPLIT cosine dissimilarity between parent and 4 child features.

    d[i,k] = (1 - cosine_similarity(parent, child_k)) / 2

    Args:
        parent_features: [B, P, D] (or [P, D]) parent embeddings.
        child_features: [B, P, C, D] (or [P, C, D]) child embeddings, C must be 4.
        eps: positive finite epsilon for norm validation. Boolean values are rejected.
        zero_norm_policy: explicit safe policy for zero/near-zero norms.
            "error" (default): raise ValueError when any parent/child vector norm <= eps.
            "zero_similarity": treat undefined cosine similarity as 0.0 (dissimilarity 0.5)
                for affected pairs only; this is explicit and never silent.

    Returns:
        Tensor [B, P, C] (or [P, C] when unbatched) with values in [0, 1] for valid inputs.

    Safety:
        - Rejects non-finite inputs.
        - Rejects incompatible shapes / C != 4.
        - Does not silently propagate NaN/Inf.
        - Preserves gradients (pure torch ops).
        - Zero/near-zero norm test is per-vector (parent or child norm <= eps), not
          product-only, to avoid unstable cosine when one norm is tiny and the other large.
    """
    _require_torch()
    if not isinstance(parent_features, torch.Tensor) or not isinstance(child_features, torch.Tensor):
        raise TypeError("parent_features and child_features must be torch.Tensors")
    eps_v = _as_positive_finite_eps("eps", eps)
    if zero_norm_policy not in {"error", "zero_similarity"}:
        raise ValueError(
            f"zero_norm_policy must be 'error' or 'zero_similarity', got {zero_norm_policy!r}"
        )

    squeezed = False
    p = parent_features
    c = child_features
    if p.ndim == 2:
        p = p.unsqueeze(0)
        squeezed = True
    if c.ndim == 3:
        c = c.unsqueeze(0)
    if p.ndim != 3:
        raise ValueError(f"parent_features must be [B,P,D] or [P,D], got {tuple(parent_features.shape)}")
    if c.ndim != 4:
        raise ValueError(f"child_features must be [B,P,C,D] or [P,C,D], got {tuple(child_features.shape)}")
    b, n, d = p.shape
    b2, n2, cc, d2 = c.shape
    if b2 != b or n2 != n or d2 != d:
        raise ValueError(
            f"child_features shape {tuple(child_features.shape)} incompatible with parent_features {tuple(parent_features.shape)}"
        )
    if cc != 4:
        raise ValueError(f"expected exactly 4 children per parent (C=4), got C={cc}")
    if not torch.isfinite(p).all() or not torch.isfinite(c).all():
        raise ValueError("parent_features/child_features must be finite (no NaN/Inf)")

    # Cosine over feature dimension D.
    p_exp = p.unsqueeze(2)  # [B,P,1,D]
    p_norm = torch.linalg.vector_norm(p_exp, dim=-1)  # [B,P,1]
    c_norm = torch.linalg.vector_norm(c, dim=-1)      # [B,P,C]
    # Per-vector zero/near-zero test (not product-only) for numerical stability.
    zero_mask = (p_norm <= eps_v) | (c_norm <= eps_v)
    if torch.any(zero_mask):
        if zero_norm_policy == "error":
            raise ValueError(
                "zero/near-zero feature norm detected while computing cosine dissimilarity "
                f"(eps={eps_v}); policy='error' rejects undefined/unstable cosine similarity"
            )
        # Explicit policy: undefined cosine -> similarity 0.0 for affected pairs.
        safe_p_norm = torch.where(p_norm <= eps_v, torch.ones_like(p_norm), p_norm)
        safe_c_norm = torch.where(c_norm <= eps_v, torch.ones_like(c_norm), c_norm)
        cos_sim = (p_exp * c).sum(dim=-1) / (safe_p_norm * safe_c_norm)
        cos_sim = torch.where(zero_mask, torch.zeros_like(cos_sim), cos_sim)
    else:
        cos_sim = (p_exp * c).sum(dim=-1) / (p_norm * c_norm)
    cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
    dissim = (1.0 - cos_sim) / 2.0
    dissim = torch.clamp(dissim, 0.0, 1.0)
    if not torch.isfinite(dissim).all():
        raise ValueError("cosine dissimilarity produced non-finite values")
    return dissim.squeeze(0) if (squeezed and dissim.shape[0] == 1) else dissim


def split_pseudo_labels(
    dissimilarity: Any,
    tau_split: float,
    *,
    child_dim: int = -1,
) -> Any:
    """Build SPLIT warm-start pseudo-labels from parent-child dissimilarities.

    mtilde_i = 1[max_k(d_{i,k}) > tau_split]

    Args:
        dissimilarity: [..., C] tensor with C==4 child dissimilarities.
        tau_split: split threshold in [0,1] (finite). The dissimilarity is in [0,1],
            so this is the validated domain for this utility.
        child_dim: axis containing the 4 children (default -1).

    Returns:
        Binary tensor with the child axis removed, dtype torch.bool.

    Notes:
        - Uses maximum across the 4 children (not mean).
        - Strict comparison '>' (equality does NOT split).
    """
    _require_torch()
    if not isinstance(dissimilarity, torch.Tensor):
        raise TypeError(f"dissimilarity must be a torch.Tensor, got {type(dissimilarity).__name__}")
    tau = _as_float("tau_split", tau_split)
    if tau < 0.0 or tau > 1.0:
        raise ValueError(f"tau_split must be within [0,1], got {tau!r}")
    if dissimilarity.ndim < 1:
        raise ValueError("dissimilarity must have at least 1 dimension")
    cdim = child_dim if child_dim >= 0 else dissimilarity.ndim + child_dim
    if cdim < 0 or cdim >= dissimilarity.ndim:
        raise ValueError(f"child_dim={child_dim} out of range for shape {tuple(dissimilarity.shape)}")
    if int(dissimilarity.shape[cdim]) != 4:
        raise ValueError(
            f"expected exactly 4 children on dim {child_dim} (resolved {cdim}), "
            f"got size {int(dissimilarity.shape[cdim])} for shape {tuple(dissimilarity.shape)}"
        )
    if not torch.isfinite(dissimilarity).all():
        raise ValueError("dissimilarity must be finite (no NaN/Inf)")
    max_d = dissimilarity.max(dim=cdim).values
    return max_d > tau


def _normalize_count_vector(name: str, values: Any, *, device: Optional[Any] = None) -> Any:
    _require_torch()
    if isinstance(values, torch.Tensor):
        t = values
    else:
        t = torch.as_tensor(values)
    if t.ndim == 0:
        t = t.reshape(1)
    if t.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence/scalar tensor, got shape {tuple(t.shape)}")
    if t.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    if device is not None:
        t = t.to(device=device)
    if torch.is_floating_point(t):
        if not torch.isfinite(t).all():
            raise ValueError(f"{name} must be finite")
        # Require integer-valued floats.
        if not torch.all(t == torch.floor(t)):
            raise ValueError(f"{name} must contain integer counts")
        t = t.to(torch.int64)
    else:
        t = t.to(torch.int64)
    if torch.any(t < 0):
        raise ValueError(f"{name} must be non-negative")
    return t


def retained_token_fraction(
    retained_token_counts: Any,
    all_fine_token_counts: Any,
    *,
    reduction: str = "mean",
) -> Any:
    """Compute SPLIT retained-token fraction P and optional batch aggregate.

    Paper definition (SPLIT Sec. 3.3):
      P(x,M) = ||T(x,M)|| / ||T_fine(x)||
      Pbar_t = (1/BL) * sum_b sum_l P(x_b, M_b^(l))   (mean of per-sample fractions)

    Args:
        retained_token_counts: per-sample retained visual-token counts after the complete
            hierarchy (shape [N] or scalar). Must be <= corresponding all-fine counts.
        all_fine_token_counts: per-sample all-fine visual-token counts for the SAME
            sample/grid (shape [N] or scalar). This is the paper denominator.
        reduction: "mean" (default, paper-style mean of per-sample fractions),
            "none" (return per-sample fractions), or "sum" (sum of per-sample fractions).

    Returns:
        Scalar tensor for mean/sum, or 1D tensor [N] for none.

    Important:
        - Do NOT pass legacy base_num_tokens=512 as all_fine_token_counts for this metric
          unless the caller has explicitly defined that denominator and documented it.
        - Variable sample sizes are supported; mean gives equal weight per sample/rollout.
        - Empty inputs are rejected for every reduction mode.
    """
    _require_torch()
    if reduction not in {"mean", "none", "sum"}:
        raise ValueError(f"reduction must be 'mean', 'none', or 'sum', got {reduction!r}")

    ret = _normalize_count_vector("retained_token_counts", retained_token_counts)
    fine = _normalize_count_vector("all_fine_token_counts", all_fine_token_counts, device=ret.device)
    if ret.shape != fine.shape:
        # Allow scalar broadcast for convenience when explicit and safe.
        if ret.numel() == 1:
            ret = ret.expand_as(fine)
        elif fine.numel() == 1:
            fine = fine.expand_as(ret)
        else:
            raise ValueError(
                f"retained_token_counts shape {tuple(ret.shape)} must match all_fine_token_counts {tuple(fine.shape)}"
            )
    if torch.any(fine <= 0):
        raise ValueError("all_fine_token_counts must be positive (paper denominator ||T_fine(x)||)")
    if torch.any(ret > fine):
        raise ValueError("retained_token_counts cannot exceed all_fine_token_counts")

    frac = ret.to(dtype=torch.float32) / fine.to(dtype=torch.float32)
    if not torch.isfinite(frac).all():
        raise ValueError("retained_token_fraction produced non-finite values")
    if reduction == "none":
        return frac
    if reduction == "sum":
        return frac.sum()
    return frac.mean()


def dual_ascent_tau_update(
    tau_current: float,
    *,
    measured_fraction: float,
    target_rho: float,
    eta_tau: float,
    bounds: Optional[Sequence[float]] = None,
    bounds_policy: str = "clip",
) -> float:
    """Apply one SPLIT-style dual-ascent threshold update (pure utility).

    Project-specific implementation of paper-stated direction (Sec. 3.4):
      "the threshold τsplit is updated by dual ascent on the same budget gap Pbar_t-rho ..."

    Update:
      tau_next = tau_current + eta_tau * (Pbar_t - rho)
      then optionally projected by caller-supplied bounds.

    Direction:
      Pbar_t > rho  (over budget / too many tokens retained) -> tau increases (split less)
      Pbar_t < rho  (under budget / too few tokens retained) -> tau decreases (split more)
      Pbar_t == rho -> no change

    Args:
        tau_current: current threshold (finite real).
        measured_fraction: measured retained fraction Pbar_t in [0,1].
        target_rho: target retained fraction rho in [0,1].
        eta_tau: positive finite step size. (Project constraint: eta_tau=1e-3; provenance documented.)
        bounds: optional explicit (min,max). No bounds are imposed when None.
        bounds_policy: "clip" (default) or "error" (raise if out of bounds).

    Returns:
        Updated tau as float. Does NOT persist state and does NOT claim calibration.

    Notes:
        - No hidden tau initialization.
        - No hidden bounds.
        - Caller is responsible for selecting approved eta/bounds/cadence/init.
    """
    tau = _as_float("tau_current", tau_current)
    pbar = _as_float("measured_fraction", measured_fraction)
    rho = _as_float("target_rho", target_rho)
    eta = _as_float("eta_tau", eta_tau)
    if eta <= 0:
        raise ValueError(f"eta_tau must be > 0, got {eta!r}")
    if pbar < 0.0 or pbar > 1.0:
        raise ValueError(f"measured_fraction must be within [0,1], got {pbar!r}")
    if rho < 0.0 or rho > 1.0:
        raise ValueError(f"target_rho must be within [0,1], got {rho!r}")

    updated = tau + eta * (pbar - rho)
    if not math.isfinite(updated):
        raise ValueError("tau update produced non-finite value")

    if bounds is not None:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("bounds must be an explicit (min, max) pair when provided")
        lo = _as_float("bounds[0]", bounds[0])
        hi = _as_float("bounds[1]", bounds[1])
        if lo > hi:
            raise ValueError(f"bounds min must be <= max, got {(lo, hi)!r}")
        if bounds_policy not in {"clip", "error"}:
            raise ValueError(f"bounds_policy must be 'clip' or 'error', got {bounds_policy!r}")
        if bounds_policy == "error":
            if updated < lo or updated > hi:
                raise ValueError(f"updated tau {updated} is outside bounds {(lo, hi)}")
        else:
            updated = min(hi, max(lo, updated))

    return float(updated)
