"""Synthetic-only D4 SPLIT warm-start utilities (M2).

This module provides a small, reproducible pipeline for HEAD-ONLY warm-start
training of `SplitDecisionHeadSPLIT` using synthetic parent/child features.

Scope / boundaries:
- Synthetic features only (no dataset access, no model-weight loading).
- Trains only the decision head parameters.
- Does NOT fine-tune InternViT/ViT.
- Does NOT claim real D4 warm-start effectiveness on SimLingo.
- Reuses existing D4 math APIs from `split_calibration.py` without changing
  their semantics.

Target generation uses:
  cosine_dissimilarity(parent, children) -> split_pseudo_labels(..., tau_split)
with strict `>` threshold semantics and max-over-4-children aggregation as
implemented by the existing calibration utilities.
"""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore

from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT
from drivesplit.vision.split_calibration import (
    cosine_dissimilarity,
    dual_ascent_tau_update,
    split_pseudo_labels,
)

WARMSTART_FORMAT_VERSION = 1
WARMSTART_TASK = "m2_split_warmstart_synthetic_head_only"


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for drivesplit.vision.split_warmstart")


def _as_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return int(value)


def _as_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return int(value)


def _as_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_parent_child_tensors(parent_embeds: Any, child_embeds: Any) -> Tuple[int, int, int]:
    _require_torch()
    if not isinstance(parent_embeds, torch.Tensor) or not isinstance(child_embeds, torch.Tensor):
        raise TypeError("parent_embeds and child_embeds must be torch.Tensors")
    if parent_embeds.ndim != 3:
        raise ValueError(f"parent_embeds must have shape [B,P,D], got {tuple(parent_embeds.shape)}")
    if child_embeds.ndim != 4:
        raise ValueError(f"child_embeds must have shape [B,P,4,D], got {tuple(child_embeds.shape)}")
    b, p, d = parent_embeds.shape
    b2, p2, c, d2 = child_embeds.shape
    if b2 != b or p2 != p or d2 != d:
        raise ValueError(
            f"child_embeds shape {tuple(child_embeds.shape)} incompatible with parent_embeds {tuple(parent_embeds.shape)}"
        )
    if c != 4:
        raise ValueError(f"child_embeds must have exactly 4 children, got C={c}")
    if not torch.isfinite(parent_embeds).all() or not torch.isfinite(child_embeds).all():
        raise ValueError("parent_embeds/child_embeds must be finite (no NaN/Inf)")
    return int(b), int(p), int(d)


def build_synthetic_split_batch(
    *,
    batch_size: int,
    num_parents: int,
    embed_dim: int,
    seed: int = 0,
    device: Optional[Any] = None,
    dtype: Any = None,
) -> Dict[str, Any]:
    """Build a deterministic synthetic parent/child feature batch.

    Returns dict with:
      - parent_embeds: [B,P,D]
      - child_embeds: [B,P,4,D] (4 children per parent)
      - metadata: shape/seed info
    """
    _require_torch()
    b = _as_positive_int("batch_size", batch_size)
    p = _as_positive_int("num_parents", num_parents)
    d = _as_positive_int("embed_dim", embed_dim)
    seed_i = _as_non_negative_int("seed", seed)
    if dtype is None:
        dtype = torch.float32
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"dtype must be a torch.dtype or None, got {type(dtype).__name__}")

    gen_device = "cpu"
    generator = torch.Generator(device=gen_device)
    generator.manual_seed(seed_i)

    # Local-generator draw on CPU for determinism, then move to requested device.
    parent_embeds = torch.randn((b, p, d), generator=generator, device=gen_device, dtype=dtype)
    child_embeds = torch.randn((b, p, 4, d), generator=generator, device=gen_device, dtype=dtype)
    if device is not None:
        parent_embeds = parent_embeds.to(device=device)
        child_embeds = child_embeds.to(device=device)

    _validate_parent_child_tensors(parent_embeds, child_embeds)
    return {
        "parent_embeds": parent_embeds,
        "child_embeds": child_embeds,
        "metadata": {
            "synthetic": True,
            "batch_size": b,
            "num_parents": p,
            "embed_dim": d,
            "seed": seed_i,
            "device": str(parent_embeds.device),
            "dtype": str(parent_embeds.dtype),
        },
    }


def generate_split_targets(
    *,
    parent_embeds: Any,
    child_embeds: Any,
    tau_split: float,
    eps: float = 1e-8,
    zero_norm_policy: str = "error",
) -> Dict[str, Any]:
    """Generate detached D4 pseudo-label targets using existing utilities.

    The target labels are non-differentiable (bool/float targets detached from
    any graph) and must not be used as a gradient path.
    """
    _require_torch()
    _validate_parent_child_tensors(parent_embeds, child_embeds)
    tau = _as_finite_float("tau_split", tau_split)

    with torch.no_grad():
        dissim = cosine_dissimilarity(
            parent_embeds,
            child_embeds,
            eps=eps,
            zero_norm_policy=zero_norm_policy,
        )
        labels_bool = split_pseudo_labels(dissim, tau_split=tau)
        labels_float = labels_bool.to(dtype=parent_embeds.dtype)

    # Ensure no graph is attached.
    if labels_float.requires_grad:
        labels_float = labels_float.detach()
    if dissim.requires_grad:
        dissim = dissim.detach()

    return {
        "dissimilarity": dissim,      # [B,P,4]
        "labels_bool": labels_bool,   # [B,P]
        "labels_float": labels_float, # [B,P]
        "tau_split": float(tau),
    }


def _validate_probs_and_targets(probs: Any, targets: Any) -> None:
    _require_torch()
    if not isinstance(probs, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("probs and targets must be torch.Tensors")
    if probs.ndim != 2:
        raise ValueError(f"probs must have shape [B,P], got {tuple(probs.shape)}")
    if targets.shape != probs.shape:
        raise ValueError(f"targets shape {tuple(targets.shape)} must match probs shape {tuple(probs.shape)}")
    if not torch.isfinite(probs).all():
        raise ValueError("probs must be finite")
    if not torch.isfinite(targets).all():
        raise ValueError("targets must be finite")


def compute_split_fraction(values: Any) -> float:
    """Mean split fraction over a [B,P] tensor (values expected in [0,1])."""
    _require_torch()
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"values must be a torch.Tensor, got {type(values).__name__}")
    if values.numel() == 0:
        raise ValueError("values must not be empty")
    if not torch.isfinite(values).all():
        raise ValueError("values must be finite")
    return float(values.detach().float().mean().item())


def run_warmstart_step(
    *,
    model: SplitDecisionHeadSPLIT,
    optimizer: Optional[Any],
    parent_embeds: Any,
    child_embeds: Any,
    tau_split: float,
    train: bool = True,
    eps: float = 1e-8,
    zero_norm_policy: str = "error",
) -> Dict[str, Any]:
    """Run one synthetic D4 warm-start step (head-only).

    The step uses sigmoid probabilities from SplitDecisionHeadSPLIT and computes
    BCE with `binary_cross_entropy` (probability-based API). It does NOT use
    `BCEWithLogitsLoss`.
    """
    _require_torch()
    if not isinstance(model, SplitDecisionHeadSPLIT):
        raise TypeError(f"model must be SplitDecisionHeadSPLIT, got {type(model).__name__}")
    _validate_parent_child_tensors(parent_embeds, child_embeds)

    was_training = model.training
    model.train(bool(train))
    try:
        if train:
            if optimizer is None:
                raise ValueError("optimizer is required when train=True")
            optimizer.zero_grad(set_to_none=True)

        probs = model(parent_embeds, child_embeds)
        if not isinstance(probs, torch.Tensor):
            raise TypeError("model forward must return a torch.Tensor")
        if probs.ndim != 2 or probs.shape[:2] != parent_embeds.shape[:2]:
            raise ValueError(
                f"model output shape {tuple(probs.shape)} incompatible with parent batch {tuple(parent_embeds.shape[:2])}"
            )
        if not torch.isfinite(probs).all():
            raise ValueError("model produced non-finite probabilities")

        targets = generate_split_targets(
            parent_embeds=parent_embeds,
            child_embeds=child_embeds,
            tau_split=tau_split,
            eps=eps,
            zero_norm_policy=zero_norm_policy,
        )
        target_float = targets["labels_float"].to(device=probs.device, dtype=probs.dtype)
        _validate_probs_and_targets(probs, target_float)

        # Probability-based BCE (head already applies sigmoid). No BCEWithLogitsLoss.
        loss = torch.nn.functional.binary_cross_entropy(probs, target_float, reduction="mean")
        if not torch.isfinite(loss):
            raise ValueError("BCE loss is non-finite")

        if train:
            loss.backward()
            optimizer.step()

        metrics = {
            "loss": float(loss.detach().item()),
            "mean_split_probability": compute_split_fraction(probs),
            "target_split_fraction": compute_split_fraction(target_float),
            "tau_used": float(_as_finite_float("tau_split", tau_split)),
            "batch_size": int(parent_embeds.shape[0]),
            "num_parents": int(parent_embeds.shape[1]),
        }
        return {
            "loss": loss,
            "probs": probs.detach(),
            "targets": target_float.detach(),
            "labels_bool": targets["labels_bool"].detach(),
            "dissimilarity": targets["dissimilarity"].detach(),
            "metrics": metrics,
        }
    finally:
        model.train(was_training)


@dataclass
class TauControllerConfig:
    """Explicit synthetic-demo tau controller settings.

    These defaults are NOT paper-certified calibration settings.
    """

    target_rho: float = 0.5
    eta_tau: float = 1e-3
    bounds: Optional[Tuple[float, float]] = (0.0, 1.0)
    bounds_policy: str = "clip"
    update_every_step: int = 1


def _validate_tau_controller_config(cfg: TauControllerConfig) -> TauControllerConfig:
    rho = _as_finite_float("target_rho", cfg.target_rho)
    eta = _as_finite_float("eta_tau", cfg.eta_tau)
    every = _as_positive_int("update_every_step", cfg.update_every_step)
    if rho < 0.0 or rho > 1.0:
        raise ValueError(f"target_rho must be within [0,1], got {rho!r}")
    if eta <= 0.0:
        raise ValueError(f"eta_tau must be > 0, got {eta!r}")
    bounds = cfg.bounds
    if bounds is not None:
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("bounds must be (min,max) or None")
        lo = _as_finite_float("bounds[0]", bounds[0])
        hi = _as_finite_float("bounds[1]", bounds[1])
        if lo > hi:
            raise ValueError(f"bounds min must be <= max, got {(lo, hi)!r}")
        bounds = (lo, hi)
    policy = str(cfg.bounds_policy)
    if policy not in {"clip", "error"}:
        raise ValueError(f"bounds_policy must be 'clip' or 'error', got {policy!r}")
    return TauControllerConfig(
        target_rho=rho,
        eta_tau=eta,
        bounds=bounds,
        bounds_policy=policy,
        update_every_step=every,
    )


def maybe_update_tau_after_step(
    *,
    tau_current: float,
    step_index: int,
    measured_fraction: float,
    cfg: TauControllerConfig,
) -> Dict[str, Any]:
    """Update tau after a completed step using existing dual-ascent utility.

    Order contract (caller must follow):
      1) generate targets using tau_t
      2) complete training step
      3) measure split fraction
      4) call this to get tau_{t+1}
      5) use tau_{t+1} only for next step
    """
    _require_torch()
    cfg = _validate_tau_controller_config(cfg)
    tau_t = _as_finite_float("tau_current", tau_current)
    step_i = _as_non_negative_int("step_index", step_index)
    measured = _as_finite_float("measured_fraction", measured_fraction)
    if measured < 0.0 or measured > 1.0:
        raise ValueError(f"measured_fraction must be within [0,1], got {measured!r}")

    should_update = ((step_i + 1) % cfg.update_every_step) == 0
    if not should_update:
        return {
            "tau_before": float(tau_t),
            "tau_after": float(tau_t),
            "updated": False,
            "step_index": step_i,
            "measured_fraction": float(measured),
        }

    tau_next = dual_ascent_tau_update(
        tau_t,
        measured_fraction=measured,
        target_rho=cfg.target_rho,
        eta_tau=cfg.eta_tau,
        bounds=cfg.bounds,
        bounds_policy=cfg.bounds_policy,
    )
    return {
        "tau_before": float(tau_t),
        "tau_after": float(tau_next),
        "updated": True,
        "step_index": step_i,
        "measured_fraction": float(measured),
        "target_rho": float(cfg.target_rho),
        "eta_tau": float(cfg.eta_tau),
    }


def build_checkpoint_payload(
    *,
    model: SplitDecisionHeadSPLIT,
    optimizer: Any,
    epoch: int,
    global_step: int,
    tau_current: float,
    tau_controller: TauControllerConfig,
    seed: int,
    model_config: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a synthetic-warmstart checkpoint payload."""
    _require_torch()
    if not isinstance(model, SplitDecisionHeadSPLIT):
        raise TypeError(f"model must be SplitDecisionHeadSPLIT, got {type(model).__name__}")
    if optimizer is None or not hasattr(optimizer, "state_dict"):
        raise TypeError("optimizer must have state_dict()")
    tau_controller = _validate_tau_controller_config(tau_controller)
    payload = {
        "format_version": WARMSTART_FORMAT_VERSION,
        "task": WARMSTART_TASK,
        "synthetic_only": True,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": _as_non_negative_int("epoch", epoch),
        "global_step": _as_non_negative_int("global_step", global_step),
        "tau_current": _as_finite_float("tau_current", tau_current),
        "tau_controller": asdict(tau_controller),
        "seed": _as_non_negative_int("seed", seed),
        "model_config": dict(model_config),
    }
    if extra:
        payload["extra"] = dict(extra)
    return payload


def atomic_save_checkpoint(payload: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Atomically save checkpoint (tmp file then replace)."""
    _require_torch()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=out.name + ".", suffix=".tmp", dir=str(out.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        torch.save(payload, tmp_path)
        os.replace(str(tmp_path), str(out))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out


def load_checkpoint_payload(path: Union[str, Path], *, map_location: Any = "cpu") -> Dict[str, Any]:
    """Load and validate a synthetic warm-start checkpoint payload."""
    _require_torch()
    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dict")
    if payload.get("format_version") != WARMSTART_FORMAT_VERSION:
        raise ValueError(
            f"unsupported checkpoint format_version: {payload.get('format_version')!r}"
        )
    if payload.get("task") != WARMSTART_TASK:
        raise ValueError(f"unsupported checkpoint task: {payload.get('task')!r}")
    if payload.get("synthetic_only") is not True:
        raise ValueError("checkpoint must be marked synthetic_only=True")
    for key in ("model_state", "optimizer_state", "model_config", "tau_controller"):
        if key not in payload:
            raise ValueError(f"checkpoint missing required key: {key}")
    # Basic type validation
    _as_non_negative_int("epoch", payload.get("epoch", -1))
    _as_non_negative_int("global_step", payload.get("global_step", -1))
    _as_finite_float("tau_current", payload.get("tau_current", math.nan))
    _as_non_negative_int("seed", payload.get("seed", -1))
    if not isinstance(payload["model_config"], dict):
        raise ValueError("model_config must be a dict")
    if not isinstance(payload["tau_controller"], dict):
        raise ValueError("tau_controller must be a dict")
    return payload


def load_checkpoint_into(
    *,
    payload: Dict[str, Any],
    model: SplitDecisionHeadSPLIT,
    optimizer: Any,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load model/optimizer state from an already-validated payload."""
    _require_torch()
    if not isinstance(model, SplitDecisionHeadSPLIT):
        raise TypeError(f"model must be SplitDecisionHeadSPLIT, got {type(model).__name__}")
    if optimizer is None or not hasattr(optimizer, "load_state_dict"):
        raise TypeError("optimizer must have load_state_dict()")
    model.load_state_dict(payload["model_state"], strict=strict)
    optimizer.load_state_dict(payload["optimizer_state"])
    return {
        "epoch": int(payload["epoch"]),
        "global_step": int(payload["global_step"]),
        "tau_current": float(payload["tau_current"]),
        "seed": int(payload["seed"]),
        "model_config": dict(payload["model_config"]),
        "tau_controller": dict(payload["tau_controller"]),
    }
