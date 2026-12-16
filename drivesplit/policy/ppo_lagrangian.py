"""Member 3: PPO with a Lagrangian dual update for the token budget.

Plan, M3 work item (3): "implement PPO with the Lagrangian dual update
lambda_{t+1} = [lambda_t + eta_lambda (P_bar_t - rho)]_+ while keeping the ViT and LLM frozen".

Three choices go beyond the one-line plan; each is recorded in docs/m3/design.md:

* D.6 Budget-indexed multipliers. ``rho`` is sampled per frame from U[0.35, 0.85]. With one scalar
  lambda the penalty ``-lambda (rho_real - rho)`` differs between targets only by a constant, so the
  policy gets no signal to respond to the ``rho`` it is conditioned on. ``BinnedLagrangian`` keeps one
  multiplier per rho bin (linear interpolation between bin centres) and applies the plan's projected
  update to each bin with that bin's own ``P_bar - rho``.
* D.6 Augmented term. An optional ``-(c / 2) (rho_real - rho)^2`` (augmented Lagrangian) shapes each
  sample towards its own target; ``c = 0`` gives the plan's plain Lagrangian.
* D.7 Single-step PPO with per-region ratios. One frame is one decision (a contextual bandit), so the
  return is the reward and GAE does not apply (``gamma`` / ``gae_lambda`` in config.yaml are unused
  and kept only for compatibility). The action is 128 Bernoulli decisions; the joint likelihood ratio
  of 128 factors leaves the clip range after tiny updates, so the clipped objective is applied per
  region with the frame's advantage (as in per-token PPO), plus a KL early stop.

``LagrangianBudgetController`` (the Phase-0 scalar controller) is kept unchanged for compatibility.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PPOLagrangianConfig:
    rho_min: float = 0.35
    rho_max: float = 0.85
    # PPO
    ppo_clip_eps: float = 0.2
    ppo_epochs: int = 4
    minibatch_size: int = 64
    rollout_frames: int = 256
    lr_policy: float = 1.0e-4
    lr_critic: float = 3.0e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01  # on the mean per-region entropy
    max_grad_norm: float = 1.0
    target_kl: Optional[float] = 0.02  # per-region approx KL; None disables early stopping
    ratio_mode: str = "per_region"  # per_region | joint
    normalize_advantages: bool = True
    gamma: float = 0.99  # unused: single-step decisions (D.7)
    gae_lambda: float = 0.95  # unused: single-step decisions (D.7)
    # Lagrangian
    lagrangian_init: float = 1.0
    lagrangian_eta: float = 0.05
    lambda_max: float = 50.0
    dual_bins: int = 10
    dual_mode: str = "inequality"  # inequality: [.]_+ as in the plan | equality: lambda in R
    augmented_coef: float = 0.0
    # loop
    total_updates: int = 300
    seed: int = 42
    freeze_vit: bool = True
    freeze_llm: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_cfg(cls, policy_cfg: Optional[Dict[str, Any]], vision_cfg: Optional[Dict[str, Any]] = None) -> "PPOLagrangianConfig":
        policy_cfg = dict(policy_cfg or {})
        known = {k: v for k, v in policy_cfg.items() if k in cls.__dataclass_fields__ and k != "extra"}
        rng = (vision_cfg or {}).get("rho_range")
        if rng and "rho_min" not in known and "rho_max" not in known:
            known["rho_min"], known["rho_max"] = float(rng[0]), float(rng[1])
        out = cls(**known)
        out.validate()
        return out

    def validate(self) -> None:
        if not (0.0 < self.rho_min < self.rho_max <= 1.0):
            raise ValueError(f"need 0 < rho_min < rho_max <= 1, got {self.rho_min}, {self.rho_max}")
        if self.dual_mode not in ("inequality", "equality"):
            raise ValueError(f"dual_mode must be inequality|equality, got {self.dual_mode!r}")
        if self.ratio_mode not in ("per_region", "joint"):
            raise ValueError(f"ratio_mode must be per_region|joint, got {self.ratio_mode!r}")
        if self.dual_bins < 1 or self.minibatch_size < 1 or self.rollout_frames < 1:
            raise ValueError("dual_bins, minibatch_size and rollout_frames must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LagrangianBudgetController:
    """Scalar dual variable (Phase-0 scaffold, kept for compatibility)."""

    def __init__(self, cfg: PPOLagrangianConfig | None = None) -> None:
        self.cfg = cfg or PPOLagrangianConfig()
        self.lam: float = float(self.cfg.lagrangian_init)

    def sample_training_rho(self, rng: random.Random | None = None) -> float:
        r = rng if rng is not None else random
        return r.uniform(self.cfg.rho_min, self.cfg.rho_max)

    def update_dual(self, effective_rho: float, target_rho: float) -> Tuple[float, float]:
        """Projected ascent on lambda; returns ``(new_lambda, effective_rho - target_rho)``."""
        err = float(effective_rho) - float(target_rho)
        self.lam = min(self.cfg.lambda_max, max(0.0, self.lam + self.cfg.lagrangian_eta * err))
        return self.lam, err

    def compute_penalized_reward(self, task_reward: float, effective_rho: float, target_rho: float) -> float:
        """R_total = R_task - lambda * (P_bar - rho)."""
        return float(task_reward) - self.lam * (float(effective_rho) - float(target_rho))

    def state_dict(self) -> Dict[str, float]:
        return {"lambda": self.lam}

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self.lam = float(state["lambda"])


class BinnedLagrangian:
    """One projected dual variable per rho bin, interpolated linearly between bin centres."""

    def __init__(self, cfg: PPOLagrangianConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        k = int(cfg.dual_bins)
        width = (cfg.rho_max - cfg.rho_min) / k
        self.centres = np.array([cfg.rho_min + (i + 0.5) * width for i in range(k)], dtype=np.float64)
        self.lam = np.full(k, float(cfg.lagrangian_init), dtype=np.float64)
        self.last_bin_error = np.zeros(k, dtype=np.float64)
        self.last_bin_count = np.zeros(k, dtype=np.float64)

    def weights(self, rho: np.ndarray) -> np.ndarray:
        """Interpolation weights ``[n, bins]`` (rows sum to 1)."""
        rho = np.atleast_1d(np.asarray(rho, dtype=np.float64))
        c = self.centres
        if len(c) == 1:
            return np.ones((len(rho), 1))
        pos = np.clip(np.interp(rho, c, np.arange(len(c), dtype=np.float64)), 0.0, len(c) - 1.0)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, len(c) - 1)
        frac = pos - lo
        w = np.zeros((len(rho), len(c)))
        w[np.arange(len(rho)), lo] += 1.0 - frac
        w[np.arange(len(rho)), hi] += frac
        return w

    def multiplier(self, rho: np.ndarray) -> np.ndarray:
        return self.weights(rho) @ self.lam

    def penalty(self, rho_real: np.ndarray, rho: np.ndarray) -> np.ndarray:
        """``lambda(rho) (rho_real - rho) + (c / 2) (rho_real - rho)^2`` (subtracted from the reward)."""
        err = np.asarray(rho_real, dtype=np.float64) - np.asarray(rho, dtype=np.float64)
        return self.multiplier(rho) * err + 0.5 * self.cfg.augmented_coef * err * err

    def update(self, rho_real: np.ndarray, rho: np.ndarray) -> Dict[str, Any]:
        """Dual step per bin with that bin's weighted mean ``P_bar - rho``; returns diagnostics."""
        w = self.weights(rho)
        err = np.asarray(rho_real, dtype=np.float64) - np.asarray(rho, dtype=np.float64)
        count = w.sum(axis=0)
        bin_err = np.divide(w.T @ err, count, out=np.zeros_like(count), where=count > 1e-9)
        step = self.cfg.lagrangian_eta * bin_err
        lam = self.lam + np.where(count > 1e-9, step, 0.0)
        low = 0.0 if self.cfg.dual_mode == "inequality" else -self.cfg.lambda_max
        self.lam = np.clip(lam, low, self.cfg.lambda_max)
        self.last_bin_error, self.last_bin_count = bin_err, count
        return {"lambda": self.lam.tolist(), "bin_error": bin_err.tolist(), "bin_count": count.tolist()}

    def state_dict(self) -> Dict[str, List[float]]:
        return {"centres": self.centres.tolist(), "lambda": self.lam.tolist()}

    def load_state_dict(self, state: Dict[str, List[float]]) -> None:
        lam = np.asarray(state["lambda"], dtype=np.float64)
        if lam.shape != self.lam.shape:
            raise ValueError(f"state has {lam.shape[0]} bins, controller has {self.lam.shape[0]}")
        self.lam = lam


def ppo_policy_loss(new_logp: Any, old_logp: Any, adv: Any, clip_eps: float) -> Tuple[Any, Dict[str, float]]:
    """Clipped surrogate. ``new_logp`` / ``old_logp`` are ``[B]`` (joint) or ``[B, N]`` (per region)."""
    import torch

    if new_logp.ndim == 2:
        adv_b = adv[:, None].expand_as(new_logp)
    else:
        adv_b = adv
    log_ratio = new_logp - old_logp
    ratio = torch.exp(log_ratio)
    unclipped = ratio * adv_b
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
    loss = -torch.min(unclipped, clipped).mean()
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()  # k3 estimator, >= 0
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()
    return loss, {"approx_kl": approx_kl, "clip_frac": clip_frac}
