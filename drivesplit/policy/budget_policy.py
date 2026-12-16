"""Member 3: dynamic budget policy over 56 px regions (actor + critic for PPO).

Action space (design.md D.4). Under M2's quadtree (``drivesplit/vision/selection.py``) a budget
``rho <= 1`` is met by merging 2 x 2 groups of 28 px tokens into one 56 px token. With ``N`` super
regions (128 for SimLingo's two 448 px tiles) each region is either kept at 28 px (4 tokens) or merged
(1 token), so

    realised rho = (N + 3 * n_kept) / base_num_tokens.

The policy outputs one logit per region for "keep fine"; actions are independent Bernoulli draws,
which is what the Lagrangian constraint on the mean realised budget ``P_bar`` in the plan acts on.

Budget-aware offset (D.5): the logits get ``logit(q(rho))`` added, with ``q(rho) = (rho * base - N)
/ (3 N)`` the kept fraction that meets ``rho`` exactly. An untrained policy therefore already spends
the requested budget on average, and learning only has to move tokens between regions.

Decision modes at inference:

* ``expected`` (default): keep the ``round(sum_i p_i)`` most probable regions. The count is the
  policy's own expected count, so it varies per frame (dynamic budget) and its mean is exactly the
  quantity the Lagrangian controls during training; the budget-control error (< 3 %) is measured
  here (D.5).
* ``threshold``: keep where ``p > 0.5``. Matches ``expected`` only for a confident (polarised) policy;
  an uncertain policy with all ``p ~ q < 0.5`` would keep nothing, so it is reported, not used.
* ``exact``: keep the ``k`` most probable regions, ``k`` from M2's lattice rule, so every frame hits
  the matched budget (for matched-budget comparisons with APT / LoFi / ToMe and M5's audit).
* ``sample``: Bernoulli draws (training).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from drivesplit.policy.conditioning import V_EGO_NORM_MPS, CommandConditionedDecisionHead, _as_batch, build_m2_head
from drivesplit.policy.geometry import kept_for_budget

DECISION_MODES = ("expected", "threshold", "exact", "sample")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def keep_fraction_for_rho(rho: torch.Tensor, n_regions: int, base_num_tokens: int) -> torch.Tensor:
    """Kept-region fraction that realises ``rho`` exactly (clamped to [0, 1])."""
    q = (rho * float(base_num_tokens) - float(n_regions)) / (3.0 * float(n_regions))
    return q.clamp(0.0, 1.0)


def budget_offset_logit(rho: torch.Tensor, n_regions: int, base_num_tokens: int, eps: float = 1e-3) -> torch.Tensor:
    q = keep_fraction_for_rho(rho, n_regions, base_num_tokens).clamp(eps, 1.0 - eps)
    return torch.log(q) - torch.log1p(-q)


# ----------------------------------------------------------------------------- region encoders
class PixelStatsRegionEncoder(nn.Module):
    """Parameter-free per-region descriptor from the normalised canvas (CPU-cheap fallback encoder).

    Per 56 px region: mean and std of RGB in each 28 px quadrant (24), Sobel gradient energy,
    grey-level entropy (``bins`` bins, APT's measure) and high-frequency energy (3): 27 features,
    standardised per feature over the regions of each frame.
    """

    out_dim = 27

    def __init__(self, region_px: int = 56, bins: int = 16) -> None:
        super().__init__()
        self.region_px = int(region_px)
        self.bins = int(bins)
        sobel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        self.register_buffer("kx", sobel.reshape(1, 1, 3, 3), persistent=False)
        self.register_buffer("ky", sobel.t().reshape(1, 1, 3, 3), persistent=False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1), persistent=False)

    def forward(self, canvas: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        if canvas.ndim != 4 or canvas.shape[1] != 3:
            raise ValueError(f"canvas must be [B, 3, H, W], got {tuple(canvas.shape)}")
        p = self.region_px
        x = canvas.float()
        pad_h, pad_w = (-x.shape[-2]) % p, (-x.shape[-1]) % p
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        rows, cols = x.shape[-2] // p, x.shape[-1] // p
        q = p // 2
        mean_q = F.avg_pool2d(x, q)  # [B, 3, 2r, 2c]
        sq_q = F.avg_pool2d(x * x, q)
        std_q = (sq_q - mean_q * mean_q).clamp_min(0.0).sqrt()

        def per_region(t: torch.Tensor) -> torch.Tensor:  # [B, C, 2r, 2c] -> [B, r*c, 4C]
            b, c = t.shape[:2]
            t = t.reshape(b, c, rows, 2, cols, 2).permute(0, 2, 4, 1, 3, 5)
            return t.reshape(b, rows * cols, c * 4)

        rgb = (x * self.std + self.mean).clamp(0.0, 1.0)
        grey = (0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3])
        gx = F.conv2d(grey, self.kx, padding=1)
        gy = F.conv2d(grey, self.ky, padding=1)
        grad = F.avg_pool2d((gx * gx + gy * gy).sqrt(), p)
        hf = F.avg_pool2d((grey - F.interpolate(F.avg_pool2d(grey, 4), scale_factor=4.0, mode="nearest")).abs(), p)
        idx = (grey * self.bins).long().clamp(0, self.bins - 1)
        onehot = F.one_hot(idx[:, 0], self.bins).permute(0, 3, 1, 2).float()
        hist = F.avg_pool2d(onehot, p)  # [B, bins, r, c]
        ent = -(hist * torch.log2(hist.clamp_min(1e-12))).sum(dim=1, keepdim=True)
        scalars = torch.cat([grad, ent, hf], dim=1).flatten(2).transpose(1, 2)  # [B, N, 3]
        feats = torch.cat([per_region(mean_q), per_region(std_q), scalars], dim=-1)
        feats = (feats - feats.mean(dim=1, keepdim=True)) / feats.std(dim=1, keepdim=True).clamp_min(1e-6)
        return feats, (rows, cols)


class ConvRegionEncoder(nn.Module):
    """Trainable 56 px patch embedding (stand-in for M2's InternViT 56 px embedder)."""

    def __init__(self, out_dim: int = 64, region_px: int = 56) -> None:
        super().__init__()
        self.region_px = int(region_px)
        self.out_dim = int(out_dim)
        self.proj = nn.Conv2d(3, self.out_dim, kernel_size=self.region_px, stride=self.region_px)

    def forward(self, canvas: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        p = self.region_px
        pad_h, pad_w = (-canvas.shape[-2]) % p, (-canvas.shape[-1]) % p
        x = F.pad(canvas.float(), (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else canvas.float()
        y = self.proj(x)
        return y.flatten(2).transpose(1, 2), (int(y.shape[-2]), int(y.shape[-1]))


def tiles_to_canvas(images: torch.Tensor) -> torch.Tensor:
    """``[B, T, 3, H, W]`` tiles (left to right) -> ``[B, 3, H, T * W]``; 4D input passes through.

    Same layout as M2's ``MultiScaleSplitVision._prepare_image``.
    """
    if images.ndim == 5:
        b, t, c, h, w = images.shape
        return images.permute(0, 2, 3, 1, 4).reshape(b, c, h, t * w)
    if images.ndim == 4:
        return images
    raise ValueError(f"images must be [B, 3, H, W] or [B, T, 3, H, W], got {tuple(images.shape)}")


# ----------------------------------------------------------------------------- policy
@dataclass
class PolicyOutput:
    logits: torch.Tensor  # [B, N] keep-fine logits, budget offset included
    value: torch.Tensor  # [B]
    features: torch.Tensor  # [B, N, head_dim]
    grid_hw: Tuple[int, int]

    @property
    def probs(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)


class BudgetPolicy(nn.Module):
    """Actor (conditioned M2 head) and critic over region tokens."""

    def __init__(
        self,
        *,
        in_dim: int,
        base_num_tokens: int = 512,
        head_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        base_head: Optional[nn.Module] = None,
        encoder: Optional[nn.Module] = None,
        budget_offset: bool = True,
        n_freq: int = 4,
    ) -> None:
        super().__init__()
        head = base_head if base_head is not None else build_m2_head(in_dim, head_dim, num_heads, num_layers)
        self.head = CommandConditionedDecisionHead(head, n_freq=n_freq)
        self.encoder = encoder
        self.base_num_tokens = int(base_num_tokens)
        self.budget_offset = bool(budget_offset)
        hd = self.head.head_dim
        self.critic = nn.Sequential(nn.Linear(hd + 3, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    @property
    def in_dim(self) -> int:
        return self.head.in_dim

    def encode(self, images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        if self.encoder is None:
            raise RuntimeError("BudgetPolicy has no encoder; pass region tokens to forward()")
        return self.encoder(tiles_to_canvas(images))

    def forward(
        self,
        region_tokens: torch.Tensor,
        *,
        rho: Any,
        v_ego_mps: Any = None,
        command: Any = None,
        prior: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> PolicyOutput:
        bsz, n, _ = region_tokens.shape
        logits, feats = self.head(region_tokens, rho=rho, v_ego_mps=v_ego_mps, command=command, prior=prior,
                                  grid_hw=grid_hw)
        rho_b = _as_batch(rho, bsz, device=logits.device, dtype=logits.dtype, name="rho")
        if self.budget_offset:
            logits = logits + budget_offset_logit(rho_b, n, self.base_num_tokens)[:, None]
        v_b = (torch.zeros(bsz, device=logits.device, dtype=logits.dtype) if v_ego_mps is None
               else _as_batch(v_ego_mps, bsz, device=logits.device, dtype=logits.dtype, name="v_ego_mps") / V_EGO_NORM_MPS)
        p_mean = torch.sigmoid(logits).mean(dim=1)
        critic_in = torch.cat([feats.mean(dim=1), torch.stack([rho_b, v_b, p_mean.detach()], dim=-1)], dim=-1)
        value = self.critic(critic_in).squeeze(-1)
        return PolicyOutput(logits=logits, value=value, features=feats, grid_hw=grid_hw or (1, n))

    # ------------------------------------------------------------------ distributions and decisions
    @staticmethod
    def log_prob(logits: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """Sum over regions of Bernoulli log-probabilities, ``[B]``."""
        return -F.binary_cross_entropy_with_logits(logits, keep.to(logits.dtype), reduction="none").sum(dim=-1)

    @staticmethod
    def entropy(logits: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        return F.binary_cross_entropy_with_logits(logits, p, reduction="none").sum(dim=-1)

    def decide(self, out: PolicyOutput, rho: Any, mode: str = "expected", *,
               generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Boolean keep mask ``[B, N]`` (True = keep 28 px, False = merge to 56 px)."""
        if mode not in DECISION_MODES:
            raise ValueError(f"mode must be one of {DECISION_MODES}, got {mode!r}")
        probs = out.probs
        if mode == "threshold":
            return probs > 0.5
        if mode == "sample":
            u = torch.rand(probs.shape, generator=generator, device=probs.device, dtype=probs.dtype)
            return u < probs
        bsz, n = probs.shape
        if mode == "expected":
            counts = torch.round(probs.sum(dim=-1)).long().clamp(0, n).tolist()
        else:
            rhos = _as_batch(rho, bsz, device="cpu", dtype=torch.float64, name="rho").tolist()
            counts = [kept_for_budget(r, n, self.base_num_tokens) for r in rhos]
        keep = torch.zeros_like(probs, dtype=torch.bool)
        for b, k in enumerate(counts):
            if k > 0:
                keep[b, torch.topk(probs[b], int(k)).indices] = True
        return keep

    def realised_rho(self, keep: torch.Tensor) -> torch.Tensor:
        n = keep.shape[-1]
        return (float(n) + 3.0 * keep.float().sum(dim=-1)) / float(self.base_num_tokens)

    def describe(self) -> Dict[str, Any]:
        n_head = sum(p.numel() for p in self.head.base.parameters())
        n_m3 = sum(p.numel() for p in self.head.m3_parameters())
        n_critic = sum(p.numel() for p in self.critic.parameters())
        n_enc = 0 if self.encoder is None else sum(p.numel() for p in self.encoder.parameters())
        return {"m2_head_params": n_head, "m3_conditioning_params": n_m3, "critic_params": n_critic,
                "encoder_params": n_enc, "in_dim": self.in_dim, "base_num_tokens": self.base_num_tokens,
                "budget_offset": self.budget_offset}
