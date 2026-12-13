"""Member 2: Multi-Scale Adaptive Patchifier & Pre-ViT SPLIT Stub.

Implements the shared interface:
    forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)

Member 2 TODOs (Phase 0 -> Phase 1):
  1. Replace lightweight patch projections with matched InternViT-300M coarse
     (28x28 / 56x56) and fine (14x14) patch embeddings initialized via area-averaged
     weight resampling + matched 2D positional encodings.
  2. Connect packed variable-length sequence helper (`pack_variable_length_tokens`)
     directly to InternViT FlashAttention varlen forward pass (`flash_attn_varlen_func`).
  3. Run 1-epoch cosine-dissimilarity warm-start on Member 6's 10K offline shard
     targeting < 5% overhead at rho=1.0 and within 5% offline L2 error at rho=0.70.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from drivesplit.interfaces import BaseVisionModule, VisionOutput
from drivesplit.registry import register_vision_module

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


def pack_variable_length_tokens(
    token_list: List[Any],
    area_list: List[Any],
) -> Tuple[Any, Any, Any, int]:
    """Pack variable-length per-image token sequences into FlashAttention varlen format.

    Returns:
        `(packed_tokens [sum_N, D], packed_area_k [sum_N], cu_seqlens [B+1], max_seqlen)`
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for pack_variable_length_tokens.")
    lengths = [int(t.shape[0]) for t in token_list]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    packed_tokens = torch.cat(token_list, dim=0)
    packed_area_k = torch.cat(area_list, dim=0)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=packed_tokens.device)
    return packed_tokens, packed_area_k, cu_seqlens, max(lengths)


class SplitDecisionHead(nn.Module if nn is not None else object):  # type: ignore[misc]
    """~1.1M-parameter cross-attention decision head predicting per-coarse-patch split probs.

    Conditioned on:
      - coarse visual patch features `[B, N_coarse, D_head]`
      - runtime budget `rho` scalar in `[0.35, 0.85]`
      - optional kinematic conditioning `(v_ego, corridor_mask)` supplied by Member 3
    """

    def __init__(
        self,
        in_dim: int = 1024,
        head_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        if nn is None:
            raise RuntimeError("PyTorch is required to instantiate SplitDecisionHead.")
        super().__init__()
        self.in_proj = nn.Linear(in_dim, head_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(3, head_dim),  # [rho, v_ego_norm, corridor_prior]
            nn.GELU(),
            nn.Linear(head_dim, head_dim),
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=head_dim,
            nhead=num_heads,
            dim_feedforward=head_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.cross_attn = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.out_head = nn.Linear(head_dim, 1)

    def forward(
        self,
        coarse_tokens: Any,
        rho: float,
        v_ego: Optional[Any] = None,
        corridor_mask: Optional[Any] = None,
    ) -> Any:
        """Return split probabilities `p_i` in `(0, 1)` with shape `[B, N_coarse]`."""
        bsz, n_coarse, _ = coarse_tokens.shape
        device = coarse_tokens.device
        dtype = coarse_tokens.dtype

        x = self.in_proj(coarse_tokens)  # [B, N_coarse, head_dim]
        rho_t = torch.full((bsz, n_coarse, 1), float(rho), device=device, dtype=dtype)
        if v_ego is None:
            v_t = torch.zeros((bsz, n_coarse, 1), device=device, dtype=dtype)
        else:
            v_t = v_ego.reshape(bsz, 1, 1).to(device=device, dtype=dtype).expand(bsz, n_coarse, 1)

        if corridor_mask is None:
            c_t = torch.zeros((bsz, n_coarse, 1), device=device, dtype=dtype)
        else:
            c_t = corridor_mask.reshape(bsz, n_coarse, 1).to(device=device, dtype=dtype)

        cond_tokens = self.cond_mlp(torch.cat([rho_t, v_t, c_t], dim=-1))
        h = self.cross_attn(tgt=x, memory=cond_tokens)
        logits = self.out_head(h).squeeze(-1)
        return torch.sigmoid(logits)


@register_vision_module("split")
class MultiScaleSplitVision(BaseVisionModule):
    """Member 2 Multi-Scale Pre-ViT SPLIT vision module (working baseline stub).

    Selects coarse patches (28x28, area k=4) to split into 4 fine sub-patches
    (14x14, area k=1) to match target budget `rho` relative to `base_num_tokens=512`.
    """

    method_name = "split"

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        if nn is None:
            raise RuntimeError("PyTorch is required to instantiate MultiScaleSplitVision.")

        p_cfg = self.cfg.get("patchifier", {})
        self.fine_proj = nn.Conv2d(3, self.embed_dim, kernel_size=14, stride=14)
        self.coarse_proj = nn.Conv2d(3, self.embed_dim, kernel_size=28, stride=28)
        self.super_coarse_proj = nn.Conv2d(3, self.embed_dim, kernel_size=56, stride=56)

        self.decision_head = SplitDecisionHead(
            in_dim=self.embed_dim,
            head_dim=int(p_cfg.get("decision_head_dim", 192)),
            num_heads=int(p_cfg.get("decision_head_heads", 4)),
            num_layers=int(p_cfg.get("decision_head_layers", 2)),
        )
        self.pack_varlen = bool(p_cfg.get("pack_variable_length", False))

    def _select_mixed_tokens(
        self,
        fine_grid: Any,
        coarse_grid: Any,
        split_probs: Any,
        rho: float,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """Assemble mixed-resolution tokens matching target budget `rho`."""
        bsz, d_dim, h_c, w_c = coarse_grid.shape
        n_coarse = h_c * w_c
        coarse_flat = coarse_grid.flatten(2).transpose(1, 2)  # [B, N_c, D]
        # Reshape fine [B, D, 2*h_c, 2*w_c] -> [B, N_c, 4, D]
        fine_grouped = (
            fine_grid.reshape(bsz, d_dim, h_c, 2, w_c, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(bsz, n_coarse, 4, d_dim)
        )

        # Each split replaces 1 coarse token (k=4) with 4 fine tokens (k=1): delta = +3 tokens.
        target_tokens = max(n_coarse, min(n_coarse * 4, int(round(rho * self.base_num_tokens))))
        num_splits = max(0, min(n_coarse, int(round((target_tokens - n_coarse) / 3.0))))

        out_tokens_list = []
        out_area_list = []
        for b in range(bsz):
            probs_b = split_probs[b]  # [N_c]
            if num_splits > 0:
                top_idx = torch.topk(probs_b, k=num_splits, largest=True).indices
                split_mask = torch.zeros(n_coarse, dtype=torch.bool, device=probs_b.device)
                split_mask[top_idx] = True
            else:
                split_mask = torch.zeros(n_coarse, dtype=torch.bool, device=probs_b.device)

            kept_coarse = coarse_flat[b][~split_mask]  # [N_keep, D]
            kept_coarse_area = torch.full(
                (kept_coarse.shape[0],), 4, dtype=torch.long, device=probs_b.device
            )

            split_fine = fine_grouped[b][split_mask].reshape(-1, d_dim)  # [4*num_splits, D]
            split_fine_area = torch.ones(
                (split_fine.shape[0],), dtype=torch.long, device=probs_b.device
            )

            out_tokens_list.append(torch.cat([kept_coarse, split_fine], dim=0))
            out_area_list.append(torch.cat([kept_coarse_area, split_fine_area], dim=0))

        extra: Dict[str, Any] = {"num_splits_per_frame": num_splits, "n_coarse": n_coarse}
        if self.pack_varlen:
            packed_t, packed_k, cu_seqlens, max_seqlen = pack_variable_length_tokens(
                out_tokens_list, out_area_list
            )
            extra["cu_seqlens"] = cu_seqlens
            extra["max_seqlen"] = max_seqlen
            return packed_t, packed_k, extra

        tokens = torch.stack(out_tokens_list, dim=0)
        area_k = torch.stack(out_area_list, dim=0)
        return tokens, area_k, extra

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any],
        rho: float = 0.70,
        corridor_mask: Optional[Any] = None,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        t0 = time.perf_counter()
        if images.ndim == 5:
            # Merge multi-tile input along width for stub geometry
            bsz, num_tiles, ch, h, w = images.shape
            x = images.permute(0, 2, 3, 1, 4).reshape(bsz, ch, h, num_tiles * w)
        else:
            x = images
            bsz = x.shape[0]

        # Ensure dimensions divisible by 28
        h_pad = (28 - x.shape[-2] % 28) % 28
        w_pad = (28 - x.shape[-1] % 28) % 28
        if h_pad or w_pad:
            x = torch.nn.functional.pad(x, (0, w_pad, 0, h_pad))

        t_patch_start = time.perf_counter()
        coarse_grid = self.coarse_proj(x)
        fine_grid = self.fine_proj(x)
        coarse_flat = coarse_grid.flatten(2).transpose(1, 2)

        v_ego = ego_state[:, 0] / 30.0 if (ego_state is not None and ego_state.ndim >= 2) else None
        split_probs = self.decision_head(
            coarse_flat,
            rho=float(rho),
            v_ego=v_ego,
            corridor_mask=corridor_mask,
        )
        tokens, area_k, pack_info = self._select_mixed_tokens(
            fine_grid=fine_grid,
            coarse_grid=coarse_grid,
            split_probs=split_probs,
            rho=float(rho),
        )
        t_patch_ms = (time.perf_counter() - t_patch_start) * 1000.0

        # Placeholder ViT pass timing (Member 2 plugs in InternViT-300M varlen blocks here)
        t_vit_start = time.perf_counter()
        tokens = tokens * (1.0 / math.sqrt(1.0))
        t_vit_ms = (time.perf_counter() - t_vit_start) * 1000.0

        num_tokens = int(tokens.shape[0] // bsz) if tokens.ndim == 2 else int(tokens.shape[1])
        aux_timing: Dict[str, Any] = {
            "method": self.method_name,
            "t_patch_ms": t_patch_ms,
            "t_vit_ms": t_vit_ms,
            "t_total_ms": (time.perf_counter() - t0) * 1000.0,
            "num_tokens": num_tokens,
            "target_rho": float(rho),
            "effective_rho": float(num_tokens) / float(self.base_num_tokens),
            "mean_split_prob": float(split_probs.mean().item()),
            "split_probs": split_probs,
            **pack_info,
        }
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)
