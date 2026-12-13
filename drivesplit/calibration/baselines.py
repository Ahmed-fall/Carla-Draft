"""Member 4: Matched-Budget Visual Compression Baselines (APT, LoFi, ToMe).

All three baselines conform to Integration Rule 1:
    forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

from drivesplit.interfaces import BaseVisionModule, VisionOutput
from drivesplit.registry import register_vision_module
from drivesplit.vision.vanilla import VanillaSimLingoVision

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


class _MatchedBudgetBaselineBase(BaseVisionModule):
    """Shared scaffolding for Member 4's matched-budget baselines."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.dense_encoder = VanillaSimLingoVision(cfg)

    def _target_k(self, total_n: int, rho: float) -> int:
        return max(1, min(total_n, int(round(float(rho) * float(self.base_num_tokens)))))


@register_vision_module("apt")
class APTVisionBaseline(_MatchedBudgetBaselineBase):
    """APT (Pixel-Entropy Adaptive Patch Tokenization) baseline stub.

    Member 4 TODO: Replace patch-variance proxy with true local pixel-entropy
    scoring on the input image before InternViT encoding.
    """

    method_name = "apt"

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any],
        rho: float = 0.50,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        t0 = time.perf_counter()
        dense_tokens, _, dense_aux = self.dense_encoder(images, ego_state, target_points, rho=1.0)
        bsz, n_tok, _ = dense_tokens.shape
        k_keep = self._target_k(n_tok, rho)

        # Stub scoring: token feature variance as fast proxy until M4 plugs in pixel entropy
        scores = dense_tokens.var(dim=-1)  # [B, N]
        top_idx = torch.topk(scores, k=k_keep, dim=-1).indices
        top_idx, _ = torch.sort(top_idx, dim=-1)
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, dense_tokens.shape[-1])
        tokens = torch.gather(dense_tokens, dim=1, index=gather_idx)
        area_k = torch.ones((bsz, k_keep), dtype=torch.long, device=tokens.device)

        aux_timing = {
            **dense_aux,
            "method": self.method_name,
            "t_total_ms": (time.perf_counter() - t0) * 1000.0,
            "num_tokens": int(k_keep),
            "target_rho": float(rho),
            "effective_rho": float(k_keep) / float(self.base_num_tokens),
        }
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)


@register_vision_module("lofi")
class LoFiVisionBaseline(_MatchedBudgetBaselineBase):
    """LoFi / SVD-Prune (Post-ViT Leverage-Score Pruning) baseline stub.

    Member 4 TODO: Hook full InternViT-300M output and prune via top-r SVD
    statistical leverage scores before Qwen2-0.5B prefill.
    """

    method_name = "lofi"

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any],
        rho: float = 0.50,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        t0 = time.perf_counter()
        dense_tokens, _, dense_aux = self.dense_encoder(images, ego_state, target_points, rho=1.0)
        bsz, n_tok, _ = dense_tokens.shape
        k_keep = self._target_k(n_tok, rho)
        rank = min(
            int(self.cfg.get("calibration", {}).get("baselines", {}).get("lofi_svd_rank", 16)),
            n_tok,
            dense_tokens.shape[-1],
        )

        # Approximate leverage scores via truncated SVD of token matrix
        kept_list = []
        for b in range(bsz):
            u, _, _ = torch.linalg.svd(dense_tokens[b].float(), full_matrices=False)
            u_r = u[:, :rank]
            leverage = (u_r * u_r).sum(dim=-1)
            idx = torch.topk(leverage, k=k_keep).indices
            idx, _ = torch.sort(idx)
            kept_list.append(dense_tokens[b, idx])
        tokens = torch.stack(kept_list, dim=0)
        area_k = torch.ones((bsz, k_keep), dtype=torch.long, device=tokens.device)

        aux_timing = {
            **dense_aux,
            "method": self.method_name,
            "t_total_ms": (time.perf_counter() - t0) * 1000.0,
            "num_tokens": int(k_keep),
            "target_rho": float(rho),
            "effective_rho": float(k_keep) / float(self.base_num_tokens),
        }
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)


@register_vision_module("tome")
class ToMeVisionBaseline(_MatchedBudgetBaselineBase):
    """ToMe (Token Merging) baseline stub tracking merged token area `area_k`.

    Member 4 TODO: Insert bipartite soft-matching token merging inside InternViT
    transformer blocks with exact merged-cluster size tracking in `area_k`.
    """

    method_name = "tome"

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any],
        rho: float = 0.50,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        t0 = time.perf_counter()
        dense_tokens, _, dense_aux = self.dense_encoder(images, ego_state, target_points, rho=1.0)
        bsz, n_tok, d_dim = dense_tokens.shape
        k_keep = self._target_k(n_tok, rho)

        # Stub: pair-merge adjacent tokens until matching budget, tracking merged counts in area_k
        if k_keep >= n_tok:
            tokens = dense_tokens
            area_k = torch.ones((bsz, n_tok), dtype=torch.long, device=tokens.device)
        else:
            stride = max(1, n_tok // k_keep)
            num_chunks = k_keep
            chunks = torch.chunk(dense_tokens, chunks=num_chunks, dim=1)
            merged_tokens = [c.mean(dim=1, keepdim=True) for c in chunks]
            merged_areas = [
                torch.full((bsz, 1), c.shape[1], dtype=torch.long, device=dense_tokens.device)
                for c in chunks
            ]
            tokens = torch.cat(merged_tokens, dim=1)
            area_k = torch.cat(merged_areas, dim=1)
            _ = stride

        actual_k = int(tokens.shape[1])
        aux_timing = {
            **dense_aux,
            "method": self.method_name,
            "t_total_ms": (time.perf_counter() - t0) * 1000.0,
            "num_tokens": actual_k,
            "target_rho": float(rho),
            "effective_rho": float(actual_k) / float(self.base_num_tokens),
        }
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)
