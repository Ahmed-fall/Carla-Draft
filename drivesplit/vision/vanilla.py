"""Vanilla 512-token SimLingo Vision Baseline (Reference Implementation).

Conforms to Integration Rule 1:
    forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

from drivesplit.interfaces import BaseVisionModule, VisionOutput
from drivesplit.registry import register_vision_module

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


@register_vision_module("vanilla")
class VanillaSimLingoVision(BaseVisionModule):
    """Dense 512-token baseline vision module (all tokens fine, area_k = 1).

    In full SimLingo integration, attach InternViT-300M as `self.vit_backbone`.
    When `vit_backbone` is None (unit/interface tests), uses a lightweight
    adaptive pooled projection preserving exact `[B, 512, D]` token geometry.
    """

    method_name = "vanilla"

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        vit_backbone: Optional[Any] = None,
    ) -> None:
        super().__init__(cfg)
        self.vit_backbone = vit_backbone
        if nn is not None and vit_backbone is None:
            self.patch_proj = nn.Conv2d(3, self.embed_dim, kernel_size=14, stride=14)
        else:
            self.patch_proj = None

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any],
        rho: float = 1.0,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        if torch is None:
            raise RuntimeError("PyTorch is required to execute VanillaSimLingoVision.forward().")

        t0 = time.perf_counter()
        if images.ndim == 5:
            # Tiled input [B, T, C, H, W] -> flatten tiles into batch for ViT
            bsz, num_tiles, ch, h, w = images.shape
            x = images.reshape(bsz * num_tiles, ch, h, w)
        else:
            bsz = images.shape[0]
            num_tiles = 1
            x = images

        t_patch_start = time.perf_counter()
        if self.vit_backbone is not None:
            vit_out = self.vit_backbone(x)
            tokens = vit_out.last_hidden_state if hasattr(vit_out, "last_hidden_state") else vit_out
            tokens = tokens.reshape(bsz, -1, tokens.shape[-1])
            t_patch_ms = 0.0
            t_vit_ms = (time.perf_counter() - t_patch_start) * 1000.0
        else:
            feat = self.patch_proj(x)  # [B*T, D, H', W']
            t_patch_ms = (time.perf_counter() - t_patch_start) * 1000.0
            t_vit_start = time.perf_counter()
            feat = feat.flatten(2).transpose(1, 2)  # [B*T, N_tile, D]
            tokens = feat.reshape(bsz, -1, self.embed_dim)
            if tokens.shape[1] != self.base_num_tokens:
                tokens = torch.nn.functional.interpolate(
                    tokens.transpose(1, 2),
                    size=self.base_num_tokens,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)
            t_vit_ms = (time.perf_counter() - t_vit_start) * 1000.0

        num_tokens = tokens.shape[1]
        area_k = torch.ones((bsz, num_tokens), dtype=torch.long, device=tokens.device)
        aux_timing: Dict[str, Any] = {
            "method": self.method_name,
            "t_patch_ms": t_patch_ms,
            "t_vit_ms": t_vit_ms,
            "t_total_ms": (time.perf_counter() - t0) * 1000.0,
            "num_tokens": int(num_tokens),
            "target_rho": float(rho),
            "effective_rho": float(num_tokens) / float(self.base_num_tokens),
            "num_tiles": int(num_tiles),
        }
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)
