"""Member 4: Matched-Budget Visual Compression Baselines (APT, LoFi, ToMe).

All three baselines conform to Integration Rule 1:
    forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)

Selection is computed by the same reduction functions as the SimLingo adapters
(``drivesplit.calibration.reduction``), applied per batch item to the dense tokens split into two tiles.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

from drivesplit.calibration.reduction import Reduction, apt_reduce, lofi_reduce, tome_reduce
from drivesplit.interfaces import BaseVisionModule, VisionOutput
from drivesplit.registry import register_vision_module
from drivesplit.vision.vanilla import VanillaSimLingoVision

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore

_N_TILES = 2
_APT_TILE_SIZE = 448


class _MatchedBudgetBaselineBase(BaseVisionModule):
    """Shared scaffolding: dense tokens -> per-item [2, N/2, C] tiles -> shared reduction."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.dense_encoder = VanillaSimLingoVision(cfg)

    def _baseline_param(self, key: str) -> Any:
        try:
            return self.cfg["calibration"]["baselines"][key]
        except KeyError as exc:
            raise KeyError(f"config is missing calibration.baselines.{key}") from exc

    def _reduce(self, feats: Any, tiles: Optional[Any], rho: float) -> Reduction:
        raise NotImplementedError

    def _tiles(self, images: Any) -> Optional[Any]:
        return None

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any],
        rho: float = 0.50,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        t0 = time.perf_counter()
        dense_tokens, _, dense_aux = self.dense_encoder(images, ego_state, target_points, rho=1.0)
        bsz, n_tok, dim = dense_tokens.shape
        per_tile = n_tok // _N_TILES
        grid = math.isqrt(per_tile)
        if n_tok % _N_TILES or grid * grid != per_tile or grid % 2:
            raise ValueError(
                f"{n_tok} dense tokens do not split into {_N_TILES} tiles with an even square grid"
            )
        tiles = self._tiles(images)
        reds = [
            self._reduce(dense_tokens[b].reshape(_N_TILES, per_tile, dim), None if tiles is None else tiles[b], rho)
            for b in range(bsz)
        ]
        tokens = torch.stack([r.tokens for r in reds], dim=0)
        area_k = torch.stack([r.area_k for r in reds], dim=0)
        n_kept = int(tokens.shape[1])
        aux_timing = {
            **dense_aux,
            "method": self.method_name,
            "t_total_ms": (time.perf_counter() - t0) * 1000.0,
            "num_tokens": n_kept,
            "target_rho": float(rho),
            "effective_rho": float(n_kept) / float(self.base_num_tokens),
        }
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)


@register_vision_module("apt")
class APTVisionBaseline(_MatchedBudgetBaselineBase):
    """APT: merge the lowest-pixel-entropy 2x2 token blocks (``apt_reduce``)."""

    method_name = "apt"

    def _tiles(self, images: Any) -> Any:
        if images.ndim == 5:
            return images
        if images.ndim != 4:
            raise ValueError(f"images must be [B, 2, 3, H, W] or [B, 3, H, W], got {tuple(images.shape)}")
        half = images.shape[-1] // 2
        halves = torch.stack([images[..., :half], images[..., half:]], dim=1)  # [B, 2, 3, H, W/2]
        bsz = images.shape[0]
        resized = F.interpolate(
            halves.flatten(0, 1), size=(_APT_TILE_SIZE, _APT_TILE_SIZE), mode="bilinear", align_corners=False
        )
        return resized.reshape(bsz, _N_TILES, *resized.shape[1:])

    def _reduce(self, feats: Any, tiles: Any, rho: float) -> Reduction:
        return apt_reduce(feats, tiles, rho, int(self._baseline_param("apt_entropy_bins")))


@register_vision_module("lofi")
class LoFiVisionBaseline(_MatchedBudgetBaselineBase):
    """LoFi: keep the tokens with the highest rank-r SVD leverage score (``lofi_reduce``)."""

    method_name = "lofi"

    def _reduce(self, feats: Any, tiles: Any, rho: float) -> Reduction:
        return lofi_reduce(feats, rho, int(self._baseline_param("lofi_svd_rank")))


@register_vision_module("tome")
class ToMeVisionBaseline(_MatchedBudgetBaselineBase):
    """ToMe: post-ViT bipartite soft matching, exact merged-cluster sizes in ``area_k`` (``tome_reduce``)."""

    method_name = "tome"

    def _reduce(self, feats: Any, tiles: Any, rho: float) -> Reduction:
        return tome_reduce(feats, rho)
