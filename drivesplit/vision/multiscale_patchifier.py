"""Member 2: Multi-Scale Adaptive Patchifier & Pre-ViT SPLIT (Batch 2).

Implements the shared interface:
    forward(images, ego_state, nav: NavInput, rho) -> (tokens, area_k, aux_timing)

Batch 2 adds deterministic adaptive token selection over 56/28/14 quadtree scales.
It does NOT implement FlashAttention kernel integration, warm-start training, or
M2 metrics (later batches / M6).

Notes:
- 14/28/56 embedding construction is available in `multiscale_embeddings.py` (Batch 1).
- This module keeps a lightweight fallback projection path for interface tests when
  no pretrained InternViT embedder/backbone is provided.
- rho is consumed from caller input (M3 owns policy/rho generation).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from drivesplit.interfaces import BaseVisionModule, VisionOutput
from drivesplit.registry import register_vision_module
from drivesplit.vision.selection import (
    select_multiscale_quadtree,
    select_multiscale_quadtree_faithful_budgeted,
    select_multiscale_quadtree_sequential,
)
from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT
from drivesplit.vision.sparse_encoder import (
    build_sparse_positional_embeddings,
    can_use_dense_pixel_shuffle,
    project_mixed_scale_tokens,
    project_sparse_tokens_guarded,
    run_internvit_encoder_persample,
)
from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter, Patch56ToMLP1Adapter, SparseProjectionAdapter

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


def _count_parameters(module: Any) -> int:
    return int(sum(p.numel() for p in module.parameters()))


class _StageRecorder:
    """Low-overhead stage recorder; CUDA events are resolved after one caller sync."""

    def __init__(self, device: Any) -> None:
        self.cpu: Dict[str, float] = {}
        self._cpu_start: Dict[str, float] = {}
        self._events: Dict[str, Tuple[Any, Any]] = {}
        self.device = device

    def begin(self, name: str) -> None:
        now = time.perf_counter()
        self._cpu_start[name] = now
        if torch is not None and torch.cuda.is_available() and getattr(self.device, "type", str(self.device)) == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self._events[name] = (start, None)

    def end(self, name: str) -> None:
        start_cpu = self._cpu_start.pop(name, None)
        if start_cpu is not None:
            self.cpu[name] = (time.perf_counter() - start_cpu) * 1000.0
        if name in self._events:
            start, _ = self._events[name]
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._events[name] = (start, end)

    def gpu_results(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name, (start, end) in self._events.items():
            if end is not None:
                try:
                    out[name] = float(start.elapsed_time(end))
                except RuntimeError:
                    # The external caller resolves these after its existing
                    # synchronization point; never add a sync just for stats.
                    pass
        return out


class PackedVariableLengthTokens(NamedTuple):
    """Packed variable-length token batch (FlashAttention-varlen ready metadata).

    `cu_seqlens` is int32 on the same device as tokens, with shape [B+1] and
    values [0, n0, n0+n1, ..., sum_n].
    """

    tokens: Any                 # [sum_N, D]
    area_k: Any                 # [sum_N]
    token_patch_size: Any       # [sum_N]
    token_row: Any              # [sum_N]
    token_col: Any              # [sum_N]
    token_height: Any           # [sum_N]
    token_width: Any            # [sum_N]
    cu_seqlens: Any             # [B+1], int32
    max_seqlen: int
    sample_lengths: Tuple[int, ...]


def _as_1d_meta_tensor(value: Any, *, length: int, name: str, device: Any) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for pack_variable_length_tokens.")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}.")
    if value.ndim != 1:
        raise ValueError(f"{name} must be 1D [N], got shape {tuple(value.shape)}.")
    if int(value.shape[0]) != int(length):
        raise ValueError(f"{name} length {int(value.shape[0])} does not match token length {length}.")
    return value.to(device=device)


def pack_variable_length_tokens(
    token_list: List[Any],
    area_list: List[Any],
    token_patch_size_list: Optional[List[Any]] = None,
    token_row_list: Optional[List[Any]] = None,
    token_col_list: Optional[List[Any]] = None,
    token_height_list: Optional[List[Any]] = None,
    token_width_list: Optional[List[Any]] = None,
) -> PackedVariableLengthTokens:
    """Pack variable-length per-sample token sequences with complete metadata.

    Returns a PackedVariableLengthTokens named tuple with packed tensors in the
    exact concatenation order of the input lists, plus cu_seqlens/max_seqlen.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for pack_variable_length_tokens.")
    if not isinstance(token_list, list) or not isinstance(area_list, list):
        raise TypeError("token_list and area_list must be lists of per-sample tensors.")
    if len(token_list) != len(area_list):
        raise ValueError("token_list and area_list must have the same number of samples.")
    if len(token_list) == 0:
        raise ValueError("token_list must contain at least one sample.")

    def _normalize_optional(name: str, values: Optional[List[Any]]) -> List[Any]:
        if values is None:
            return [torch.zeros((int(t.shape[0]),), dtype=torch.long, device=t.device) for t in token_list]
        if not isinstance(values, list) or len(values) != len(token_list):
            raise ValueError(f"{name} must be a list with the same number of samples as token_list.")
        return values

    token_patch_size_list = _normalize_optional("token_patch_size_list", token_patch_size_list)
    token_row_list = _normalize_optional("token_row_list", token_row_list)
    token_col_list = _normalize_optional("token_col_list", token_col_list)
    token_height_list = _normalize_optional("token_height_list", token_height_list)
    token_width_list = _normalize_optional("token_width_list", token_width_list)

    lengths: List[int] = []
    tokens_norm: List[Any] = []
    area_norm: List[Any] = []
    ps_norm: List[Any] = []
    row_norm: List[Any] = []
    col_norm: List[Any] = []
    h_norm: List[Any] = []
    w_norm: List[Any] = []
    device = token_list[0].device
    for i, t in enumerate(token_list):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"token_list[{i}] must be a 2D tensor [N,D], got {type(t).__name__} with shape {getattr(t, 'shape', None)}.")
        n = int(t.shape[0])
        lengths.append(n)
        t = t.to(device=device)
        tokens_norm.append(t)
        area_norm.append(_as_1d_meta_tensor(area_list[i], length=n, name=f"area_list[{i}]", device=device))
        ps_norm.append(_as_1d_meta_tensor(token_patch_size_list[i], length=n, name=f"token_patch_size_list[{i}]", device=device))
        row_norm.append(_as_1d_meta_tensor(token_row_list[i], length=n, name=f"token_row_list[{i}]", device=device))
        col_norm.append(_as_1d_meta_tensor(token_col_list[i], length=n, name=f"token_col_list[{i}]", device=device))
        h_norm.append(_as_1d_meta_tensor(token_height_list[i], length=n, name=f"token_height_list[{i}]", device=device))
        w_norm.append(_as_1d_meta_tensor(token_width_list[i], length=n, name=f"token_width_list[{i}]", device=device))

    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    packed_tokens = torch.cat(tokens_norm, dim=0)
    packed_area_k = torch.cat(area_norm, dim=0)
    packed_ps = torch.cat(ps_norm, dim=0)
    packed_row = torch.cat(row_norm, dim=0)
    packed_col = torch.cat(col_norm, dim=0)
    packed_h = torch.cat(h_norm, dim=0)
    packed_w = torch.cat(w_norm, dim=0)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=packed_tokens.device)
    return PackedVariableLengthTokens(
        tokens=packed_tokens,
        area_k=packed_area_k,
        token_patch_size=packed_ps,
        token_row=packed_row,
        token_col=packed_col,
        token_height=packed_h,
        token_width=packed_w,
        cu_seqlens=cu_seqlens,
        max_seqlen=max(lengths),
        sample_lengths=tuple(lengths),
    )


class SplitDecisionHead(nn.Module if nn is not None else object):  # type: ignore[misc]
    """~1.1M-parameter cross-attention decision head predicting per-region split/merge scores.

    Conditioned on:
      - region visual tokens/features `[B, N_region, D]`
      - runtime budget `rho` scalar
      - optional kinematic conditioning `(v_ego, corridor_prior)` supplied by caller

    The same head can be applied at different quadtree levels (56 or 28 regions).

    Parameter budget (default config, in_dim=1024, head_dim=192, heads=4, layers=2, ff=2*head_dim):
      in_proj: 196,800 | cond_mlp: 37,824 | decoder(2 layers): 891,264 | out_head: 193
      total = 1,126,081 (~1.13M). FFN expansion is 2x (not 4x) to stay near the ~1.1M target
      while preserving the 2-layer/4-head cross-attention structure.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        head_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_mult: int = 2,
    ) -> None:
        if nn is None:
            raise RuntimeError("PyTorch is required to instantiate SplitDecisionHead.")
        super().__init__()
        self.in_dim = int(in_dim)
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.ff_mult = int(ff_mult)
        self.in_proj = nn.Linear(in_dim, head_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(3, head_dim),  # [rho, v_ego_norm, corridor_prior]
            nn.GELU(),
            nn.Linear(head_dim, head_dim),
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=head_dim,
            nhead=num_heads,
            dim_feedforward=head_dim * self.ff_mult,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.cross_attn = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.out_head = nn.Linear(head_dim, 1)

    def parameter_count(self) -> int:
        return _count_parameters(self)

    def forward(
        self,
        coarse_tokens: Any,
        rho: float,
        v_ego: Optional[Any] = None,
        corridor_mask: Optional[Any] = None,
    ) -> Any:
        """Return probabilities/scores `p_i` in `(0, 1)` with shape `[B, N_region]`."""
        if coarse_tokens.ndim != 3:
            raise ValueError(f"coarse_tokens must be [B,N,D], got {tuple(coarse_tokens.shape)}")
        bsz, n_regions, _ = coarse_tokens.shape
        device = coarse_tokens.device
        compute_dtype = self.in_proj.weight.dtype

        x = self.in_proj(coarse_tokens.to(dtype=compute_dtype))  # [B, N, head_dim]
        rho_t = torch.full((bsz, n_regions, 1), float(rho), device=device, dtype=compute_dtype)
        if v_ego is None:
            v_t = torch.zeros((bsz, n_regions, 1), device=device, dtype=compute_dtype)
        else:
            v_t = torch.as_tensor(v_ego, device=device, dtype=compute_dtype).reshape(bsz, 1, 1).expand(bsz, n_regions, 1)

        if corridor_mask is None:
            c_t = torch.zeros((bsz, n_regions, 1), device=device, dtype=compute_dtype)
        else:
            c_t = torch.as_tensor(corridor_mask, device=device, dtype=compute_dtype)
            if c_t.ndim == 1:
                c_t = c_t.unsqueeze(0)
            if c_t.shape != (bsz, n_regions):
                # Best-effort reshape for flattened masks; caller is responsible for matching region order.
                c_t = c_t.reshape(bsz, n_regions)
            c_t = c_t.reshape(bsz, n_regions, 1)

        cond_tokens = self.cond_mlp(torch.cat([rho_t, v_t, c_t], dim=-1))
        h = self.cross_attn(tgt=x, memory=cond_tokens)
        logits = self.out_head(h).squeeze(-1)
        return torch.sigmoid(logits)


@register_vision_module("split")
class MultiScaleSplitVision(BaseVisionModule):
    """M2 multi-scale split/merge vision module (Batch 2 selection logic).

    Default fallback path uses lightweight random conv projections for interface tests.
    Real pretrained embedding integration can be supplied via `embedder` (Batch 1
    InternViTMultiScalePatchEmbedder) and/or a real backbone in later batches.
    """

    method_name = "split"

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        *,
        embedder: Optional[Any] = None,
        vision_model: Optional[Any] = None,
        mlp1: Optional[Any] = None,
        sparse_projection_adapter: Optional[Any] = None,
        patch28_mlp1_adapter: Optional[Any] = None,
        patch56_mlp1_adapter: Optional[Any] = None,
    ) -> None:
        super().__init__(cfg)
        if nn is None:
            raise RuntimeError("PyTorch is required to instantiate MultiScaleSplitVision.")

        p_cfg = self.cfg.get("patchifier", {})
        self.embedder = embedder
        self.vision_model = vision_model
        self.mlp1 = mlp1
        # Fallback projections (test/interface path only). Not pretrained InternViT weights.
        self.fine_proj = nn.Conv2d(3, self.embed_dim, kernel_size=14, stride=14)
        self.coarse_proj = nn.Conv2d(3, self.embed_dim, kernel_size=28, stride=28)
        self.super_coarse_proj = nn.Conv2d(3, self.embed_dim, kernel_size=56, stride=56)

        # Explicit architecture selection (Phase A). Defaults preserve legacy behavior.
        self.decision_head_arch = str(p_cfg.get("decision_head_arch", "legacy_global"))
        self.selection_mode = str(p_cfg.get("selection_mode", "legacy_budgeted_topk"))
        self.embedding_mode = str(p_cfg.get("embedding_mode", "legacy_derived_conv"))
        self.decision_head_use_driving_context = bool(p_cfg.get("decision_head_use_driving_context", False))
        valid_arch = {"legacy_global", "split_faithful"}
        valid_sel = {"legacy_budgeted_topk", "sequential_split_p_gt_0_5", "faithful_budgeted_quadtree"}
        valid_emb = {"legacy_derived_conv", "apt_dual_path"}
        if self.decision_head_arch not in valid_arch:
            raise ValueError(f"Unsupported decision_head_arch={self.decision_head_arch!r}. Expected one of {sorted(valid_arch)}")
        if self.selection_mode not in valid_sel:
            raise ValueError(f"Unsupported selection_mode={self.selection_mode!r}. Expected one of {sorted(valid_sel)}")
        if self.embedding_mode not in valid_emb:
            raise ValueError(f"Unsupported embedding_mode={self.embedding_mode!r}. Expected one of {sorted(valid_emb)}")

        # Legacy head (preserved for old checkpoints/default path).
        self.decision_head = SplitDecisionHead(
            in_dim=self.embed_dim,
            head_dim=int(p_cfg.get("decision_head_dim", 192)),
            num_heads=int(p_cfg.get("decision_head_heads", 4)),
            num_layers=int(p_cfg.get("decision_head_layers", 2)),
        )
        # Faithful SPLIT head (opt-in). Baseline independent of rho/v_ego/corridor.
        # preset can be used to target plan parameter budget (e.g. "plan_1m" ~1.05M for 1024-d).
        split_preset = p_cfg.get("decision_head_split_preset", None)
        split_mlp_dim = p_cfg.get("decision_head_split_mlp_dim", None)
        split_attn_dim = p_cfg.get("decision_head_split_attn_dim", None)
        # Preserve legacy default (embed_dim) when no preset and no explicit dims provided.
        if split_preset in (None, "", "default", "legacy"):
            if split_mlp_dim is None:
                split_mlp_dim = self.embed_dim
            if split_attn_dim is None:
                split_attn_dim = self.embed_dim
        self.decision_head_split = SplitDecisionHeadSPLIT(
            embed_dim=self.embed_dim,
            num_heads=int(p_cfg.get("decision_head_heads", 4)),
            mlp_hidden_dim=None if split_mlp_dim is None else int(split_mlp_dim),
            dropout=float(p_cfg.get("decision_head_dropout", 0.0)),
            use_driving_context=self.decision_head_use_driving_context,
            context_dim=int(p_cfg.get("decision_head_context_dim", 3)),
            attn_proj_dim=None if split_attn_dim is None else int(split_attn_dim),
            preset=split_preset,
        )
        self.pack_varlen = bool(p_cfg.get("pack_variable_length", False))
        # Inference-only implementation optimizations.  The reference paths
        # remain available for ablation and compatibility tests.
        self.optimized_inference = bool(p_cfg.get("optimized_inference", False))
        self.optimized_embedding = bool(p_cfg.get("optimized_embedding", self.optimized_inference))
        self.optimized_selection = bool(p_cfg.get("optimized_selection", self.optimized_inference))
        self.optimized_positional = bool(p_cfg.get("optimized_positional", self.optimized_inference))
        self.optimized_projection = bool(p_cfg.get("optimized_projection", self.optimized_inference))
        self.stage_timing = bool(p_cfg.get("stage_timing", False))
        self._drivesplit_pos_cache: Dict[Any, Any] = {}
        # Explicit opt-in only. Default preserves existing behavior.
        self.use_pretrained_sparse_encoder = bool(p_cfg.get("use_pretrained_sparse_encoder", False))
        # Phase 4: when True, expose projected 896-d LLM-ready tokens as VisionOutput.tokens (if available).
        # Default False preserves existing hidden-state contract for M2 consumers.
        self.return_projected_tokens = bool(p_cfg.get("return_projected_tokens", False))
        # Experimental opt-in only. Default preserves existing 1024-d output contract.
        self.use_sparse_projection_adapter = bool(p_cfg.get("use_sparse_projection_adapter", False))
        # New opt-in: Patch-28 [B,256,1024] -> learned adapter [B,256,4096] -> frozen mlp1 -> [B,256,896].
        # Disabled by default; restricted to fixed Patch-28/rho=1.0 case.
        self.use_patch28_mlp1_adapter = bool(p_cfg.get("use_patch28_mlp1_adapter", False))
        # New opt-in: mixed 14px+28px projection. 14px groups use exact dense-equivalent
        # assembly + frozen MLP1; 28px groups use learned Patch28ToMLP1Adapter + frozen MLP1.
        # 56px is explicitly rejected. Default False; does not affect fixed all-28 path.
        self.use_patch28_mixed_scale_adapter = bool(p_cfg.get("use_patch28_mixed_scale_adapter", False))
        self.allow_patch56 = bool(p_cfg.get("allow_patch56", True))
        self.select_layer = int(p_cfg.get("select_layer", -1))
        self.sparse_projection_adapter = sparse_projection_adapter
        if self.sparse_projection_adapter is None and self.use_sparse_projection_adapter:
            adapter_in_dim = int(p_cfg.get("sparse_projection_adapter_in_dim", self.embed_dim))
            adapter_out_dim = int(p_cfg.get("sparse_projection_adapter_out_dim", 896))
            self.sparse_projection_adapter = SparseProjectionAdapter(
                in_dim=adapter_in_dim,
                out_dim=adapter_out_dim,
            )
        self.patch28_mlp1_adapter = patch28_mlp1_adapter
        if self.patch28_mlp1_adapter is None and (self.use_patch28_mlp1_adapter or self.use_patch28_mixed_scale_adapter):
            patch28_in_dim = int(p_cfg.get("patch28_mlp1_adapter_in_dim", self.embed_dim))
            patch28_out_dim = int(p_cfg.get("patch28_mlp1_adapter_out_dim", self.embed_dim * 4))
            self.patch28_mlp1_adapter = Patch28ToMLP1Adapter(
                in_dim=patch28_in_dim,
                out_dim=patch28_out_dim,
            )
        # Optional learned 56px adapter for mixed 14/28/56 projection (opt-in, non-dense-equivalent).
        # Only constructed when explicitly requested or passed in.
        self.use_patch56_mixed_scale_adapter = bool(p_cfg.get("use_patch56_mixed_scale_adapter", False))
        self.patch56_mlp1_adapter = patch56_mlp1_adapter
        if self.patch56_mlp1_adapter is None and self.use_patch56_mixed_scale_adapter:
            patch56_in_dim = int(p_cfg.get("patch56_mlp1_adapter_in_dim", self.embed_dim))
            patch56_group_out_dim = int(p_cfg.get("patch56_mlp1_adapter_group_out_dim", self.embed_dim * 4))
            self.patch56_mlp1_adapter = Patch56ToMLP1Adapter(
                in_dim=patch56_in_dim,
                group_out_dim=patch56_group_out_dim,
            )

    def _prepare_image(self, images: Any) -> Any:
        if images.ndim == 5:
            bsz, num_tiles, ch, h, w = images.shape
            # Keep legacy fallback layout for existing interface tests.
            x = images.permute(0, 2, 3, 1, 4).reshape(bsz, ch, h, num_tiles * w)
        elif images.ndim == 4:
            x = images
        else:
            raise ValueError(f"images must be 4D or 5D, got shape {tuple(images.shape)}")

        # Pad to /56 so 56/28/14 quadtree levels align.
        h_pad = (56 - x.shape[-2] % 56) % 56
        w_pad = (56 - x.shape[-1] % 56) % 56
        if h_pad or w_pad:
            x = torch.nn.functional.pad(x, (0, w_pad, 0, h_pad))
        return x

    def _fallback_multiscale_tokens(self, x: Any) -> Tuple[Any, Any, Any, Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
        fine_grid = self.fine_proj(x)          # [B,D,H14,W14]
        coarse_grid = self.coarse_proj(x)      # [B,D,H28,W28]
        super_grid = self.super_coarse_proj(x) # [B,D,H56,W56]

        fine = fine_grid.flatten(2).transpose(1, 2)
        coarse = coarse_grid.flatten(2).transpose(1, 2)
        super_t = super_grid.flatten(2).transpose(1, 2)
        fine_hw = (int(fine_grid.shape[-2]), int(fine_grid.shape[-1]))
        coarse_hw = (int(coarse_grid.shape[-2]), int(coarse_grid.shape[-1]))
        super_hw = (int(super_grid.shape[-2]), int(super_grid.shape[-1]))
        return fine, coarse, super_t, fine_hw, coarse_hw, super_hw

    def _embed_multiscale_tokens(self, x: Any) -> Tuple[Any, Any, Any, Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
        if self.embedder is None:
            return self._fallback_multiscale_tokens(x)
        # Explicit embedding mode plumbing (Phase A). Default legacy.
        mode = getattr(self, "embedding_mode", "legacy_derived_conv")
        # Only patch embeddings are needed here: CLS and positional embeddings
        # are added once after selection by the sparse encoder.  Calling the
        # full forward_embeddings method used to construct and discard three
        # complete CLS+position sequences on every tile.
        if self.optimized_embedding and hasattr(self.embedder, "forward_patch_embeds"):
            try:
                fine_out = self.embedder.forward_patch_embeds(x, patch_size=14, mode=mode)
                coarse_out = self.embedder.forward_patch_embeds(x, patch_size=28, mode=mode)
                super_out = self.embedder.forward_patch_embeds(x, patch_size=56, mode=mode)
            except TypeError:
                fine_out = self.embedder.forward_patch_embeds(x, patch_size=14)
                coarse_out = self.embedder.forward_patch_embeds(x, patch_size=28)
                super_out = self.embedder.forward_patch_embeds(x, patch_size=56)
            extract = lambda out: (out[0], out[1])
        else:
            # Older test doubles/embedders only expose the richer API.
            try:
                fine_out = self.embedder.forward_embeddings(x, patch_size=14, mode=mode)
                coarse_out = self.embedder.forward_embeddings(x, patch_size=28, mode=mode)
                super_out = self.embedder.forward_embeddings(x, patch_size=56, mode=mode)
            except TypeError:
                fine_out = self.embedder.forward_embeddings(x, patch_size=14)
                coarse_out = self.embedder.forward_embeddings(x, patch_size=28)
                super_out = self.embedder.forward_embeddings(x, patch_size=56)
            extract = lambda out: (out.patch_embeds, out.grid_hw)
        fine_out = extract(fine_out)
        coarse_out = extract(coarse_out)
        super_out = extract(super_out)
        return (
            fine_out[0], coarse_out[0], super_out[0],
            fine_out[1], coarse_out[1], super_out[1],
        )

    def _build_scale_pos_embeds(self, *, x: Any, fine_hw: Tuple[int, int], coarse_hw: Tuple[int, int], super_hw: Tuple[int, int]) -> Tuple[Any, Any, Dict[int, Any], Dict[int, Tuple[int, int]]]:
        """Build pretrained CLS token, CLS pos, and per-scale patch pos embeddings.

        Uses Batch 1 embedder/source embeddings (original class_embedding,
        position_embedding, _get_pos_embed). No random weights.
        """
        if self.embedder is None or not hasattr(self.embedder, "source_embeddings"):
            raise RuntimeError("use_pretrained_sparse_encoder requires an InternViTMultiScalePatchEmbedder with source_embeddings")
        src = self.embedder.source_embeddings
        target_dtype = src.patch_embedding.weight.dtype
        cache_key = (str(x.device), str(target_dtype), tuple(fine_hw), tuple(coarse_hw), tuple(super_hw))
        if self.optimized_positional and not torch.is_grad_enabled() and cache_key in self._drivesplit_pos_cache:
            return self._drivesplit_pos_cache[cache_key]
        cls_tok = src.class_embedding[:, :1, :].to(device=x.device, dtype=target_dtype)
        cls_pos = src.position_embedding[:, :1, :].to(device=x.device, dtype=target_dtype)
        pos_by_ps: Dict[int, Any] = {}
        grid_by_ps = {14: fine_hw, 28: coarse_hw, 56: super_hw}
        for ps, (gh, gw) in grid_by_ps.items():
            patch_pos = self.embedder._get_pos_embed(src.position_embedding[:, 1:, :], gh, gw)
            pos_full = torch.cat([src.position_embedding[:, :1, :], patch_pos], dim=1)
            pos_by_ps[ps] = pos_full.to(device=x.device, dtype=target_dtype)
        result = (cls_tok, cls_pos, pos_by_ps, grid_by_ps)
        if self.optimized_positional and not torch.is_grad_enabled():
            self._drivesplit_pos_cache[cache_key] = result
        return result

    def _run_pretrained_sparse_encoder(
        self,
        *,
        x: Any,
        tokens: Any,
        area_k: Any,
        token_patch_size: Any,
        token_row: Any,
        token_col: Any,
        token_height: Any,
        token_width: Any,
        fine_hw: Tuple[int, int],
        coarse_hw: Tuple[int, int],
        super_hw: Tuple[int, int],
    ) -> Dict[str, Any]:
        """Run original pretrained InternViT encoder per sample (fallback, no flash-attn).

        Returns dict with hidden_states/cls/projected metadata. Preserves per-sample
        isolation by running each sample separately through original vision_model.
        """
        if not self.use_pretrained_sparse_encoder:
            return {"enabled": False}
        if self.vision_model is None:
            raise RuntimeError("use_pretrained_sparse_encoder=True requires vision_model (original InternVisionModel)")
        if tokens.ndim != 3:
            # only stacked path supported for encoder execution
            raise ValueError("Pretrained sparse encoder currently requires stacked [B,N,D] token tensors (disable packing or pack after encoding)")

        stage = getattr(self, "_drivesplit_last_stage_recorder", None)
        if stage is not None:
            stage.begin("positional_embeddings")
        cls_tok, cls_pos, pos_by_ps, grid_by_ps = self._build_scale_pos_embeds(x=x, fine_hw=fine_hw, coarse_hw=coarse_hw, super_hw=super_hw)
        if stage is not None:
            stage.end("positional_embeddings")
        # Build per-sample embeddings with CLS+pos.
        emb_list = []
        if stage is not None:
            stage.begin("sparse_positional_assembly")
        for b in range(tokens.shape[0]):
            emb = build_sparse_positional_embeddings(
                selected_patch_embeds=tokens[b],
                selected_patch_size=token_patch_size[b],
                selected_row=token_row[b],
                selected_col=token_col[b],
                pos_embed_by_patch_size=pos_by_ps,
                cls_pos_embed=cls_pos,
                grid_hw_by_patch_size=grid_by_ps,
                cls_token_embed=cls_tok,
                vectorized=self.optimized_positional,
            )
            if emb.ndim == 2:
                emb = emb.unsqueeze(0)
            emb_list.append(emb)
        if stage is not None:
            stage.end("sparse_positional_assembly")
            stage.begin("internvit_encoder")
        cls_list, spatial_list = run_internvit_encoder_persample(self.vision_model, emb_list, select_layer=self.select_layer)
        if stage is not None:
            stage.end("internvit_encoder")
        cls_tokens = torch.cat(cls_list, dim=0)  # [B,D]
        # spatial_list items are [1,N,D]; cat gives [B,N,D] for same-N batches.
        if len(spatial_list) == 0:
            raise RuntimeError("No encoder outputs produced")
        if all(s.ndim == 3 and s.shape[0] == 1 for s in spatial_list):
            hidden_states = torch.cat(spatial_list, dim=0)
        else:
            hidden_states = torch.stack(spatial_list, dim=0)

        projected = None
        projection_mode = "none"
        if stage is not None:
            stage.begin("projection")
        if self.mlp1 is not None:
            # Dense-only projection; sparse mixed-scale is guarded.
            def _pixel_shuffle(x: Any) -> Any:
                scale = 0.5
                n, w, h, c = x.size()
                x2 = x.view(n, w, int(h * scale), int(c / scale))
                x2 = x2.permute(0, 2, 1, 3).contiguous()
                x2 = x2.view(n, int(h * scale), int(w * scale), int(c / (scale * scale)))
                x2 = x2.permute(0, 2, 1, 3).contiguous()
                return x2

            projected, projection_mode = project_sparse_tokens_guarded(
                spatial_tokens=hidden_states,
                area_k=area_k,
                token_patch_size=token_patch_size,
                token_row=token_row,
                token_col=token_col,
                token_height=token_height,
                token_width=token_width,
                grid_hw=fine_hw,
                pixel_shuffle_fn=_pixel_shuffle,
                mlp1=self.mlp1,
            )
            # Mixed-scale projection is opt-in only. When the dense guard blocks (mixed
            # 14/28/56 layout), do not silently fall back to non-equivalent coarse expansion.
            # Opt-in adapters: Patch28 for 28px groups, Patch56 for 56px groups (independent flags).
            if projected is None and projection_mode == "blocked_sparse_mixed_scale_no_dense_pixel_shuffle" and (not self.use_patch28_mlp1_adapter) and (not self.use_sparse_projection_adapter):
                use_mixed = bool(getattr(self, "use_patch28_mixed_scale_adapter", False) or getattr(self, "use_patch56_mixed_scale_adapter", False))
                if use_mixed:
                    if getattr(self, "use_patch28_mixed_scale_adapter", False) and self.patch28_mlp1_adapter is None:
                        raise RuntimeError("use_patch28_mixed_scale_adapter=True requires a patch28_mlp1_adapter")
                    if getattr(self, "use_patch56_mixed_scale_adapter", False) and getattr(self, "patch56_mlp1_adapter", None) is None:
                        raise RuntimeError("use_patch56_mixed_scale_adapter=True requires a patch56_mlp1_adapter")
                    projected, projection_mode = project_mixed_scale_tokens(
                        spatial_tokens=hidden_states,
                        area_k=area_k,
                        token_patch_size=token_patch_size,
                        token_row=token_row,
                        token_col=token_col,
                        token_height=token_height,
                        token_width=token_width,
                        grid_hw=fine_hw,
                        mlp1=self.mlp1,
                        patch28_adapter=self.patch28_mlp1_adapter if getattr(self, "use_patch28_mixed_scale_adapter", False) else None,
                        patch56_adapter=getattr(self, "patch56_mlp1_adapter", None) if getattr(self, "use_patch56_mixed_scale_adapter", False) else None,
                        vectorized=self.optimized_projection,
                        stage_recorder=stage,
                    )

        if stage is not None:
            stage.end("projection")
        pre_mlp1_tokens = None

        # New opt-in: Patch-28 [B,N,1024] -> learned adapter [B,N,4096] -> frozen mlp1 [B,N,896].
        # Restricted to fixed full Patch-28 grid (rho=1.0 / all 28 tokens).
        if self.use_patch28_mlp1_adapter and self.use_patch28_mixed_scale_adapter:
            raise RuntimeError("use_patch28_mlp1_adapter and use_patch28_mixed_scale_adapter cannot both be enabled (ambiguous projection path)")
        if self.use_patch28_mixed_scale_adapter and self.use_sparse_projection_adapter:
            raise RuntimeError("use_patch28_mixed_scale_adapter and use_sparse_projection_adapter cannot both be enabled (ambiguous projection path)")
        if self.use_patch28_mlp1_adapter:
            if self.use_sparse_projection_adapter:
                raise RuntimeError("use_patch28_mlp1_adapter and use_sparse_projection_adapter cannot both be enabled (ambiguous projection path)")
            if projected is not None:
                raise RuntimeError("use_patch28_mlp1_adapter cannot run after an existing projection (would double-project)")
            if self.patch28_mlp1_adapter is None:
                raise RuntimeError("use_patch28_mlp1_adapter=True but no patch28_mlp1_adapter is available")
            if self.mlp1 is None:
                raise RuntimeError("use_patch28_mlp1_adapter=True requires a pretrained mlp1 (frozen); refusing to create random replacement MLP1")
            if self.pack_varlen:
                raise RuntimeError("use_patch28_mlp1_adapter does not support pack_variable_length in this first-pass fixed-grid implementation")
            if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 3:
                raise ValueError(f"hidden_states must be [B,N,D] for patch28 mlp1 adapter, got {getattr(hidden_states, 'shape', None)}")
            gh, gw = coarse_hw
            expected_n = int(gh * gw)
            if int(hidden_states.shape[1]) != expected_n:
                raise ValueError(f"Patch-28 adapter requires fixed full 28-grid token count {expected_n} (got {int(hidden_states.shape[1])}); only rho=1.0/all-28 is supported")
            if hidden_states.shape[1] != 256 or (gh, gw) != (16, 16):
                # Allow non-448 layouts only if they are still a full 28-grid; but first-pass contract is 256/16x16.
                # Keep strict to avoid silent wrong spatial assumptions.
                raise ValueError(f"Patch-28 adapter first-pass supports only 16x16 full Patch-28 grid (256 tokens); got grid={coarse_hw} n={int(hidden_states.shape[1])}")
            # Validate fixed Patch-28 full-grid metadata.
            if not bool((token_patch_size == 28).all()):
                raise ValueError("Patch-28 adapter requires all selected tokens to have patch_size==28 (mixed-scale/rho!=1.0 not supported)")
            if not bool((token_height == 2).all()) or not bool((token_width == 2).all()):
                raise ValueError("Patch-28 adapter requires full 28-token coverage metadata (height/width == 2 in fine-grid units)")
            # Validate full Patch-28 spatial coverage (no duplicates/missing cells), then
            # canonicalize to row-major order for dense-teacher spatial correspondence.
            # NOTE: selection emits quadtree block order (super-region, then 2x2 coarse children).
            # The dense InternVL/SimLingo reference pixel-shuffle path is row-major over the 16x16 grid.
            for b in range(hidden_states.shape[0]):
                rows = token_row[b].reshape(-1)
                cols = token_col[b].reshape(-1)
                ps = token_patch_size[b].reshape(-1)
                if not bool((ps == 28).all()):
                    raise ValueError("Patch-28 adapter requires patch_size==28 for all tokens")
                pairs = list(zip(rows.detach().cpu().tolist(), cols.detach().cpu().tolist()))
                expected_set = {(r * 2, c * 2) for r in range(gh) for c in range(gw)}
                if len(pairs) != len(expected_set) or set(pairs) != expected_set:
                    raise ValueError("Patch-28 adapter requires full 28-grid coverage with no duplicates/missing cells")

            # Canonicalize to row-major (r major, c minor) for teacher alignment.
            # This is a permutation only (same tokens, deterministic order).
            row_major_idx = torch.argsort(token_row.to(torch.long) * gw + token_col.to(torch.long), dim=1)
            batch_idx = torch.arange(hidden_states.shape[0], device=hidden_states.device).unsqueeze(1)
            hidden_states = hidden_states[batch_idx, row_major_idx]
            token_patch_size = token_patch_size[batch_idx, row_major_idx]
            token_row = token_row[batch_idx, row_major_idx]
            token_col = token_col[batch_idx, row_major_idx]
            token_height = token_height[batch_idx, row_major_idx]
            token_width = token_width[batch_idx, row_major_idx]
            area_k = area_k[batch_idx, row_major_idx]
            pre_mlp1_tokens = self.patch28_mlp1_adapter(hidden_states)
            projected = self.mlp1(pre_mlp1_tokens)
            projection_mode = "patch28_learned_adapter_plus_frozen_mlp1"

        # Experimental opt-in sparse adapter (token-wise 1024->896). Applied only to
        # spatial tokens (CLS remains separate). Do not double-project.
        if self.use_sparse_projection_adapter and projected is None:
            if self.sparse_projection_adapter is None:
                raise RuntimeError("use_sparse_projection_adapter=True but no sparse_projection_adapter is available")
            if not isinstance(hidden_states, torch.Tensor):
                raise TypeError(f"hidden_states must be a torch.Tensor for sparse adapter, got {type(hidden_states).__name__}")
            if hidden_states.ndim != 3:
                raise ValueError(f"hidden_states must be [B,N,D] for sparse adapter, got {tuple(hidden_states.shape)}")
            if int(hidden_states.shape[-1]) == int(getattr(self.sparse_projection_adapter, "out_dim", 896)):
                # Already projected; avoid double projection.
                projected = hidden_states
                projection_mode = "sparse_projection_adapter_already_projected"
            else:
                projected = self.sparse_projection_adapter(hidden_states)
                projection_mode = "sparse_projection_adapter"
        result = {
            "enabled": True,
            "cls_tokens": cls_tokens,
            "hidden_states": hidden_states,
            "projected_tokens": projected,
            "projection_mode": projection_mode,
            "encoder_fallback": "per_sample_original_vision_model",
            "flash_attention": False,
            "pre_mlp1_tokens": pre_mlp1_tokens,
            # Reordered metadata when patch28 adapter canonicalizes to row-major.
            "token_patch_size": token_patch_size,
            "token_row": token_row,
            "token_col": token_col,
            "token_height": token_height,
            "token_width": token_width,
            "area_k": area_k,
        }
        if projection_mode in (
            "mixed_scale_exact14_plus_learned28_patch28adapter_plus_frozen_mlp1",
            "mixed_scale_exact_14_groups_plus_mlp1",
            "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse",
        ):
            # Diagnostic counts from token metadata (batch 0 representative when stacked).
            ps = token_patch_size[0] if hasattr(token_patch_size, "ndim") and token_patch_size.ndim == 2 else token_patch_size
            n14 = int((ps == 14).sum().item()) if hasattr(ps, "numel") else 0
            n28 = int((ps == 28).sum().item()) if hasattr(ps, "numel") else 0
            n56 = int((ps == 56).sum().item()) if hasattr(ps, "numel") else 0
            result["mixed_projection_num_exact_14_groups"] = n14 // 4
            result["mixed_projection_num_learned_28_groups"] = n28
            result["mixed_projection_num_56_tokens_rejected_or_unsupported"] = n56
        return result

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        nav: Any,
        rho: float = 0.70,
        corridor_mask: Optional[Any] = None,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        t0 = time.perf_counter()
        x = self._prepare_image(images)
        bsz = int(x.shape[0])
        stage = _StageRecorder(x.device) if self.stage_timing else None
        self._drivesplit_last_stage_recorder = stage

        t_patch_start = time.perf_counter()
        if stage is not None:
            stage.begin("embedding")
        fine_tokens, coarse_tokens, super_tokens, fine_hw, coarse_hw, super_hw = self._embed_multiscale_tokens(x)
        if stage is not None:
            stage.end("embedding")

        v_ego = ego_state[:, 0] / 30.0 if (ego_state is not None and getattr(ego_state, "ndim", 0) >= 2) else None

        selection_mode = getattr(self, "selection_mode", "legacy_budgeted_topk")
        decision_head_arch = getattr(self, "decision_head_arch", "legacy_global")
        faithful_modes = {"sequential_split_p_gt_0_5", "faithful_budgeted_quadtree"}
        if (selection_mode in faithful_modes) != (decision_head_arch == "split_faithful"):
            raise ValueError(
                f"Incompatible Phase A selection/head config: selection_mode={selection_mode!r}, "
                f"decision_head_arch={decision_head_arch!r}. Use legacy_budgeted_topk+legacy_global or "
                f"sequential_split_p_gt_0_5/faithful_budgeted_quadtree+split_faithful."
            )

        if stage is not None:
            stage.begin("decision")
        if selection_mode in faithful_modes and decision_head_arch == "split_faithful":
            # Faithful path: use SPLIT head probabilities as source of split/merge decisions.
            # Budget-aware hierarchical selection consumes rho (no fixed p>0.5 budget claim).
            # Pre-positional embeddings; no rho/v_ego/corridor in baseline head.
            sh, sw = super_hw; ch, cw = coarse_hw; fh, fw = fine_hw
            # Stage 1: 56 parents vs their four 28 children.
            if self.optimized_selection:
                sr = torch.arange(sh, device=coarse_tokens.device).view(sh, 1, 1, 1)
                sc_ = torch.arange(sw, device=coarse_tokens.device).view(1, sw, 1, 1)
                dr = torch.arange(2, device=coarse_tokens.device).view(1, 1, 2, 1)
                dc = torch.arange(2, device=coarse_tokens.device).view(1, 1, 1, 2)
                super_idx = ((2 * sr + dr) * cw + (2 * sc_ + dc)).reshape(-1)
                super_children_28 = coarse_tokens.index_select(1, super_idx).reshape(bsz, sh * sw, 4, -1)
            else:
                super_children_28 = []
                for sr in range(sh):
                    for sc_ in range(sw):
                        idxs = [(2 * sr + dr) * cw + (2 * sc_ + dc) for dr in range(2) for dc in range(2)]
                        super_children_28.append(coarse_tokens[:, idxs, :])  # [B,4,D]
                super_children_28 = torch.stack(super_children_28, dim=1)  # [B,N56,4,D]
            split_probs_56 = self.decision_head_split(super_tokens, super_children_28)

            # Stage 2: score all 28 parents against their four 14 children.
            # Budgeted selection may choose any feasible 28 split, so probabilities are
            # computed for all 28 regions (not only active-by-threshold children).
            if self.optimized_selection:
                cr = torch.arange(ch, device=fine_tokens.device).view(ch, 1, 1, 1)
                cc_ = torch.arange(cw, device=fine_tokens.device).view(1, cw, 1, 1)
                dr = torch.arange(2, device=fine_tokens.device).view(1, 1, 2, 1)
                dc = torch.arange(2, device=fine_tokens.device).view(1, 1, 1, 2)
                fine_idx = ((2 * cr + dr) * fw + (2 * cc_ + dc)).reshape(-1)
                coarse_children_14 = fine_tokens.index_select(1, fine_idx).reshape(bsz, ch * cw, 4, -1)
            else:
                coarse_children_14 = []
                for cr in range(ch):
                    for cc_ in range(cw):
                        fine_idxs = [(2 * cr + dr) * fw + (2 * cc_ + dc) for dr in range(2) for dc in range(2)]
                        coarse_children_14.append(fine_tokens[:, fine_idxs, :])  # [B,4,D]
                coarse_children_14 = torch.stack(coarse_children_14, dim=1)  # [B,N28,4,D]
            split_probs_28 = self.decision_head_split(coarse_tokens, coarse_children_14)
            if stage is not None:
                stage.end("decision")

            merge_scores_56 = split_probs_56
            split_scores_28 = split_probs_28
            if stage is not None:
                stage.begin("selection")
            sel = select_multiscale_quadtree_faithful_budgeted(
                fine_tokens=fine_tokens,
                coarse_tokens=coarse_tokens,
                super_tokens=super_tokens,
                fine_grid_hw=fine_hw,
                coarse_grid_hw=coarse_hw,
                super_grid_hw=super_hw,
                split_probs_56=split_probs_56,
                split_probs_28=split_probs_28,
                rho=float(rho),
                base_num_tokens=int(self.base_num_tokens),
                allow_patch56=self.allow_patch56,
                optimized_topology=self.optimized_selection,
            )
            if stage is not None:
                stage.end("selection")
        else:
            # Legacy default path (preserved): rho-budgeted global top-k with legacy head.
            if stage is not None:
                stage.begin("decision")
            merge_scores_56 = self.decision_head(super_tokens, rho=float(rho), v_ego=v_ego, corridor_mask=None)
            split_scores_28 = self.decision_head(coarse_tokens, rho=float(rho), v_ego=v_ego, corridor_mask=corridor_mask)
            if stage is not None:
                stage.end("decision")
                stage.begin("selection")

            sel = select_multiscale_quadtree(
                fine_tokens=fine_tokens,
                coarse_tokens=coarse_tokens,
                super_tokens=super_tokens,
                fine_grid_hw=fine_hw,
                coarse_grid_hw=coarse_hw,
                super_grid_hw=super_hw,
                rho=float(rho),
                base_num_tokens=int(self.base_num_tokens),
                merge_scores_56=merge_scores_56,
                split_scores_28=split_scores_28,
            )
            if stage is not None:
                stage.end("selection")
        tokens = sel.tokens
        area_k = sel.area_k
        token_patch_size = sel.token_patch_size
        token_row = sel.token_row
        token_col = sel.token_col
        token_height = sel.token_height
        token_width = sel.token_width
        t_patch_ms = (time.perf_counter() - t_patch_start) * 1000.0

        # Optional correctness-first pretrained encoder path (explicit opt-in).
        # Default path remains unchanged.
        encoder_info: Dict[str, Any] = {"enabled": False}
        t_vit_start = time.perf_counter()
        if stage is not None:
            stage.begin("sparse_encoder")
        if self.use_pretrained_sparse_encoder:
            encoder_info = self._run_pretrained_sparse_encoder(
                x=x,
                tokens=tokens,
                area_k=area_k,
                token_patch_size=token_patch_size,
                token_row=token_row,
                token_col=token_col,
                token_height=token_height,
                token_width=token_width,
                fine_hw=fine_hw,
                coarse_hw=coarse_hw,
                super_hw=super_hw,
            )
            # Preserve hidden states in aux; optionally expose projected LLM-ready tokens as primary output.
            return_projected = bool(getattr(self, "return_projected_tokens", False))
            projected = encoder_info.get("projected_tokens")
            if return_projected:
                if projected is None:
                    raise RuntimeError(
                        "return_projected_tokens=True but encoder did not produce projected_tokens. "
                        f"projection_mode={encoder_info.get('projection_mode')!r}"
                    )
                tokens = projected
            else:
                tokens = encoder_info["hidden_states"]
            # Patch-28 adapter canonicalizes to row-major for teacher alignment; keep metadata consistent.
            if encoder_info.get("projection_mode") == "patch28_learned_adapter_plus_frozen_mlp1":
                area_k = encoder_info["area_k"]
                token_patch_size = encoder_info["token_patch_size"]
                token_row = encoder_info["token_row"]
                token_col = encoder_info["token_col"]
                token_height = encoder_info["token_height"]
                token_width = encoder_info["token_width"]
        else:
            # Placeholder for future ViT forward (Batch 3+ integration). No FlashAttention here.
            tokens = tokens * 1.0
        if stage is not None:
            stage.end("sparse_encoder")
        t_vit_ms = (time.perf_counter() - t_vit_start) * 1000.0

        cu_seqlens = None
        max_seqlen = None
        sample_lengths = None
        if self.pack_varlen:
            if tokens.ndim == 3:
                # [B,N,D] -> per-sample variable-length lists (preserves order).
                token_list = [tokens[i] for i in range(tokens.shape[0])]
                area_list = [area_k[i] for i in range(area_k.shape[0])]
                ps_list = [token_patch_size[i] for i in range(token_patch_size.shape[0])]
                row_list = [token_row[i] for i in range(token_row.shape[0])]
                col_list = [token_col[i] for i in range(token_col.shape[0])]
                h_list = [token_height[i] for i in range(token_height.shape[0])]
                w_list = [token_width[i] for i in range(token_width.shape[0])]
            elif tokens.ndim == 2:
                # Selection already returned concatenated variable-length tokens.
                # We can only pack safely when per-sample boundaries are known.
                # Current scalar-rho selection returns stacked [B,N,D], so this path
                # is only reachable for non-stacked selection outputs.
                if int(tokens.shape[0]) == 0:
                    token_list, area_list, ps_list, row_list, col_list, h_list, w_list = [], [], [], [], [], [], []
                elif bsz == 1:
                    token_list = [tokens]
                    area_list = [area_k]
                    ps_list = [token_patch_size]
                    row_list = [token_row]
                    col_list = [token_col]
                    h_list = [token_height]
                    w_list = [token_width]
                else:
                    raise ValueError(
                        "Cannot pack variable-length 2D selection output without per-sample lengths. "
                        "Provide stacked [B,N,D] outputs or extend selection to return cu_seqlens."
                    )
            else:
                raise ValueError(f"tokens must be 2D or 3D, got shape {tuple(tokens.shape)}")

            packed = pack_variable_length_tokens(
                token_list=token_list,
                area_list=area_list,
                token_patch_size_list=ps_list,
                token_row_list=row_list,
                token_col_list=col_list,
                token_height_list=h_list,
                token_width_list=w_list,
            )
            tokens = packed.tokens
            area_k = packed.area_k
            token_patch_size = packed.token_patch_size
            token_row = packed.token_row
            token_col = packed.token_col
            token_height = packed.token_height
            token_width = packed.token_width
            cu_seqlens = packed.cu_seqlens
            max_seqlen = packed.max_seqlen
            sample_lengths = packed.sample_lengths
            num_tokens_total = int(tokens.shape[0])
            num_tokens_per_sample = list(sample_lengths)
            # Mean per-sample effective rho (scalar aux field required by interface).
            effective_rho = float(sum(n / float(self.base_num_tokens) for n in sample_lengths) / max(len(sample_lengths), 1))
            num_tokens = num_tokens_total
        else:
            num_tokens = int(tokens.shape[1]) if tokens.ndim == 3 else int(tokens.shape[0] // max(bsz, 1))
            effective_rho = float(num_tokens) / float(self.base_num_tokens)
            num_tokens_per_sample = [int(tokens.shape[1])] * bsz if tokens.ndim == 3 else [num_tokens]

        aux_timing: Dict[str, Any] = {
            "method": self.method_name,
            "t_patch_ms": t_patch_ms,
            "t_vit_ms": t_vit_ms,
            "t_total_ms": (time.perf_counter() - t0) * 1000.0,
            "num_tokens": num_tokens,
            "num_tokens_per_sample": num_tokens_per_sample,
            "target_rho": float(rho),
            "effective_rho": effective_rho,
            "selection_mode": getattr(self, "selection_mode", "legacy_budgeted_topk"),
            "decision_head_arch": getattr(self, "decision_head_arch", "legacy_global"),
            "embedding_mode": getattr(self, "embedding_mode", "legacy_derived_conv"),
            "mean_split_prob": float(split_scores_28.mean().item()),
            "mean_merge_prob": float(merge_scores_56.mean().item()),
            "split_probs": split_scores_28,
            "merge_probs_56": merge_scores_56,
            "selection": sel.selected_mask_summary,
            "token_patch_size": token_patch_size,
            "token_row": token_row,
            "token_col": token_col,
            "token_height": token_height,
            "token_width": token_width,
        }
        if stage is not None:
            aux_timing["stage_cpu_ms"] = dict(stage.cpu)
        if encoder_info.get("enabled"):
            aux_timing["hidden_states"] = encoder_info.get("hidden_states")
            aux_timing["encoder_fallback"] = encoder_info.get("encoder_fallback")
            aux_timing["flash_attention"] = bool(encoder_info.get("flash_attention", False))
            aux_timing["projection_mode"] = encoder_info.get("projection_mode")
            aux_timing["cls_tokens"] = encoder_info.get("cls_tokens")
            if encoder_info.get("projected_tokens") is not None:
                aux_timing["projected_tokens"] = encoder_info.get("projected_tokens")
            if encoder_info.get("pre_mlp1_tokens") is not None:
                # New Patch-28 adapter pre-MLP1 features [B,N,4096] (before frozen mlp1).
                aux_timing["patch28_pre_mlp1_tokens"] = encoder_info.get("pre_mlp1_tokens")
            for k in (
                "mixed_projection_num_exact_14_groups",
                "mixed_projection_num_learned_28_groups",
                "mixed_projection_num_56_tokens_rejected_or_unsupported",
            ):
                if k in encoder_info:
                    aux_timing[k] = encoder_info[k]
        if cu_seqlens is not None:
            aux_timing["cu_seqlens"] = cu_seqlens
            aux_timing["max_seqlen"] = int(max_seqlen)
            aux_timing["sample_lengths"] = list(sample_lengths)
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)
