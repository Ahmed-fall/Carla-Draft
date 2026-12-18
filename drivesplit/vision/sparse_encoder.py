"""Sparse-aware InternViT encoder execution for DriveSPLIT M2 (correctness-first).

This module reuses ORIGINAL pretrained InternViT/InternVL2 components. It does not
create random replacement encoder weights.

Design notes (documented against inspected DenseInternViTReference contract):
- Dense reference (`dense_internvit_reference.py`) builds embeddings as:
  [CLS + patch_embeds] + [CLS_pos + interpolated_patch_pos], then runs
  `vision_model(pixel_embeds=embeddings, ...)` and removes CLS after encoder.
- Batch 1 multiscale embeddings (`multiscale_embeddings.py`) produce per-scale
  full-grid patch embeddings and full-grid CLS+pos embeddings using the original
  class_embedding, position_embedding, and _get_pos_embed.
- For sparse mixed-scale selection, this module selects per-token embeddings from
  the corresponding scale grid (row-major) so each token keeps its scale-specific
  pretrained positional embedding. CLS is prepended once per sample using original
  CLS+pos embedding.

Execution:
- FlashAttention varlen is NOT assumed/integrated here.
- Fallback is a per-sample loop over the original `vision_model` call, which
  preserves pretrained architecture and prevents cross-sample attention leakage.

Projection:
- Dense/full-14-grid case can use original pixel-shuffle + mlp1 exactly.
- Sparse mixed-scale case cannot use original dense square-grid pixel shuffle.
  This module exposes encoder outputs + metadata and a documented dense projection
  helper; sparse 896-d projection is explicitly guarded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for drivesplit.vision.sparse_encoder")


@dataclass
class SparseEncoderOutput:
    hidden_states: Any                  # [B,N,D] or [sum_N,D] (without CLS)
    cls_tokens: Any                     # [B,D] or [sum_B,D]
    area_k: Any
    token_patch_size: Any
    token_row: Any
    token_col: Any
    token_height: Any
    token_width: Any
    cu_seqlens: Optional[Any] = None    # token cu_seqlens (without CLS) for packed
    max_seqlen: Optional[int] = None
    sample_lengths: Optional[Tuple[int, ...]] = None
    projected_tokens: Optional[Any] = None  # [B,M,896] dense case only
    projection_mode: str = "none"


def _to_device_dtype(x: Any, *, device: Any, dtype: Any) -> Any:
    return x.to(device=device, dtype=dtype)


def build_sparse_positional_embeddings(
    *,
    selected_patch_embeds: Any,      # [N,D] or [B,N,D] patch embeds (no pos)
    selected_patch_size: Any,        # [N] or [B,N] values in {14,28,56}
    selected_row: Any,               # [N] or [B,N] fine-grid row
    selected_col: Any,               # [N] or [B,N] fine-grid col
    pos_embed_by_patch_size: Dict[int, Any],  # patch_size -> [1, 1+H*W, D] or [B,1+H*W,D]
    cls_pos_embed: Any,              # [1,1,D] or [B,1,D]
    grid_hw_by_patch_size: Dict[int, Tuple[int, int]],
    cls_token_embed: Any = None,     # optional learned class embedding [D]/[1,D]/[1,1,D]/[B,1,D]
    vectorized: bool = False,
) -> Any:
    """Assemble [CLS+pos, selected_patch+pos] embeddings for one or batch samples.

    Uses pretrained per-scale positional embeddings (from original InternViT
    class/position embedding + original _get_pos_embed) indexed by row-major grid
    position. This preserves the pretrained positional source; it is a sparse
    selection of that source, not a newly learned positional scheme.

    When `cls_token_embed` is provided, the CLS token is composed as
    `class_embedding + cls_pos_embed` (matching DenseInternViTReference /
    InternViT embedding composition). When omitted, legacy behavior is preserved
    (cls_pos_embed only) for backward compatibility.
    """
    _require_torch()
    if selected_patch_embeds.ndim == 2:
        selected_patch_embeds = selected_patch_embeds.unsqueeze(0)
        selected_patch_size = selected_patch_size.unsqueeze(0)
        selected_row = selected_row.unsqueeze(0)
        selected_col = selected_col.unsqueeze(0)
        squeeze = True
    elif selected_patch_embeds.ndim == 3:
        squeeze = False
    else:
        raise ValueError("selected_patch_embeds must be [N,D] or [B,N,D]")

    bsz, n, d = selected_patch_embeds.shape
    device = selected_patch_embeds.device
    dtype = selected_patch_embeds.dtype

    # Validate metadata shapes to avoid silent mis-indexing.
    for _name, _t in (
        ("selected_patch_size", selected_patch_size),
        ("selected_row", selected_row),
        ("selected_col", selected_col),
    ):
        if not hasattr(_t, "ndim") or _t.ndim != 2 or tuple(_t.shape) != (bsz, n):
            raise ValueError(
                f"{_name} must have shape {(bsz, n)} to match selected_patch_embeds, got {getattr(_t, 'shape', None)}"
            )

    cls_pos = cls_pos_embed
    if cls_pos.ndim == 2:
        cls_pos = cls_pos.unsqueeze(0)
    if cls_pos.ndim != 3:
        raise ValueError(f"cls_pos_embed must be [1,1,D] or [B,1,D]-compatible, got shape {getattr(cls_pos, 'shape', None)}")
    if cls_pos.shape[0] == 1 and bsz > 1:
        cls_pos = cls_pos.expand(bsz, -1, -1)
    if cls_pos.shape[0] != bsz:
        raise ValueError(f"cls_pos_embed batch dim {cls_pos.shape[0]} does not match batch size {bsz}")
    cls_pos = _to_device_dtype(cls_pos[:, :1, :], device=device, dtype=dtype)
    if cls_pos.shape[-1] != d:
        raise ValueError(f"cls_pos_embed hidden dim {cls_pos.shape[-1]} does not match token dim {d}")

    cls_tok = None
    if cls_token_embed is not None:
        cls_tok = cls_token_embed
        if hasattr(cls_tok, "ndim") and cls_tok.ndim == 1:
            cls_tok = cls_tok.unsqueeze(0).unsqueeze(0)
        elif hasattr(cls_tok, "ndim") and cls_tok.ndim == 2:
            cls_tok = cls_tok.unsqueeze(0)
        elif not hasattr(cls_tok, "ndim") or cls_tok.ndim != 3:
            raise ValueError(
                f"cls_token_embed must be [D], [1,D], [1,1,D], or [B,1,D]; got shape {getattr(cls_tok, 'shape', None)}"
            )
        if cls_tok.shape[0] == 1 and bsz > 1:
            cls_tok = cls_tok.expand(bsz, -1, -1)
        if cls_tok.shape[0] != bsz:
            raise ValueError(f"cls_token_embed batch dim {cls_tok.shape[0]} does not match batch size {bsz}")
        cls_tok = _to_device_dtype(cls_tok[:, :1, :], device=device, dtype=dtype)
        if cls_tok.shape[-1] != d:
            raise ValueError(f"cls_token_embed hidden dim {cls_tok.shape[-1]} does not match token dim {d}")

    if vectorized:
        # The reference implementation below is intentionally retained for
        # compatibility and detailed error reporting.  Production inference
        # can use this equivalent tensorized path: it avoids one GPU scalar
        # read, device conversion, and stack operation per selected token.
        sizes = selected_patch_size.to(device=device, dtype=torch.long)
        rows = selected_row.to(device=device, dtype=torch.long)
        cols = selected_col.to(device=device, dtype=torch.long)
        allowed = torch.zeros_like(sizes, dtype=torch.bool)
        patch_positions = torch.zeros_like(selected_patch_embeds)
        for ps, pos_full in pos_embed_by_patch_size.items():
            ps_i = int(ps)
            if ps_i not in grid_hw_by_patch_size:
                raise KeyError(f"Missing grid size for patch_size={ps_i}")
            mask = sizes == ps_i
            allowed = allowed | mask
            if not bool(mask.any()):
                continue
            scale = ps_i // 14
            if scale <= 0:
                raise ValueError(f"Unsupported patch_size={ps_i}")
            if bool(((rows[mask] % scale) != 0).any()) or bool(((cols[mask] % scale) != 0).any()):
                raise ValueError("Token row/col is not aligned to patch size")
            gh, gw = (int(v) for v in grid_hw_by_patch_size[ps_i])
            sr = rows // scale
            sc = cols // scale
            if bool((sr[mask] < 0).any()) or bool((sc[mask] < 0).any()) or bool((sr[mask] >= gh).any()) or bool((sc[mask] >= gw).any()):
                raise ValueError(f"Token grid index is out of range for {ps_i} grid {gh}x{gw}")
            pos = pos_full
            if pos.ndim == 2:
                pos = pos.unsqueeze(0)
            if pos.ndim != 3:
                raise ValueError(
                    f"pos_embed for patch_size={ps_i} must be [1,1+H*W,D] or [B,1+H*W,D], got shape {getattr(pos, 'shape', None)}"
                )
            if pos.shape[0] == 1 and bsz > 1:
                pos = pos.expand(bsz, -1, -1)
            elif pos.shape[0] != bsz:
                raise ValueError(f"pos_embed for patch_size={ps_i} batch dim {pos.shape[0]} does not match batch size {bsz}")
            pos = _to_device_dtype(pos[:, 1:, :], device=device, dtype=dtype)
            if pos.shape[-1] != d or int(pos.shape[1]) != gh * gw:
                raise ValueError(f"pos_embed for patch_size={ps_i} has incompatible shape {tuple(pos.shape)}")
            indices = (sr * gw + sc).clamp_min(0).clamp_max(gh * gw - 1)
            gathered = torch.gather(pos, 1, indices.unsqueeze(-1).expand(-1, -1, d))
            patch_positions = torch.where(mask.unsqueeze(-1), gathered, patch_positions)
        if not bool(allowed.all()):
            bad = int(sizes[~allowed][0].item())
            raise KeyError(f"Missing pos_embed for patch_size={bad}")
        cls = cls_pos if cls_tok is None else cls_tok + cls_pos
        out_t = torch.cat([cls, selected_patch_embeds + patch_positions], dim=1)
        return out_t[0] if squeeze else out_t

    out = []
    for b in range(bsz):
        if cls_tok is None:
            toks = [cls_pos[b, 0]]  # [D] legacy: CLS pos only
        else:
            toks = [cls_tok[b, 0] + cls_pos[b, 0]]  # [D] CLS = class_embedding + cls_pos
        for i in range(n):
            ps = int(selected_patch_size[b, i].item())
            row = int(selected_row[b, i].item())
            col = int(selected_col[b, i].item())
            if ps not in pos_embed_by_patch_size:
                raise KeyError(f"Missing pos_embed for patch_size={ps}")
            gh, gw = grid_hw_by_patch_size[ps]
            # row/col are in fine-14 grid units; convert to this scale's grid index.
            scale = ps // 14
            if row % scale != 0 or col % scale != 0:
                raise ValueError(f"Token row/col ({row},{col}) not aligned to patch_size {ps}")
            sr = row // scale
            sc = col // scale
            if sr < 0 or sc < 0 or sr >= gh or sc >= gw:
                raise ValueError(f"Token grid index ({sr},{sc}) out of range for {ps} grid {gh}x{gw}")
            idx = sr * gw + sc
            pos_full = pos_embed_by_patch_size[ps]
            if pos_full.ndim == 2:
                pos_full = pos_full.unsqueeze(0)
            if pos_full.ndim != 3:
                raise ValueError(
                    f"pos_embed for patch_size={ps} must be [1,1+H*W,D] or [B,1+H*W,D], got shape {getattr(pos_full, 'shape', None)}"
                )
            if pos_full.shape[0] == 1 and bsz > 1:
                pos_b = pos_full[0]
            elif pos_full.shape[0] == bsz:
                pos_b = pos_full[b]
            else:
                raise ValueError(
                    f"pos_embed for patch_size={ps} batch dim {pos_full.shape[0]} does not match batch size {bsz}"
                )
            pos_b = _to_device_dtype(pos_b, device=device, dtype=dtype)
            if pos_b.ndim != 2 or pos_b.shape[-1] != d:
                raise ValueError(
                    f"pos_embed for patch_size={ps} must have hidden dim {d}, got shape {tuple(pos_b.shape)}"
                )
            patch_pos = pos_b[1 + idx]
            toks.append(selected_patch_embeds[b, i] + patch_pos)
        if not toks:
            raise ValueError("Cannot build embeddings with no tokens")
        sample = torch.stack(toks, dim=0)  # [1+N, D]
        if sample.ndim != 2 or sample.shape[0] != n + 1 or sample.shape[1] != d:
            raise RuntimeError(f"Unexpected embedding shape {tuple(sample.shape)}; expected {(n+1, d)}")
        out.append(sample)
    out_t = torch.stack(out, dim=0)  # [B,1+N,D]
    return out_t[0] if squeeze else out_t


def run_internvit_encoder_persample(
    vision_model: Any,
    embeddings_list: List[Any],
    *,
    select_layer: int = -1,
) -> Tuple[List[Any], List[Any]]:
    """Run original InternViT model per sample (correctness fallback).

    Each element in embeddings_list is [1,1+N_i,D] (CLS+tokens, with pos added).
    Returns (cls_tokens_list, spatial_hidden_list) where each item is:
      - cls token: [1,D]
      - spatial hidden states: [1,N_i,D]
    No cross-sample attention is possible because samples are processed separately.
    """
    _require_torch()
    cls_out = []
    spatial_out = []
    for emb in embeddings_list:
        if not hasattr(emb, "ndim") or emb.ndim != 3 or emb.shape[0] != 1:
            raise ValueError(f"each embeddings item must be [1,1+N,D], got {getattr(emb, 'shape', None)}")
        if select_layer == -1:
            outputs = vision_model(pixel_values=None, pixel_embeds=emb, output_hidden_states=False, return_dict=True)
            hs = outputs.last_hidden_state
        else:
            outputs = vision_model(pixel_values=None, pixel_embeds=emb, output_hidden_states=True, return_dict=True)
            hidden_states = outputs.hidden_states
            if hidden_states is None:
                raise RuntimeError("vision_model did not return hidden_states; cannot select layer.")
            hs = hidden_states[select_layer]
        if hs.ndim != 3 or hs.shape[0] != 1 or hs.shape[1] != emb.shape[1]:
            raise RuntimeError(f"Unexpected encoder output shape {tuple(hs.shape)} for input {tuple(emb.shape)}")
        cls_out.append(hs[:, 0, :])      # [1,D]
        spatial_out.append(hs[:, 1:, :])  # [1,N,D]
    return cls_out, spatial_out


def can_use_dense_pixel_shuffle(*, token_patch_size: Any, token_row: Any, token_col: Any, grid_hw: Tuple[int, int]) -> bool:
    """True only for full dense 14-grid in row-major order (original path safe)."""
    _require_torch()
    gh, gw = grid_hw
    if token_patch_size.ndim != 1:
        token_patch_size = token_patch_size.reshape(-1)
        token_row = token_row.reshape(-1)
        token_col = token_col.reshape(-1)
    n = gh * gw
    if int(token_patch_size.shape[0]) != n:
        return False
    if not bool((token_patch_size == 14).all()):
        return False
    expected_row = torch.arange(gh, device=token_row.device).repeat_interleave(gw)
    expected_col = torch.arange(gw, device=token_col.device).repeat(gh)
    return bool(torch.equal(token_row.to(torch.long), expected_row.to(torch.long)) and torch.equal(token_col.to(torch.long), expected_col.to(torch.long)))


def project_dense_tokens(
    *,
    spatial_tokens: Any,  # [B,N,1024] full 14-grid row-major
    grid_hw: Tuple[int, int],
    pixel_shuffle_fn: Any,
    mlp1: Any,
) -> Any:
    """Original dense projection path for full 14-grid only."""
    _require_torch()
    if not hasattr(spatial_tokens, "ndim") or spatial_tokens.ndim != 3:
        raise ValueError(f"spatial_tokens must be [B,N,D], got {getattr(spatial_tokens, 'shape', None)}")
    gh, gw = grid_hw
    gh = int(gh); gw = int(gw)
    if gh <= 0 or gw <= 0:
        raise ValueError(f"grid_hw must be positive, got {(gh, gw)}")
    bsz = spatial_tokens.shape[0]
    expected_n = gh * gw
    if int(spatial_tokens.shape[1]) != expected_n:
        raise ValueError(
            f"spatial_tokens token count {int(spatial_tokens.shape[1])} does not match grid_hw {grid_hw} (expected {expected_n})"
        )
    grid = spatial_tokens.reshape(bsz, gh, gw, spatial_tokens.shape[-1])
    pixel_shuffled = pixel_shuffle_fn(grid)
    pixel_shuffled_tokens = pixel_shuffled.reshape(pixel_shuffled.shape[0], -1, pixel_shuffled.shape[-1])
    return mlp1(pixel_shuffled_tokens)


def project_sparse_tokens_guarded(
    *,
    spatial_tokens: Any,
    area_k: Any,
    token_patch_size: Any,
    token_row: Any,
    token_col: Any,
    token_height: Any,
    token_width: Any,
    grid_hw: Tuple[int, int],
    pixel_shuffle_fn: Any,
    mlp1: Any,
) -> Tuple[Optional[Any], str]:
    """Project tokens to 896 only when original dense path is mathematically valid.

    Sparse mixed-scale tokens cannot use the original square-grid pixel shuffle.
    This guard prevents silent incorrect reshaping.
    """
    _require_torch()
    # Only safe when every sample is a full dense 14-grid.
    if spatial_tokens.ndim == 3:
        ok = True
        for b in range(spatial_tokens.shape[0]):
            ok = ok and can_use_dense_pixel_shuffle(
                token_patch_size=token_patch_size[b], token_row=token_row[b], token_col=token_col[b], grid_hw=grid_hw,
            )
        if ok:
            return project_dense_tokens(spatial_tokens=spatial_tokens, grid_hw=grid_hw, pixel_shuffle_fn=pixel_shuffle_fn, mlp1=mlp1), "dense_pixel_shuffle_mlp1"
    else:
        # packed: only safe for single-sample packed full dense 14-grid
        if can_use_dense_pixel_shuffle(token_patch_size=token_patch_size, token_row=token_row, token_col=token_col, grid_hw=grid_hw):
            return project_dense_tokens(spatial_tokens=spatial_tokens.unsqueeze(0), grid_hw=grid_hw, pixel_shuffle_fn=pixel_shuffle_fn, mlp1=mlp1), "dense_pixel_shuffle_mlp1"
    return None, "blocked_sparse_mixed_scale_no_dense_pixel_shuffle"


def _pixel_shuffle_channel_order_indices() -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """(dr,dc) order used by InternVL v2 pixel shuffle inside each 2x2 fine group.

    Derived from dense_internvit_reference.pixel_shuffle (v2):
      view(H,W/2,C*2) splits W => dc=0 then dc=1 within C*2
      view(H/2,W/2,C*4) splits H => dr=0 then dr=1 within C*4
      final layout is (B,H/2,W/2,C*4) after v2 permute.
    Channel order is therefore [(dr=0,dc=0),(dr=0,dc=1),(dr=1,dc=0),(dr=1,dc=1)].
    """
    return ((0, 0), (0, 1), (1, 0), (1, 1))


def _project_mixed_14_28_vectorized(
    *,
    spatial_tokens: Any,
    token_patch_size: Any,
    token_row: Any,
    token_col: Any,
    grid_hw: Tuple[int, int],
    mlp1: Any,
    patch28_adapter: Any,
    stage_recorder: Any = None,
) -> Tuple[Any, str]:
    """Vectorized 14/28 projection for the restricted M2 path.

    The metadata has already passed the reference validator.  A scatter map of
    token top-lefts replaces the old per-output-cell Python ownership search;
    all Patch-28 adapter calls become one batched call.  The arithmetic and
    channel ordering are identical to the reference implementation.
    """
    bsz, _n, dim = spatial_tokens.shape
    gh, gw = (int(grid_hw[0]), int(grid_hw[1]))
    out_h, out_w = gh // 2, gw // 2
    device = spatial_tokens.device
    start = torch.full((bsz, gh * gw), -1, dtype=torch.long, device=device)
    start_ps = torch.zeros((bsz, gh * gw), dtype=torch.long, device=device)
    token_indices = torch.arange(spatial_tokens.shape[1], device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    starts = token_row.to(device=device, dtype=torch.long) * gw + token_col.to(device=device, dtype=torch.long)
    start.scatter_(1, starts, token_indices)
    start_ps.scatter_(1, starts, token_patch_size.to(device=device, dtype=torch.long))

    oh = torch.arange(out_h, device=device, dtype=torch.long).view(1, out_h, 1, 1)
    ow = torch.arange(out_w, device=device, dtype=torch.long).view(1, 1, out_w, 1)
    dr = torch.tensor((0, 0, 1, 1), device=device, dtype=torch.long).view(1, 1, 1, 4)
    dc = torch.tensor((0, 1, 0, 1), device=device, dtype=torch.long).view(1, 1, 1, 4)
    cell_r = (oh * 2 + dr).expand(1, out_h, out_w, 4).reshape(1, -1)
    cell_c = (ow * 2 + dc).expand(1, out_h, out_w, 4).reshape(1, -1)
    cell_flat = cell_r * gw + cell_c
    coarse_flat = ((cell_r // 2) * 2 * gw + (cell_c // 2) * 2)
    idx14 = start.gather(1, cell_flat.expand(bsz, -1)).reshape(bsz, out_h * out_w, 4)
    ps14 = start_ps.gather(1, cell_flat.expand(bsz, -1)).reshape(bsz, out_h * out_w, 4)
    idx28 = start.gather(1, coarse_flat.expand(bsz, -1)).reshape(bsz, out_h * out_w, 4)
    ps28 = start_ps.gather(1, coarse_flat.expand(bsz, -1)).reshape(bsz, out_h * out_w, 4)

    all_fine = (ps14 == 14).all(dim=-1)
    all_coarse = (ps28 == 28).all(dim=-1)
    if not bool((all_fine | all_coarse).all()):
        raise ValueError("Vectorized 14/28 projection encountered unsupported mixed output-group ownership")
    if stage_recorder is not None:
        stage_recorder.begin("token_gather_assembly")
    fine_group = spatial_tokens.unsqueeze(1).expand(-1, out_h * out_w, -1, -1).gather(
        2, idx14.clamp_min(0).unsqueeze(-1).expand(-1, -1, -1, dim)
    )
    fine_group = fine_group.reshape(bsz, out_h * out_w, 4 * dim)
    coarse_idx = idx28[:, :, 0].clamp_min(0)
    coarse_tokens = spatial_tokens.gather(1, coarse_idx.unsqueeze(-1).expand(-1, -1, dim))
    if stage_recorder is not None:
        stage_recorder.end("token_gather_assembly")
        stage_recorder.begin("sparse_projection_adapter")
    coarse_group = patch28_adapter(coarse_tokens)
    if stage_recorder is not None:
        stage_recorder.end("sparse_projection_adapter")
    groups = torch.where(all_fine.unsqueeze(-1), fine_group, coarse_group)
    if stage_recorder is not None:
        stage_recorder.begin("pretrained_mlp1")
    projected = mlp1(groups)
    if stage_recorder is not None:
        stage_recorder.end("pretrained_mlp1")
    return projected, "mixed_scale_exact14_plus_learned28_patch28adapter_plus_frozen_mlp1"


def project_mixed_scale_tokens(
    *,
    spatial_tokens: Any,      # [B,N,D] (no CLS)
    area_k: Any,              # [B,N]
    token_patch_size: Any,    # [B,N]
    token_row: Any,           # [B,N] fine-grid row (top-left, 14px units)
    token_col: Any,           # [B,N] fine-grid col (top-left, 14px units)
    token_height: Any,        # [B,N] height in fine-grid units
    token_width: Any,         # [B,N] width in fine-grid units
    grid_hw: Tuple[int, int], # fine grid (H,W), e.g. (32,32)
    mlp1: Any,
    patch28_adapter: Optional[Any] = None,
    patch56_adapter: Optional[Any] = None,
    vectorized: bool = False,
    stage_recorder: Any = None,
) -> Tuple[Optional[Any], str]:
    """Project mixed-scale spatial tokens through pretrained MLP1.

    Exactness / semantics:
    - Full dense 14-grid row-major: mathematically identical to original dense path
      (delegates to `project_dense_tokens`).
    - Mixed-scale 2x2 fine groups fully covered by four 14px tokens: exact per-group
      assembly in original InternVL v2 pixel-shuffle channel order, then original MLP1.
    - Groups covered by a single 28px token:
      - if `patch28_adapter` is provided (new opt-in mixed path): apply learned
        Patch28ToMLP1Adapter tokenwise (1024->4096) as a pre-MLP1 approximation,
        then apply original pretrained frozen MLP1 (4096->896). NOT dense-equivalent.
      - if `patch28_adapter` is None (legacy fallback): explicit uniform expansion
        (repeat 1024-d token into 4 shuffle slots) then original MLP1. NOT dense-
        equivalent; preserved only for backward-compatible fallback behavior.
    - Groups covered by a single 56px token:
      - if `patch56_adapter` is provided: learned Patch56ToMLP1Adapter maps the
        56px token to 4 pre-MLP1 group vectors (2x2 output groups) then original
        frozen MLP1 is applied. NOT dense-equivalent; structural/contract adapter only.
      - if `patch56_adapter` is None and `patch28_adapter` is provided: explicitly rejected (unsupported).
      - if no mixed adapters are provided: legacy uniform expansion (non-equivalent).

    Returns (projected_tokens, projection_mode). projected_tokens is [B, M, D_out]
    where M = (grid_h/2)*(grid_w/2).
    """
    _require_torch()
    if spatial_tokens.ndim != 3:
        return None, "blocked_sparse_mixed_scale_no_dense_pixel_shuffle"
    if mlp1 is None:
        return None, "no_mlp1"

    bsz, n, d = spatial_tokens.shape
    gh, gw = grid_hw
    gh = int(gh); gw = int(gw)
    if gh % 2 != 0 or gw % 2 != 0:
        return None, "blocked_invalid_grid_for_pixel_shuffle"
    out_h, out_w = gh // 2, gw // 2

    # Validate metadata shape alignment up front for clear errors.
    for _name, _t in (
        ("area_k", area_k),
        ("token_patch_size", token_patch_size),
        ("token_row", token_row),
        ("token_col", token_col),
        ("token_height", token_height),
        ("token_width", token_width),
    ):
        if not hasattr(_t, "ndim") or _t.ndim != 2 or tuple(_t.shape) != (bsz, n):
            raise ValueError(
                f"{_name} must have shape {(bsz, n)} to match spatial_tokens, got {getattr(_t, 'shape', None)}"
            )

    # Validate metadata up front (also for all-dense fast path).
    for b in range(bsz):
        seen: set = set()
        covered = [[False for _ in range(gw)] for _ in range(gh)]
        for i in range(n):
            ps = int(token_patch_size[b, i].item())
            r = int(token_row[b, i].item())
            c = int(token_col[b, i].item())
            th = int(token_height[b, i].item())
            tw = int(token_width[b, i].item())
            ak = int(area_k[b, i].item())
            if ps not in (14, 28, 56):
                raise ValueError(f"Unsupported token_patch_size {ps} at sample {b}, index {i}")
            if r % (ps // 14) != 0 or c % (ps // 14) != 0:
                raise ValueError(f"Token row/col ({r},{c}) not aligned to patch_size {ps}")
            if th != ps // 14 or tw != ps // 14:
                raise ValueError(f"Token height/width ({th},{tw}) inconsistent with patch_size {ps}")
            if ak != th * tw:
                raise ValueError(f"Token area_k {ak} inconsistent with height/width ({th},{tw}) at sample {b}, index {i}")
            if r < 0 or c < 0 or (r + th) > gh or (c + tw) > gw:
                raise ValueError(f"Token row/col/size ({r},{c},{th},{tw}) out of bounds for grid {grid_hw} at sample {b}, index {i}")
            key = (r, c)
            if key in seen:
                raise ValueError(f"Duplicate token at row/col {key} for sample {b}")
            seen.add(key)
            for rr in range(r, r + th):
                for cc in range(c, c + tw):
                    if covered[rr][cc]:
                        raise ValueError(f"Overlapping token coverage at fine cell {(rr,cc)} for sample {b}")
                    covered[rr][cc] = True
        if not all(all(row_cov) for row_cov in covered):
            raise ValueError(f"Incomplete token coverage for sample {b}: some fine cells are not covered")

    # Fast exact path.
    all_dense = True
    for b in range(bsz):
        if not can_use_dense_pixel_shuffle(
            token_patch_size=token_patch_size[b], token_row=token_row[b], token_col=token_col[b], grid_hw=grid_hw,
        ):
            all_dense = False
            break
    if all_dense:
        # Reuse original pixel shuffle+mlp1 logic via a minimal local shuffle equivalent to v2.
        def _ps_v2(x: Any) -> Any:
            scale = 0.5
            n_, h_, w_, c_ = x.size()
            x2 = x.view(n_, h_, int(w_ * scale), int(c_ / scale))
            x2 = x2.permute(0, 2, 1, 3).contiguous()
            x2 = x2.view(n_, int(w_ * scale), int(h_ * scale), int(c_ / (scale * scale)))
            x2 = x2.permute(0, 2, 1, 3).contiguous()
            return x2
        return project_dense_tokens(spatial_tokens=spatial_tokens, grid_hw=grid_hw, pixel_shuffle_fn=_ps_v2, mlp1=mlp1), "dense_pixel_shuffle_mlp1"

    if vectorized and patch28_adapter is not None and patch56_adapter is None and not bool((token_patch_size == 56).any()):
        return _project_mixed_14_28_vectorized(
            spatial_tokens=spatial_tokens,
            token_patch_size=token_patch_size,
            token_row=token_row,
            token_col=token_col,
            grid_hw=grid_hw,
            mlp1=mlp1,
            patch28_adapter=patch28_adapter,
            stage_recorder=stage_recorder,
        )

    order = _pixel_shuffle_channel_order_indices()
    out_batches = []
    used_non_equivalent_coarse = False

    for b in range(bsz):
        # Map fine-grid top-left (r,c) -> token index for this sample.
        key_to_idx: Dict[Tuple[int, int], int] = {}
        for i in range(n):
            ps = int(token_patch_size[b, i].item())
            r = int(token_row[b, i].item())
            c = int(token_col[b, i].item())
            th = int(token_height[b, i].item())
            tw = int(token_width[b, i].item())
            ak = int(area_k[b, i].item())
            # Basic validity checks.
            if ps not in (14, 28, 56):
                raise ValueError(f"Unsupported token_patch_size {ps} at sample {b}, index {i}")
            if r % (ps // 14) != 0 or c % (ps // 14) != 0:
                raise ValueError(f"Token row/col ({r},{c}) not aligned to patch_size {ps}")
            if th != ps // 14 or tw != ps // 14:
                raise ValueError(f"Token height/width ({th},{tw}) inconsistent with patch_size {ps}")
            if ak != th * tw:
                raise ValueError(f"Token area_k {ak} inconsistent with height/width ({th},{tw}) at sample {b}, index {i}")
            if r < 0 or c < 0 or (r + th) > gh or (c + tw) > gw:
                raise ValueError(f"Token row/col/size ({r},{c},{th},{tw}) out of bounds for grid {grid_hw} at sample {b}, index {i}")
            key = (r, c)
            if key in key_to_idx:
                raise ValueError(f"Duplicate token at row/col {key} for sample {b}")
            key_to_idx[key] = i

        group_inputs = []
        for oh in range(out_h):
            for ow in range(out_w):
                # The 4 fine cells covered by this post-shuffle group.
                cells = [(oh * 2 + dr, ow * 2 + dc) for dr, dc in order]
                owners = []
                for (r, c) in cells:
                    found = None
                    # owner is a token whose top-left covers (r,c); for valid quadtree, top-left is aligned.
                    # check 14,28,56 possible owners
                    for ps in (14, 28, 56):
                        step = ps // 14
                        rr = (r // step) * step
                        cc = (c // step) * step
                        idx = key_to_idx.get((rr, cc))
                        if idx is None:
                            continue
                        ps_i = int(token_patch_size[b, idx].item())
                        if ps_i != ps:
                            continue
                        th = int(token_height[b, idx].item())
                        tw = int(token_width[b, idx].item())
                        if rr <= r < rr + th and cc <= c < cc + tw:
                            found = (idx, ps_i, rr, cc)
                            break
                    if found is None:
                        raise ValueError(f"No token covers fine cell {(r,c)} for sample {b}")
                    owners.append(found)

                # Determine group case.
                idxs = [o[0] for o in owners]
                pss = [o[1] for o in owners]
                unique = list(dict.fromkeys(idxs))
                if len(unique) == 4 and all(ps == 14 for ps in pss):
                    # Exact case: 4 fine 14px tokens in pixel-shuffle channel order.
                    parts = [spatial_tokens[b, idxs[k]] for k in range(4)]
                    group_4096 = torch.cat(parts, dim=-1)
                elif len(unique) == 1 and pss[0] == 28:
                    tok = spatial_tokens[b, unique[0]]
                    if patch28_adapter is not None:
                        # Learned approximation: 1024-d 28px token -> 4096-d pre-MLP1 via
                        # existing Patch28ToMLP1Adapter, then frozen MLP1 applied below.
                        used_non_equivalent_coarse = True
                        group_4096 = patch28_adapter(tok.unsqueeze(0).unsqueeze(0)).reshape(-1)
                    elif patch56_adapter is not None:
                        raise ValueError(
                            f"28px token encountered but patch28_adapter was not provided "
                            f"(sample {b}, out_cell {(oh,ow)}). Enable/provide Patch28 adapter for 28px mixed-scale support."
                        )
                    else:
                        # Legacy non-equivalent fallback (backward-compatible only).
                        used_non_equivalent_coarse = True
                        group_4096 = torch.cat([tok, tok, tok, tok], dim=-1)
                elif len(unique) == 1 and pss[0] == 56:
                    if patch56_adapter is not None:
                        # Learned approximation: 56px token -> 4 pre-MLP1 group vectors (2x2 output groups).
                        # Deterministic spatial order: (oh_off,ow_off) in row-major within 56 region.
                        used_non_equivalent_coarse = True
                        tok = spatial_tokens[b, unique[0]]
                        groups_4 = patch56_adapter(tok.unsqueeze(0).unsqueeze(0)).reshape(4, -1)  # [4,4096]
                        rr, cc = owners[0][2], owners[0][3]  # token top-left in fine grid
                        oh_off = oh - (rr // 2)
                        ow_off = ow - (cc // 2)
                        if oh_off < 0 or oh_off > 1 or ow_off < 0 or ow_off > 1:
                            raise ValueError(
                                f"56px token group offset out of range for sample {b}, out_cell {(oh,ow)}: {(oh_off, ow_off)}"
                            )
                        group_4096 = groups_4[oh_off * 2 + ow_off]
                    elif patch28_adapter is not None:
                        raise ValueError(
                            f"56px token is unsupported in mixed adapter projection "
                            f"(sample {b}, out_cell {(oh,ow)}). Provide patch56_adapter for 56px mixed-scale support."
                        )
                    else:
                        # Legacy non-equivalent fallback (backward-compatible only).
                        used_non_equivalent_coarse = True
                        tok = spatial_tokens[b, unique[0]]
                        group_4096 = torch.cat([tok, tok, tok, tok], dim=-1)
                else:
                    raise ValueError(
                        f"Unsupported mixed-scale group ownership at sample {b}, out_cell {(oh,ow)}: "
                        f"owners={owners}. Expected 4x14, one 28 covering full group, or one 56 covering full group (legacy only)."
                    )
                if group_4096.shape[-1] != d * 4:
                    raise RuntimeError(f"Expected group feature dim {d*4}, got {tuple(group_4096.shape)}")
                group_inputs.append(group_4096)

        # [M, 4096]
        sample_in = torch.stack(group_inputs, dim=0)
        out_batches.append(sample_in)

    # Apply original pretrained MLP1 per sample/batch.
    batched = torch.stack(out_batches, dim=0)  # [B,M,4096]
    projected = mlp1(batched)
    if patch28_adapter is None:
        mode = "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse" if used_non_equivalent_coarse else "mixed_scale_exact_14_groups_plus_mlp1"
    else:
        mode = "mixed_scale_exact14_plus_learned28_patch28adapter_plus_frozen_mlp1" if used_non_equivalent_coarse else "mixed_scale_exact_14_groups_plus_mlp1"
    return projected, mode
