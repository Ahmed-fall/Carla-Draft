"""Deterministic multi-scale token selection for DriveSPLIT M2 (Batch 2).

Hierarchy (per 448x448 tile / any grid divisible by the 56-patch grouping):
- Super-coarse: 56x56 patches, area_k=16, grid (H/56, W/56)
- Coarse/base:  28x28 patches, area_k=4,  grid (H/28, W/28)  [rho=1.0 baseline]
- Fine:         14x14 patches, area_k=1,  grid (H/14, W/14)

Quadtree (no gaps/overlaps):
- One 56 token covers exactly 2x2 = 4 coarse-28 tokens.
- One 28 token covers exactly 2x2 = 4 fine-14 tokens.
- One 56 token therefore covers exactly 4x4 = 16 fine-14 tokens.

Selection rule (deterministic, budgeted by rho relative to base_num_tokens):
- base_num_tokens corresponds to all-coarse-28 tokens (area_k=4) for the full frame.
- rho == 1.0: keep all 28 tokens.
- rho < 1.0: merge some 28 groups into 56 tokens (coarsen) until budget is met.
- rho > 1.0: split some 28 tokens into 14 tokens (refine) until budget is met.

Split decisions are provided per eligible region:
- p_merge_56[i56]: probability/score to KEEP a 56-group merged as 56 (higher => merge).
  Used when rho < 1.0. Applied to 56-level regions.
- p_split_14[i28]: probability/score to SPLIT a 28 token into 4 14 tokens (higher => split).
  Used when rho > 1.0. Applied to 28-level regions.

This keeps one shared decision head architecture possible (same head can score regions);
the caller decides which score tensor to pass for which level. For Batch 2 we use
deterministic top-k on scores.

M3 owns rho generation/policy. M4 owns log-bias/baselines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for drivesplit.vision.selection")


@dataclass
class SelectionResult:
    tokens: Any                 # [B,N,D] or packed [sum_N,D] (caller packs)
    area_k: Any                 # [B,N] or packed [sum_N]
    token_patch_size: Any       # [B,N] or packed [sum_N] int (56/28/14)
    token_row: Any              # [B,N] top-left row in fine-14 grid units
    token_col: Any              # [B,N] top-left col in fine-14 grid units
    token_height: Any           # [B,N] height in fine-14 grid units
    token_width: Any            # [B,N] width in fine-14 grid units
    selected_mask_summary: Dict[str, Any]


def _as_batch_scores(scores: Any, bsz: int, n: int, *, device: Any, name: str) -> Any:
    _require_torch()
    if scores is None:
        return torch.zeros((bsz, n), device=device, dtype=torch.float32)
    if not isinstance(scores, torch.Tensor):
        scores = torch.as_tensor(scores, device=device)
    if scores.ndim == 1:
        if scores.shape[0] != n:
            raise ValueError(f"{name} has shape {tuple(scores.shape)} but expected ({n},) or (B,{n})")
        scores = scores.unsqueeze(0).expand(bsz, -1)
    elif scores.ndim == 2:
        if scores.shape != (bsz, n):
            raise ValueError(
                f"{name} has shape {tuple(scores.shape)} with last dim {scores.shape[-1]} "
                f"but expected ({bsz},{n})"
            )
    else:
        raise ValueError(f"{name} must be 1D or 2D, got shape {tuple(scores.shape)}")
    return scores.to(device=device, dtype=torch.float32)


def select_multiscale_quadtree(
    *,
    fine_tokens: Any,      # [B, N14, D] row-major over fine 14 grid
    coarse_tokens: Any,    # [B, N28, D] row-major over coarse 28 grid
    super_tokens: Any,     # [B, N56, D] row-major over super 56 grid
    fine_grid_hw: Tuple[int, int],
    coarse_grid_hw: Tuple[int, int],
    super_grid_hw: Tuple[int, int],
    rho: float,
    base_num_tokens: int,
    merge_scores_56: Optional[Any] = None,  # [B,N56] higher => merge 4x28 into 1x56 when rho<1
    split_scores_28: Optional[Any] = None,  # [B,N28] higher => split 1x28 into 4x14 when rho>1
) -> SelectionResult:
    """Select a non-overlapping quadtree token set covering the full image exactly once.

    All token inputs must be row-major with consistent grids:
      coarse_grid_hw == (super_h*2, super_w*2)
      fine_grid_hw   == (coarse_h*2, coarse_w*2)

    Budget policy (documented):
      requested_tokens = round(rho * base_num_tokens), clamped to [n56, n14].
      Feasible token counts from the all-28 baseline are n28 + 3*k for integer k
      (merge: k<0, -3 per 4x28->1x56; split: k>0, +3 per 1x28->4x14).
      The implementation selects the nearest feasible count (rounding k), and reports
      requested/achieved/budget_feasible in metadata. It never claims exact compliance
      when the requested count is not on the feasible lattice.
    """
    _require_torch()
    if not (isinstance(fine_tokens, torch.Tensor) and isinstance(coarse_tokens, torch.Tensor) and isinstance(super_tokens, torch.Tensor)):
        raise TypeError("fine_tokens/coarse_tokens/super_tokens must be torch.Tensors")
    if fine_tokens.ndim != 3 or coarse_tokens.ndim != 3 or super_tokens.ndim != 3:
        raise ValueError("token tensors must have shape [B,N,D]")
    bsz, n14, d = fine_tokens.shape
    bsz2, n28, d2 = coarse_tokens.shape
    bsz3, n56, d3 = super_tokens.shape
    if not (bsz == bsz2 == bsz3):
        raise ValueError(f"Batch mismatch: {bsz}, {bsz2}, {bsz3}")
    if not (d == d2 == d3):
        raise ValueError(f"Embed dim mismatch: {d}, {d2}, {d3}")
    sh, sw = super_grid_hw
    ch, cw = coarse_grid_hw
    fh, fw = fine_grid_hw
    if (ch, cw) != (sh * 2, sw * 2):
        raise ValueError(f"coarse_grid_hw {coarse_grid_hw} must be 2x super_grid_hw {super_grid_hw}")
    if (fh, fw) != (ch * 2, cw * 2):
        raise ValueError(f"fine_grid_hw {fine_grid_hw} must be 2x coarse_grid_hw {coarse_grid_hw}")
    if n56 != sh * sw or n28 != ch * cw or n14 != fh * fw:
        raise ValueError(
            f"Token counts do not match grids: n56={n56} expected {sh*sw}, n28={n28} expected {ch*cw}, n14={n14} expected {fh*fw}"
        )
    if base_num_tokens <= 0:
        raise ValueError("base_num_tokens must be positive")

    device = coarse_tokens.device
    merge_scores_56 = _as_batch_scores(merge_scores_56, bsz, n56, device=device, name="merge_scores_56")
    split_scores_28 = _as_batch_scores(split_scores_28, bsz, n28, device=device, name="split_scores_28")

    # Budget in token-count units (number of selected tokens).
    # rho=1.0 => all 28 tokens (base_num_tokens for this frame).
    requested_tokens = int(round(float(rho) * float(base_num_tokens)))
    min_tokens = n56                      # all 56
    max_tokens = n14                      # all 14
    requested_tokens_clamped = max(min_tokens, min(max_tokens, requested_tokens))

    # Feasibility: starting from all-28 baseline (n28), each merge gives -3 tokens
    # (4x28 -> 1x56) and each split gives +3 tokens (1x28 -> 4x14).
    # Therefore achievable counts are: n28 + 3*k, k integer in [-n56, n28].
    # (n28 - n56 = 3*n56, so min is feasible; n14 - n28 = 3*n28, so max is feasible.)
    # Requested counts not on this lattice are rounded to the nearest feasible count.
    k = int(round((requested_tokens_clamped - n28) / 3.0))
    k = max(-n56, min(n28, k))
    target_tokens = n28 + 3 * k
    # Safety clamp (should be redundant given k bounds).
    target_tokens = max(min_tokens, min(max_tokens, target_tokens))

    if k < 0:
        num_merges = -k
        num_splits = 0
    elif k > 0:
        num_merges = 0
        num_splits = k
    else:
        num_merges = 0
        num_splits = 0

    budget_feasible = (requested_tokens_clamped == target_tokens)

    # Precompute groupings.
    # super region (sr,sc) owns coarse indices (2*sr+dr, 2*sc+dc)
    super_to_coarse: List[List[int]] = []
    for sr in range(sh):
        for sc in range(sw):
            idxs = []
            for dr in range(2):
                for dc in range(2):
                    idxs.append((2 * sr + dr) * cw + (2 * sc + dc))
            super_to_coarse.append(idxs)

    coarse_to_fine: List[List[int]] = []
    for cr in range(ch):
        for cc in range(cw):
            idxs = []
            for dr in range(2):
                for dc in range(2):
                    idxs.append((2 * cr + dr) * fw + (2 * cc + dc))
            coarse_to_fine.append(idxs)

    out_tokens: List[Any] = []
    out_area: List[Any] = []
    out_ps: List[Any] = []
    out_row: List[Any] = []
    out_col: List[Any] = []
    out_h: List[Any] = []
    out_w: List[Any] = []

    for b in range(bsz):
        merged_mask = torch.zeros((n56,), dtype=torch.bool, device=device)
        if num_merges > 0:
            top_merge = torch.topk(merge_scores_56[b], k=num_merges, largest=True).indices
            merged_mask[top_merge] = True

        split_mask = torch.zeros((n28,), dtype=torch.bool, device=device)
        if num_splits > 0:
            # Cannot split coarse tokens that were merged into a 56 parent.
            eligible = torch.ones((n28,), dtype=torch.bool, device=device)
            for s_idx in torch.where(merged_mask)[0].tolist():
                eligible[super_to_coarse[int(s_idx)]] = False
            eligible_scores = split_scores_28[b].clone()
            eligible_scores[~eligible] = -1e9
            k = min(num_splits, int(eligible.sum().item()))
            if k > 0:
                top_split = torch.topk(eligible_scores, k=k, largest=True).indices
                split_mask[top_split] = True

        toks_b: List[Any] = []
        area_b: List[int] = []
        ps_b: List[int] = []
        row_b: List[int] = []
        col_b: List[int] = []
        h_b: List[int] = []
        w_b: List[int] = []

        # Emit in spatial order by super regions, then by coarse children, then fine children.
        for s_idx, (sr_sc, coarse_children) in enumerate(zip([(sr, sc) for sr in range(sh) for sc in range(sw)], super_to_coarse)):
            sr, sc = sr_sc
            if merged_mask[s_idx]:
                toks_b.append(super_tokens[b, s_idx])
                area_b.append(16)
                ps_b.append(56)
                row_b.append(sr * 4)  # in fine-14 grid units (56/14=4)
                col_b.append(sc * 4)
                h_b.append(4)
                w_b.append(4)
                continue

            for c_idx in coarse_children:
                cr, cc = divmod(c_idx, cw)
                if split_mask[c_idx]:
                    fine_children = coarse_to_fine[c_idx]
                    for f_idx in fine_children:
                        fr, fc = divmod(f_idx, fw)
                        toks_b.append(fine_tokens[b, f_idx])
                        area_b.append(1)
                        ps_b.append(14)
                        row_b.append(fr)
                        col_b.append(fc)
                        h_b.append(1)
                        w_b.append(1)
                else:
                    toks_b.append(coarse_tokens[b, c_idx])
                    area_b.append(4)
                    ps_b.append(28)
                    row_b.append(cr * 2)  # in fine-14 grid units (28/14=2)
                    col_b.append(cc * 2)
                    h_b.append(2)
                    w_b.append(2)

        out_tokens.append(torch.stack(toks_b, dim=0))
        out_area.append(torch.tensor(area_b, dtype=torch.long, device=device))
        out_ps.append(torch.tensor(ps_b, dtype=torch.long, device=device))
        out_row.append(torch.tensor(row_b, dtype=torch.long, device=device))
        out_col.append(torch.tensor(col_b, dtype=torch.long, device=device))
        out_h.append(torch.tensor(h_b, dtype=torch.long, device=device))
        out_w.append(torch.tensor(w_b, dtype=torch.long, device=device))

    # For fixed budgets (same num_merges/splits for all batch items), shapes match and can stack.
    # If variable later, caller can pack; we return stacked when possible.
    same_len = len({t.shape[0] for t in out_tokens}) == 1
    if same_len:
        tokens = torch.stack(out_tokens, dim=0)
        area = torch.stack(out_area, dim=0)
        ps = torch.stack(out_ps, dim=0)
        row = torch.stack(out_row, dim=0)
        col = torch.stack(out_col, dim=0)
        hh = torch.stack(out_h, dim=0)
        ww = torch.stack(out_w, dim=0)
    else:
        # Fall back to packed representation.
        tokens = torch.cat(out_tokens, dim=0)
        area = torch.cat(out_area, dim=0)
        ps = torch.cat(out_ps, dim=0)
        row = torch.cat(out_row, dim=0)
        col = torch.cat(out_col, dim=0)
        hh = torch.cat(out_h, dim=0)
        ww = torch.cat(out_w, dim=0)

    actual_tokens = int(tokens.shape[1]) if same_len else int(sum(t.shape[0] for t in out_tokens))
    if same_len and actual_tokens != target_tokens:
        raise RuntimeError(
            f"Selection invariant violated: achieved_tokens={actual_tokens} != target_tokens={target_tokens}. "
            f"num_merges={num_merges}, num_splits={num_splits}, n28={n28}"
        )
    summary = {
        "num_merges": int(num_merges),
        "num_splits": int(num_splits),
        "requested_tokens": int(requested_tokens),
        "requested_tokens_clamped": int(requested_tokens_clamped),
        "target_tokens": int(target_tokens),
        "achieved_tokens": int(actual_tokens),
        "budget_feasible": bool(budget_feasible),
        "budget_policy": "nearest_feasible_lattice_step3_from_all28",
        "base_num_tokens": int(base_num_tokens),
        "n_super": int(n56),
        "n_coarse": int(n28),
        "n_fine": int(n14),
    }
    return SelectionResult(
        tokens=tokens,
        area_k=area,
        token_patch_size=ps,
        token_row=row,
        token_col=col,
        token_height=hh,
        token_width=ww,
        selected_mask_summary=summary,
    )


def select_multiscale_quadtree_sequential(
    *,
    fine_tokens: Any,      # [B, N14, D] row-major over fine 14 grid
    coarse_tokens: Any,    # [B, N28, D] row-major over coarse 28 grid
    super_tokens: Any,     # [B, N56, D] row-major over super 56 grid
    fine_grid_hw: Tuple[int, int],
    coarse_grid_hw: Tuple[int, int],
    super_grid_hw: Tuple[int, int],
    split_probs_56: Any,   # [B,N56] probability to split 56 parent into 4x28 children
    split_probs_28: Any = None,  # [B,N28] probability to split 28 parent into 4x14 children (indexed by ORIGINAL 28 index)
    split_probs_28_active: Optional[Any] = None,  # optional flattened active-parent probs
    active_28_parent_indices: Optional[Any] = None,  # optional indices aligned with split_probs_28_active
    split_threshold: float = 0.5,
) -> SelectionResult:
    """Sequential coarse-to-fine quadtree selection (Phase A, no global top-k)."""
    _require_torch()
    if not (isinstance(fine_tokens, torch.Tensor) and isinstance(coarse_tokens, torch.Tensor) and isinstance(super_tokens, torch.Tensor)):
        raise TypeError("fine_tokens/coarse_tokens/super_tokens must be torch.Tensors")
    if fine_tokens.ndim != 3 or coarse_tokens.ndim != 3 or super_tokens.ndim != 3:
        raise ValueError("token tensors must have shape [B,N,D]")
    bsz, n14, d = fine_tokens.shape
    bsz2, n28, d2 = coarse_tokens.shape
    bsz3, n56, d3 = super_tokens.shape
    if not (bsz == bsz2 == bsz3):
        raise ValueError(f"Batch mismatch: {bsz}, {bsz2}, {bsz3}")
    if not (d == d2 == d3):
        raise ValueError(f"Embed dim mismatch: {d}, {d2}, {d3}")
    sh, sw = super_grid_hw
    ch, cw = coarse_grid_hw
    fh, fw = fine_grid_hw
    if (ch, cw) != (sh * 2, sw * 2):
        raise ValueError(f"coarse_grid_hw {coarse_grid_hw} must be 2x super_grid_hw {super_grid_hw}")
    if (fh, fw) != (ch * 2, cw * 2):
        raise ValueError(f"fine_grid_hw {fine_grid_hw} must be 2x coarse_grid_hw {coarse_grid_hw}")
    if n56 != sh * sw or n28 != ch * cw or n14 != fh * fw:
        raise ValueError(f"Token counts do not match grids: n56={n56} expected {sh*sw}, n28={n28} expected {ch*cw}, n14={n14} expected {fh*fw}")
    device = coarse_tokens.device
    p56 = _as_batch_scores(split_probs_56, bsz, n56, device=device, name="split_probs_56")
    if split_probs_28 is not None:
        p28_full = _as_batch_scores(split_probs_28, bsz, n28, device=device, name="split_probs_28")
    else:
        p28_full = torch.zeros((bsz, n28), device=device, dtype=torch.float32)
        if split_probs_28_active is not None:
            if active_28_parent_indices is None:
                raise ValueError("active_28_parent_indices is required when split_probs_28_active is provided")
            if isinstance(active_28_parent_indices, torch.Tensor):
                idx_t = active_28_parent_indices.to(device=device, dtype=torch.long)
                if idx_t.ndim == 1:
                    idx_t = idx_t.unsqueeze(0).expand(bsz, -1)
            else:
                if len(active_28_parent_indices) > 0 and isinstance(active_28_parent_indices[0], int):
                    idx_t = torch.tensor(active_28_parent_indices, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
                else:
                    idx_t = None
            if isinstance(split_probs_28_active, torch.Tensor):
                probs_t = split_probs_28_active.to(device=device, dtype=torch.float32)
                if probs_t.ndim == 1:
                    probs_t = probs_t.unsqueeze(0).expand(bsz, -1)
            else:
                probs_t = None
            if isinstance(idx_t, torch.Tensor) and isinstance(probs_t, torch.Tensor):
                if idx_t.shape != probs_t.shape:
                    raise ValueError("active_28_parent_indices and split_probs_28_active must have same shape")
                for b in range(bsz):
                    p28_full[b, idx_t[b]] = probs_t[b]
            else:
                for b in range(bsz):
                    idxs = active_28_parent_indices[b] if (len(active_28_parent_indices) == bsz) else active_28_parent_indices
                    probs = split_probs_28_active[b] if (len(split_probs_28_active) == bsz) else split_probs_28_active
                    for idx, pr in zip(idxs, probs):
                        p28_full[b, int(idx)] = float(pr)
    super_to_coarse: List[List[int]] = []
    for sr in range(sh):
        for sc in range(sw):
            idxs = []
            for dr in range(2):
                for dc in range(2):
                    idxs.append((2 * sr + dr) * cw + (2 * sc + dc))
            super_to_coarse.append(idxs)
    coarse_to_fine: List[List[int]] = []
    for cr in range(ch):
        for cc in range(cw):
            idxs = []
            for dr in range(2):
                for dc in range(2):
                    idxs.append((2 * cr + dr) * fw + (2 * cc + dc))
            coarse_to_fine.append(idxs)
    out_tokens: List[Any] = []
    out_area: List[Any] = []
    out_ps: List[Any] = []
    out_row: List[Any] = []
    out_col: List[Any] = []
    out_h: List[Any] = []
    out_w: List[Any] = []
    split56_counts: List[int] = []
    split28_counts: List[int] = []
    active28_counts: List[int] = []
    for b in range(bsz):
        toks_b: List[Any] = []
        area_b: List[int] = []
        ps_b: List[int] = []
        row_b: List[int] = []
        col_b: List[int] = []
        h_b: List[int] = []
        w_b: List[int] = []
        n_split56 = 0
        n_split28 = 0
        n_active28 = 0
        for s_idx, (sr_sc, coarse_children) in enumerate(zip([(sr, sc) for sr in range(sh) for sc in range(sw)], super_to_coarse)):
            sr, sc = sr_sc
            split56 = bool(float(p56[b, s_idx].item()) > float(split_threshold))
            if not split56:
                toks_b.append(super_tokens[b, s_idx])
                area_b.extend([16]); ps_b.extend([56])
                row_b.extend([sr * 4]); col_b.extend([sc * 4]); h_b.extend([4]); w_b.extend([4])
                continue
            n_split56 += 1
            for c_idx in coarse_children:
                n_active28 += 1
                cr, cc = divmod(c_idx, cw)
                split28 = bool(float(p28_full[b, c_idx].item()) > float(split_threshold))
                if split28:
                    n_split28 += 1
                    fine_children = coarse_to_fine[c_idx]
                    for f_idx in fine_children:
                        fr, fc = divmod(f_idx, fw)
                        toks_b.append(fine_tokens[b, f_idx])
                        area_b.append(1); ps_b.append(14)
                        row_b.append(fr); col_b.append(fc); h_b.append(1); w_b.append(1)
                else:
                    toks_b.append(coarse_tokens[b, c_idx])
                    area_b.append(4); ps_b.append(28)
                    row_b.append(cr * 2); col_b.append(cc * 2); h_b.append(2); w_b.append(2)
        out_tokens.append(torch.stack(toks_b, dim=0))
        out_area.append(torch.tensor(area_b, dtype=torch.long, device=device))
        out_ps.append(torch.tensor(ps_b, dtype=torch.long, device=device))
        out_row.append(torch.tensor(row_b, dtype=torch.long, device=device))
        out_col.append(torch.tensor(col_b, dtype=torch.long, device=device))
        out_h.append(torch.tensor(h_b, dtype=torch.long, device=device))
        out_w.append(torch.tensor(w_b, dtype=torch.long, device=device))
        split56_counts.append(n_split56)
        split28_counts.append(n_split28)
        active28_counts.append(n_active28)
    same_len = len({t.shape[0] for t in out_tokens}) == 1
    if same_len:
        tokens = torch.stack(out_tokens, dim=0); area = torch.stack(out_area, dim=0); ps = torch.stack(out_ps, dim=0)
        row = torch.stack(out_row, dim=0); col = torch.stack(out_col, dim=0); hh = torch.stack(out_h, dim=0); ww = torch.stack(out_w, dim=0)
    else:
        tokens = torch.cat(out_tokens, dim=0); area = torch.cat(out_area, dim=0); ps = torch.cat(out_ps, dim=0)
        row = torch.cat(out_row, dim=0); col = torch.cat(out_col, dim=0); hh = torch.cat(out_h, dim=0); ww = torch.cat(out_w, dim=0)
    actual_tokens = int(tokens.shape[1]) if same_len else int(sum(t.shape[0] for t in out_tokens))
    summary = {
        "mode": "sequential_split_p_gt_0_5",
        "split_threshold": float(split_threshold),
        "num_split_56": split56_counts[0] if len(set(split56_counts)) == 1 else split56_counts,
        "num_active_28_parents": active28_counts[0] if len(set(active28_counts)) == 1 else active28_counts,
        "num_split_28": split28_counts[0] if len(set(split28_counts)) == 1 else split28_counts,
        "requested_tokens": None,
        "target_tokens": None,
        "achieved_tokens": int(actual_tokens),
        "budget_feasible": None,
        "budget_policy": "none_phase_a_sequential_p_gt_0_5",
        "base_num_tokens": None,
        "n_super": int(n56),
        "n_coarse": int(n28),
        "n_fine": int(n14),
    }
    return SelectionResult(
        tokens=tokens, area_k=area, token_patch_size=ps, token_row=row, token_col=col,
        token_height=hh, token_width=ww, selected_mask_summary=summary,
    )


def _stable_argsort(values: Any, *, descending: bool = False) -> Any:
    _require_torch()
    # Deterministic tie-breaking for torch versions with/without stable kwarg.
    try:
        return torch.argsort(values, descending=descending, stable=True)
    except TypeError:
        if not descending:
            return torch.argsort(values, descending=False)
        # Descending stable fallback: negate values and preserve original index for ties.
        idx = torch.arange(values.numel(), device=values.device)
        return torch.argsort((-values.to(torch.float64), idx), dim=0, stable=False)[..., 0] if False else torch.argsort(values, descending=True)


def _log_prob_safe(p: float, eps: float = 1e-6) -> float:
    p = min(1.0 - eps, max(eps, float(p)))
    return math.log(p)


def _validate_faithful_budget_inputs(*, rho: Any, base_num_tokens: Any, p56: Any, p28: Any, n56: int, n28: int) -> Tuple[float, int]:
    _require_torch()
    if isinstance(rho, bool) or not isinstance(rho, (int, float)):
        raise TypeError(f"rho must be a finite real number, got {type(rho).__name__}")
    rho_f = float(rho)
    if not math.isfinite(rho_f) or rho_f < 0.0:
        raise ValueError(f"rho must be finite and >= 0, got {rho!r}")
    if isinstance(base_num_tokens, bool) or not isinstance(base_num_tokens, int):
        raise TypeError(f"base_num_tokens must be a positive int, got {type(base_num_tokens).__name__}")
    if base_num_tokens <= 0:
        raise ValueError("base_num_tokens must be positive")
    for name, t, n in (("split_probs_56", p56, n56), ("split_probs_28", p28, n28)):
        if t.shape[-1] != n:
            raise ValueError(f"{name} last dim must be {n}, got {tuple(t.shape)}")
        if not torch.isfinite(t).all():
            raise ValueError(f"{name} must be finite")
        if ((t < 0.0) | (t > 1.0)).any():
            raise ValueError(f"{name} must be within [0,1]")
    return rho_f, int(base_num_tokens)


@lru_cache(maxsize=32)
def _faithful_quadtree_topology(
    sh: int, sw: int, ch: int, cw: int, fh: int, fw: int
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...]]:
    """Cache immutable row-major parent/child index topology."""
    super_to_coarse = tuple(
        tuple((sr * 2 + dr) * cw + (sc * 2 + dc) for dr in range(2) for dc in range(2))
        for sr in range(sh) for sc in range(sw)
    )
    coarse_to_fine = tuple(
        tuple((cr * 2 + dr) * fw + (cc * 2 + dc) for dr in range(2) for dc in range(2))
        for cr in range(ch) for cc in range(cw)
    )
    return super_to_coarse, coarse_to_fine


def _group_options_56(
    p56_g: float,
    p28_children: List[float],
    *,
    eps: float = 1e-6,
    allow_patch56: bool = True,
) -> List[Dict[str, Any]]:
    """Enumerate valid local options for one 56-group.

    Objective (faithful Bernoulli decisions, active decisions only):
      merge (56 leaf):          log(1-p56)
      split56 + child keep28:   log(p56) + log(1-p28_i)
      split56 + child split14:  log(p56) + log(p28_i)
    Children under merged 56 are inactive and contribute no term.
    """
    opts: List[Dict[str, Any]] = []
    # Merge to 56 is disabled for the restricted 14/28 validation path.
    if allow_patch56:
        opts.append({
            "cost": 1,
            "score": _log_prob_safe(1.0 - p56_g, eps),
            "merged": True,
            "child_split": [False, False, False, False],
        })
    # Split 56, then choose each 28 child.
    base_score = _log_prob_safe(p56_g, eps)
    # 4 children => 16 combinations.
    for mask in range(16):
        child_split = [((mask >> i) & 1) == 1 for i in range(4)]
        cost = 4 + 3 * sum(1 for x in child_split if x)
        score = base_score
        for i, do_split in enumerate(child_split):
            p = p28_children[i]
            score += _log_prob_safe(p if do_split else (1.0 - p), eps)
        opts.append({"cost": cost, "score": score, "merged": False, "child_split": child_split})
    # Keep best option per cost (exact for this group's score contribution).
    best: Dict[int, Dict[str, Any]] = {}
    for o in opts:
        c = int(o["cost"])
        prev = best.get(c)
        if prev is None or o["score"] > prev["score"] or (o["score"] == prev["score"] and (o["merged"] and not prev["merged"])):
            best[c] = o
    return [best[c] for c in sorted(best.keys())]


def _solve_budgeted_group_dp(
    group_options: List[List[Dict[str, Any]]],
    *,
    target_tokens: int,
    n56: int,
    n14: int,
) -> List[Dict[str, Any]]:
    """Exact global DP over per-group options for fixed target token count."""
    # dp cost range is [n56, n14].
    size = n14 + 1
    neg_inf = -1e30
    dp = [neg_inf] * size
    choice: List[List[Optional[int]]] = [[None] * size for _ in range(len(group_options))]
    dp[0] = 0.0
    for gi, opts in enumerate(group_options):
        new_dp = [neg_inf] * size
        new_choice: List[Optional[int]] = [None] * size
        for cost in range(0, n14 + 1):
            prev = dp[cost]
            if prev <= neg_inf / 2:
                continue
            for oi, o in enumerate(opts):
                nc = cost + int(o["cost"])
                if nc > n14:
                    continue
                ns = prev + float(o["score"])
                if ns > new_dp[nc] or (ns == new_dp[nc] and new_choice[nc] is None):
                    new_dp[nc] = ns
                    new_choice[nc] = oi
        dp = new_dp
        choice[gi] = new_choice
    if target_tokens < 0 or target_tokens > n14 or choice[-1][target_tokens] is None:
        raise RuntimeError(f"No valid hierarchical configuration for target_tokens={target_tokens}")
    # backtrack
    selected: List[Optional[Dict[str, Any]]] = [None] * len(group_options)
    cost = target_tokens
    for gi in range(len(group_options) - 1, -1, -1):
        oi = choice[gi][cost]
        if oi is None:
            raise RuntimeError(f"DP backtrack failed at group {gi} cost {cost}")
        o = group_options[gi][oi]
        selected[gi] = o
        cost -= int(o["cost"])
    if cost != 0:
        raise RuntimeError(f"DP backtrack cost mismatch: residual {cost}")
    return [s for s in selected if s is not None]


def select_multiscale_quadtree_faithful_budgeted(
    *,
    fine_tokens: Any,      # [B, N14, D] row-major over fine 14 grid
    coarse_tokens: Any,    # [B, N28, D] row-major over coarse 28 grid
    super_tokens: Any,     # [B, N56, D] row-major over super 56 grid
    fine_grid_hw: Tuple[int, int],
    coarse_grid_hw: Tuple[int, int],
    super_grid_hw: Tuple[int, int],
    split_probs_56: Any,   # [B,N56] faithful split prob for 56->4x28
    split_probs_28: Any,   # [B,N28] faithful split prob for 28->4x14
    rho: float,
    base_num_tokens: int,
    allow_patch56: bool = True,
    optimized_topology: bool = True,
) -> SelectionResult:
    """Budget-aware faithful quadtree selection (mixed-regime exact DP).

    Objective (faithful active Bernoulli decisions only):
      - 56 parent not split: log(1-p56_g)
      - 56 parent split:     log(p56_g) + sum_i log(p28_i) or log(1-p28_i)
      - 28 decisions under merged 56 are inactive and excluded.

    Optimization:
      - enumerate valid per-56-group states (merge56 / split56+child keep/split),
      - exact global DP over groups for the nearest feasible lattice target.

    Budget contract:
      - dense_baseline_tokens := base_num_tokens (caller-provided; unit is caller's token space)
      - requested_tokens := round(rho * dense_baseline_tokens)
      - feasible lattice: n28 + 3*k (same as quadtree), target is nearest feasible.
    """
    _require_torch()
    if not (isinstance(fine_tokens, torch.Tensor) and isinstance(coarse_tokens, torch.Tensor) and isinstance(super_tokens, torch.Tensor)):
        raise TypeError("fine_tokens/coarse_tokens/super_tokens must be torch.Tensors")
    if fine_tokens.ndim != 3 or coarse_tokens.ndim != 3 or super_tokens.ndim != 3:
        raise ValueError("token tensors must have shape [B,N,D]")
    bsz, n14, d = fine_tokens.shape
    bsz2, n28, d2 = coarse_tokens.shape
    bsz3, n56, d3 = super_tokens.shape
    if not (bsz == bsz2 == bsz3):
        raise ValueError(f"Batch mismatch: {bsz}, {bsz2}, {bsz3}")
    if not (d == d2 == d3):
        raise ValueError(f"Embed dim mismatch: {d}, {d2}, {d3}")
    sh, sw = super_grid_hw
    ch, cw = coarse_grid_hw
    fh, fw = fine_grid_hw
    if (ch, cw) != (sh * 2, sw * 2):
        raise ValueError(f"coarse_grid_hw {coarse_grid_hw} must be 2x super_grid_hw {super_grid_hw}")
    if (fh, fw) != (ch * 2, cw * 2):
        raise ValueError(f"fine_grid_hw {fine_grid_hw} must be 2x coarse_grid_hw {coarse_grid_hw}")
    if n56 != sh * sw or n28 != ch * cw or n14 != fh * fw:
        raise ValueError(
            f"Token counts do not match grids: n56={n56} expected {sh*sw}, n28={n28} expected {ch*cw}, n14={n14} expected {fh*fw}"
        )

    device = coarse_tokens.device
    p56 = _as_batch_scores(split_probs_56, bsz, n56, device=device, name="split_probs_56")
    p28 = _as_batch_scores(split_probs_28, bsz, n28, device=device, name="split_probs_28")
    rho_f, base_n = _validate_faithful_budget_inputs(rho=rho, base_num_tokens=base_num_tokens, p56=p56, p28=p28, n56=n56, n28=n28)

    requested_tokens = int(round(rho_f * float(base_n)))
    min_tokens = n56
    max_tokens = n14
    requested_tokens_clamped = max(min_tokens, min(max_tokens, requested_tokens))
    k = int(round((requested_tokens_clamped - n28) / 3.0))
    k = max(-n56, min(n28, k))
    target_tokens = n28 + 3 * k
    target_tokens = max(min_tokens, min(max_tokens, target_tokens))
    budget_feasible = (requested_tokens_clamped == target_tokens)

    # Precompute/cache groupings. The reference branch retains the original
    # per-call construction for independent ablation timings.
    if optimized_topology:
        # Copy probabilities to CPU once rather than synchronizing the CUDA
        # stream for every scalar .item() in the DP setup.
        super_to_coarse, coarse_to_fine = _faithful_quadtree_topology(sh, sw, ch, cw, fh, fw)
        p56_cpu = p56.detach().to(device="cpu", dtype=torch.float32).tolist()
        p28_cpu = p28.detach().to(device="cpu", dtype=torch.float32).tolist()
    else:
        super_to_coarse = [
            [(sr * 2 + dr) * cw + (sc * 2 + dc) for dr in range(2) for dc in range(2)]
            for sr in range(sh) for sc in range(sw)
        ]
        coarse_to_fine = [
            [(cr * 2 + dr) * fw + (cc * 2 + dc) for dr in range(2) for dc in range(2)]
            for cr in range(ch) for cc in range(cw)
        ]
        p56_cpu = p28_cpu = None

    out_tokens: List[Any] = []
    out_area: List[Any] = []
    out_ps: List[Any] = []
    out_row: List[Any] = []
    out_col: List[Any] = []
    out_h: List[Any] = []
    out_w: List[Any] = []
    out_split56: List[int] = []
    out_split28: List[int] = []
    out_scores: List[float] = []

    for b in range(bsz):
        group_options: List[List[Dict[str, Any]]] = []
        for s_idx in range(n56):
            children = super_to_coarse[s_idx]
            if optimized_topology:
                p56_g = float(p56_cpu[b][s_idx])
                p28_children = [float(p28_cpu[b][c_idx]) for c_idx in children]
            else:
                p56_g = float(p56[b, s_idx].item())
                p28_children = [float(p28[b, c_idx].item()) for c_idx in children]
            group_options.append(_group_options_56(p56_g, p28_children, eps=1e-6, allow_patch56=allow_patch56))
        chosen = _solve_budgeted_group_dp(group_options, target_tokens=target_tokens, n56=n56, n14=n14)

        toks_b: List[Any] = []
        area_b: List[int] = []; ps_b: List[int] = []
        row_b: List[int] = []; col_b: List[int] = []; h_b: List[int] = []; w_b: List[int] = []
        n_split56 = 0; n_split28 = 0; score_sum = 0.0
        for s_idx, opt in enumerate(chosen):
            sr, sc = divmod(s_idx, sw)
            score_sum += float(opt["score"])
            if opt["merged"]:
                toks_b.append(super_tokens[b, s_idx])
                area_b.append(16); ps_b.append(56)
                row_b.append(sr * 4); col_b.append(sc * 4); h_b.append(4); w_b.append(4)
                continue
            n_split56 += 1
            for local_i, c_idx in enumerate(super_to_coarse[s_idx]):
                cr, cc = divmod(c_idx, cw)
                if bool(opt["child_split"][local_i]):
                    n_split28 += 1
                    for f_idx in coarse_to_fine[c_idx]:
                        fr, fc = divmod(f_idx, fw)
                        toks_b.append(fine_tokens[b, f_idx])
                        area_b.append(1); ps_b.append(14)
                        row_b.append(fr); col_b.append(fc); h_b.append(1); w_b.append(1)
                else:
                    toks_b.append(coarse_tokens[b, c_idx])
                    area_b.append(4); ps_b.append(28)
                    row_b.append(cr * 2); col_b.append(cc * 2); h_b.append(2); w_b.append(2)

        out_tokens.append(torch.stack(toks_b, dim=0))
        out_area.append(torch.tensor(area_b, dtype=torch.long, device=device))
        out_ps.append(torch.tensor(ps_b, dtype=torch.long, device=device))
        out_row.append(torch.tensor(row_b, dtype=torch.long, device=device))
        out_col.append(torch.tensor(col_b, dtype=torch.long, device=device))
        out_h.append(torch.tensor(h_b, dtype=torch.long, device=device))
        out_w.append(torch.tensor(w_b, dtype=torch.long, device=device))
        out_split56.append(int(n_split56))
        out_split28.append(int(n_split28))
        out_scores.append(float(score_sum))

    same_len = len({t.shape[0] for t in out_tokens}) == 1
    if same_len:
        tokens = torch.stack(out_tokens, dim=0)
        area = torch.stack(out_area, dim=0); ps = torch.stack(out_ps, dim=0)
        row = torch.stack(out_row, dim=0); col = torch.stack(out_col, dim=0)
        hh = torch.stack(out_h, dim=0); ww = torch.stack(out_w, dim=0)
    else:
        tokens = torch.cat(out_tokens, dim=0)
        area = torch.cat(out_area, dim=0); ps = torch.cat(out_ps, dim=0)
        row = torch.cat(out_row, dim=0); col = torch.cat(out_col, dim=0)
        hh = torch.cat(out_h, dim=0); ww = torch.cat(out_w, dim=0)

    actual_tokens = int(tokens.shape[1]) if same_len else int(sum(t.shape[0] for t in out_tokens))
    if same_len and actual_tokens != target_tokens:
        raise RuntimeError(
            f"Selection invariant violated: achieved_tokens={actual_tokens} != target_tokens={target_tokens}. n28={n28}"
        )

    merges_per_b = [int(n56 - s56) for s56 in out_split56]
    summary = {
        "num_merges": merges_per_b[0] if bsz == 1 else merges_per_b,
        "num_splits": int(out_split28[0]) if bsz == 1 else int(sum(out_split28)),
        "num_split_56": out_split56,
        "num_split_28": out_split28,
        "requested_tokens": int(requested_tokens),
        "requested_tokens_clamped": int(requested_tokens_clamped),
        "target_tokens": int(target_tokens),
        "achieved_tokens": int(actual_tokens),
        "budget_feasible": bool(budget_feasible),
        "budget_policy": "exact_dp_mixed_regime_faithful_active_loglik",
        "optimization_method": "group_dp_global_token_budget",
        "objective": "maximize_sum_active_logprob_split_merge",
        "objective_score": out_scores[0] if bsz == 1 else out_scores,
        "dense_baseline_tokens": int(base_n),
        "base_num_tokens": int(base_n),
        "rho_requested": float(rho_f),
        "effective_rho": float(actual_tokens) / float(base_n),
        "n_super": int(n56),
        "n_coarse": int(n28),
        "n_fine": int(n14),
        "allow_patch56": bool(allow_patch56),
    }
    return SelectionResult(tokens=tokens, area_k=area, token_patch_size=ps, token_row=row, token_col=col, token_height=hh, token_width=ww, selected_mask_summary=summary)


# Compatibility spelling used by the first M2 test/API draft.  Keep the
# canonical implementation name above while allowing downstream callers that
# adopted the earlier word order to resolve the same implementation.
select_multiscale_quadtree_budgeted_faithful = select_multiscale_quadtree_faithful_budgeted
