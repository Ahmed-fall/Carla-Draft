"""Member 3: build the mixed 28 / 56 px token set from a per-region keep mask.

M2's ``select_multiscale_quadtree`` chooses *how many* regions to merge from ``rho`` and then *which*
by top-k on scores. The budget policy decides both at once (threshold mode gives a per-frame token
count), so it needs to assemble tokens from an explicit mask. This module does that in M2's exact
emission order and metadata convention, so M2's sparse encoder (``build_sparse_positional_embeddings``)
and M4's Patch-Area Log-Bias consume the result unchanged:

* super regions in row-major order; a merged region emits its 56 px token (``area_k = 16``);
* a kept region emits its four 28 px children in (row, col) order (0,0), (0,1), (1,0), (1,1)
  (``area_k = 4``);
* ``row``, ``col``, ``height``, ``width`` in fine 14 px grid units.

When every frame has the same count the outputs are stacked ``[B, N, D]``; otherwise they are packed
``[sum_N, D]`` with ``cu_seqlens`` (FlashAttention varlen convention, as M2's packing).
Equality with M2's selection for the same mask is tested when M2's ``selection.py`` is present.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch


@dataclass
class AssembledTokens:
    tokens: torch.Tensor  # [B, N, D] stacked or [sum_N, D] packed
    area_k: torch.Tensor
    token_patch_size: torch.Tensor
    token_row: torch.Tensor
    token_col: torch.Tensor
    token_height: torch.Tensor
    token_width: torch.Tensor
    sample_lengths: Tuple[int, ...]
    cu_seqlens: torch.Tensor  # [B + 1] int32
    packed: bool

    def summary(self) -> Dict[str, Any]:
        return {"sample_lengths": list(self.sample_lengths), "packed": self.packed,
                "max_seqlen": max(self.sample_lengths) if self.sample_lengths else 0}


def _layout(super_hw: Tuple[int, int], device: Any) -> Dict[str, torch.Tensor]:
    """Per region: emission metadata for the merged case and for the kept (4 children) case."""
    sh, sw = super_hw
    cw = 2 * sw
    sr = torch.arange(sh, device=device).repeat_interleave(sw)
    sc = torch.arange(sw, device=device).repeat(sh)
    dr = torch.tensor([0, 0, 1, 1], device=device)
    dc = torch.tensor([0, 1, 0, 1], device=device)
    cr = 2 * sr[:, None] + dr[None, :]  # [N, 4] coarse rows
    cc = 2 * sc[:, None] + dc[None, :]
    return {"sr": sr, "sc": sc, "child_idx": cr * cw + cc, "cr": cr, "cc": cc}


def assemble_from_keep_mask(
    coarse_tokens: torch.Tensor,
    super_tokens: torch.Tensor,
    keep: torch.Tensor,
    super_hw: Tuple[int, int],
) -> AssembledTokens:
    """``coarse [B, 4N, D]`` (row-major 28 px grid), ``super [B, N, D]``, ``keep [B, N]`` bool."""
    if coarse_tokens.ndim != 3 or super_tokens.ndim != 3:
        raise ValueError("coarse_tokens and super_tokens must be [B, N, D]")
    bsz, n, _ = super_tokens.shape
    sh, sw = super_hw
    if sh * sw != n or coarse_tokens.shape[1] != 4 * n or coarse_tokens.shape[0] != bsz:
        raise ValueError(f"grid {super_hw} does not match tokens {tuple(super_tokens.shape)} / {tuple(coarse_tokens.shape)}")
    keep = torch.as_tensor(keep, device=super_tokens.device).bool().reshape(bsz, n)
    lay = _layout(super_hw, super_tokens.device)

    toks: List[torch.Tensor] = []
    metas: List[torch.Tensor] = []  # [n_b, 6]: area, patch, row, col, h, w
    for b in range(bsz):
        parts, meta = [], []
        for i in range(n):
            if bool(keep[b, i]):
                idx = lay["child_idx"][i]
                parts.append(coarse_tokens[b, idx])
                m = torch.stack([torch.full((4,), 4), torch.full((4,), 28), 2 * lay["cr"][i].cpu(),
                                 2 * lay["cc"][i].cpu(), torch.full((4,), 2), torch.full((4,), 2)], dim=-1)
            else:
                parts.append(super_tokens[b, i:i + 1])
                m = torch.tensor([[16, 56, 4 * int(lay["sr"][i]), 4 * int(lay["sc"][i]), 4, 4]])
            meta.append(m)
        toks.append(torch.cat(parts, dim=0))
        metas.append(torch.cat(meta, dim=0).to(device=super_tokens.device, dtype=torch.long))

    lengths = tuple(int(t.shape[0]) for t in toks)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lengths), 0).tolist()), dtype=torch.int32,
                      device=super_tokens.device)
    same = len(set(lengths)) == 1
    if same:
        tokens = torch.stack(toks, dim=0)
        meta_all = torch.stack(metas, dim=0)  # [B, N, 6]
    else:
        tokens = torch.cat(toks, dim=0)
        meta_all = torch.cat(metas, dim=0)  # [sum_N, 6]
    return AssembledTokens(
        tokens=tokens, area_k=meta_all[..., 0], token_patch_size=meta_all[..., 1], token_row=meta_all[..., 2],
        token_col=meta_all[..., 3], token_height=meta_all[..., 4], token_width=meta_all[..., 5],
        sample_lengths=lengths, cu_seqlens=cu, packed=not same,
    )
