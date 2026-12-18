"""Portable contracts used by the external SimLingo integration.

This module deliberately does not vendor or import SimLingo.  The external
checkout calls :func:`compact_image_placeholders` immediately after its
visual encoder has produced per-sample projected tokens and before language
attention.  The function removes unused IMG_CONTEXT slots; it never pads
visual slots back to the dense budget and never truncates visual features.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence

import torch


@dataclass(frozen=True)
class DynamicPlaceholderBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    lengths: tuple[int, ...]
    removed_placeholders: tuple[int, ...]
    keep_masks: tuple[torch.Tensor, ...]


def compact_image_placeholders(
    input_ids: torch.Tensor,
    *,
    image_token_id: int,
    visual_token_counts: Sequence[int],
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    pad_token_id: int = 0,
) -> DynamicPlaceholderBatch:
    """Remove unused image placeholders independently for every batch item.

    ``input_ids`` may contain a dense NP*256 image placeholder allocation.
    Each sample must have at least as many placeholders as projected visual
    tokens.  The first ``N`` placeholders retain their original ordering and
    all remaining placeholder positions are removed.  Non-image tokens retain
    their relative order.  Returned rows are left-padded only by ordinary
    padding at the end, with masks and contiguous position IDs rebuilt.
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("input_ids must be a rank-2 tensor [B,S]")
    bsz, _ = input_ids.shape
    if len(visual_token_counts) != bsz:
        raise ValueError(f"visual_token_counts has {len(visual_token_counts)} items, expected batch {bsz}")
    if attention_mask is not None and tuple(attention_mask.shape) != tuple(input_ids.shape):
        raise ValueError("attention_mask must have the same [B,S] shape as input_ids")
    if position_ids is not None and tuple(position_ids.shape) != tuple(input_ids.shape):
        raise ValueError("position_ids must have the same [B,S] shape as input_ids")

    rows: List[torch.Tensor] = []
    attn_rows: List[torch.Tensor] = []
    pos_rows: List[torch.Tensor] = []
    removed: List[int] = []
    keep_masks: List[torch.Tensor] = []
    for b, requested in enumerate(visual_token_counts):
        n_visual = int(requested)
        if n_visual < 0:
            raise ValueError(f"visual token count for sample {b} must be non-negative")
        ids = input_ids[b]
        image_positions = torch.where(ids == int(image_token_id))[0]
        if n_visual > int(image_positions.numel()):
            raise ValueError(
                "IMG_CONTEXT placeholder count is smaller than projected visual tokens "
                f"for sample {b}: placeholders={int(image_positions.numel())}, visual_tokens={n_visual}"
            )
        keep = torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device)
        if n_visual < int(image_positions.numel()):
            keep[image_positions[n_visual:]] = False
        keep_masks.append(keep)
        row = ids[keep]
        rows.append(row)
        removed.append(int(image_positions.numel()) - n_visual)
        if attention_mask is None:
            attn_rows.append(torch.ones(row.shape[0], dtype=torch.long, device=ids.device))
        else:
            attn_rows.append(attention_mask[b][keep].to(dtype=attention_mask.dtype))
        # Position IDs must describe the compacted sequence, not the deleted
        # dense slots.  This is required for both generate() and teacher force.
        pos_rows.append(torch.arange(row.shape[0], device=ids.device, dtype=torch.long))

    max_len = max((int(row.shape[0]) for row in rows), default=0)
    out_ids = input_ids.new_full((bsz, max_len), int(pad_token_id))
    out_attn = torch.zeros((bsz, max_len), dtype=(attention_mask.dtype if attention_mask is not None else torch.long), device=input_ids.device)
    out_pos = torch.zeros((bsz, max_len), dtype=torch.long, device=input_ids.device)
    lengths: List[int] = []
    for b, (row, attn, pos) in enumerate(zip(rows, attn_rows, pos_rows)):
        length = int(row.shape[0])
        lengths.append(length)
        out_ids[b, :length] = row
        out_attn[b, :length] = attn
        out_pos[b, :length] = pos
    return DynamicPlaceholderBatch(out_ids, out_attn, out_pos, tuple(lengths), tuple(removed), tuple(keep_masks))


def assert_visual_placeholder_alignment(input_ids: torch.Tensor, *, image_token_id: int, visual_token_counts: Sequence[int]) -> None:
    """Raise a diagnostic error unless every sample has exact alignment."""
    if input_ids.ndim != 2 or len(visual_token_counts) != int(input_ids.shape[0]):
        raise ValueError("alignment inputs have incompatible batch shapes")
    for b, count in enumerate(visual_token_counts):
        actual = int((input_ids[b] == int(image_token_id)).sum().item())
        if actual != int(count):
            raise ValueError(f"IMG_CONTEXT alignment failed for sample {b}: placeholders={actual}, visual_tokens={int(count)}")

