"""Token-reduction core shared by the matched-budget baselines (M4).

All reducers act on SimLingo's LLM image tokens ([n_tiles, g*g, C], raster per tile) and use M5's
2x2 block indexing and token order (``random_split.merge_tokens``), so budgets match SPLIT's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from drivesplit.causal.adapters.random_split import merge_count, merge_tokens

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Reduction:
    tokens: torch.Tensor                 # [n_kept, C]
    area_k: torch.Tensor                 # [n_kept] LongTensor: ViT-patch area each token covers
    merge_mask: Optional[np.ndarray]     # APT only: True = block merged.

    @property
    def keep_mask(self) -> Optional[np.ndarray]:
        """Compatibility alias for callers of the Phase 0 reducers."""
        return self.merge_mask


def n_kept_merge(full: int, n_blocks: int, rho: float) -> int:
    """Tokens left after 2x2 merging at ratio rho (= full - 3 * merge_count)."""
    return full - 3 * merge_count(full, n_blocks, rho)


def n_kept_exact(full: int, rho: float) -> int:
    if not 0.0 < rho <= 1.0:
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    return max(1, round(rho * full))


def block_entropy(tiles: torch.Tensor, grid: int, bins: int) -> np.ndarray:
    """Shannon entropy (bits) of the grayscale histogram of every 2x2-token block's pixels.

    tiles [n_tiles, 3, H, W] ImageNet-normalised -> [n_tiles * (grid/2)^2], raster block order.
    """
    n_tiles, _, h, w = tiles.shape
    half = grid // 2
    if half < 1 or h % half or w % half:
        raise ValueError(f"tile size {h}x{w} not divisible by grid/2={half}")
    mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    rgb = ((tiles.detach().float().cpu() * std + mean) * 255.0).clamp(0.0, 255.0)
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]  # [n, H, W]
    bh, bw = h // half, w // half
    blocks = gray[:, : bh * half, : bw * half].reshape(n_tiles, half, bh, half, bw)
    blocks = blocks.permute(0, 1, 3, 2, 4).reshape(n_tiles * half * half, bh * bw).numpy()
    idx = np.clip(np.floor(np.rint(blocks) * bins / 256.0).astype(np.int64), 0, bins - 1)
    counts = np.zeros((idx.shape[0], bins), dtype=np.float64)
    np.add.at(counts, (np.arange(idx.shape[0])[:, None], idx), 1.0)
    p = counts / counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log2(p), 0.0)
    return np.abs(-terms.sum(axis=1))  # abs only normalises -0.0


def merge_blocks(feats: torch.Tensor, mask: np.ndarray) -> Reduction:
    """2x2-average the blocks where mask is True; same tokens/order as M5's ``merge_tokens``."""
    n_tiles, n, _ = feats.shape
    g = int(math.isqrt(n))
    half = g // 2
    mask = np.asarray(mask, dtype=bool)
    tokens = merge_tokens(feats, mask)
    area = []
    for t in range(n_tiles):
        for r in range(g):
            for c in range(g):
                if not mask[t * half * half + (r // 2) * half + (c // 2)]:
                    area.append(1)
                elif r % 2 == 0 and c % 2 == 0:
                    area.append(4)
    return Reduction(tokens=tokens, area_k=torch.tensor(area, dtype=torch.long, device=feats.device), merge_mask=None)


def apt_reduce(feats: torch.Tensor, tiles: torch.Tensor, rho: float, bins: int) -> Reduction:
    """Merge the merge_count(rho) lowest-pixel-entropy 2x2 blocks (ties: lower index first)."""
    n_tiles, n, _ = feats.shape
    g = int(math.isqrt(n))
    n_blocks = n_tiles * (g // 2) ** 2
    if tiles.shape[0] != n_tiles:
        raise ValueError(f"tiles has {tiles.shape[0]} tiles but feats has {n_tiles}")
    m = merge_count(n_tiles * n, n_blocks, rho)
    ent = block_entropy(tiles, g, bins)
    if ent.shape != (n_blocks,):
        raise ValueError(f"entropy has {ent.shape[0]} blocks, expected {n_blocks}")
    mask = np.zeros(n_blocks, dtype=bool)
    mask[np.argsort(ent, kind="stable")[:m]] = True
    red = merge_blocks(feats, mask)
    return Reduction(tokens=red.tokens, area_k=red.area_k, merge_mask=mask)


def _lofi_keep_indices(feats: torch.Tensor, rho: float, rank: int) -> torch.Tensor:
    """Raster-ordered indices of the n_kept_exact tokens with the highest rank-r leverage score."""
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    x = feats.detach().reshape(-1, feats.shape[-1]).float()
    n_tok = x.shape[0]
    k = n_kept_exact(n_tok, rho)
    lev = torch.zeros(n_tok, dtype=torch.float32)
    # identical tokens are detected on the uncentred input: centring leaves float noise that would
    # otherwise decide the "ties". Zero leverage -> ties keep the lowest indices.
    if not torch.equal(x, x[:1].expand_as(x)):
        x = x - x.mean(dim=0, keepdim=True)
        u, s, _ = torch.linalg.svd(x, full_matrices=False)
        if float(s[0]) > 0.0:
            r = max(1, min(rank, int((s > s[0] * 1e-6).sum()), n_tok, x.shape[1]))
            lev = (u[:, :r] ** 2).sum(dim=1).cpu()
    # stable: sort by (-leverage, index), leverage rounded to 1e-6 so near-equal scores tie
    order = torch.sort(-torch.round(lev / 1e-6), stable=True).indices
    return torch.sort(order[:k]).values


def lofi_reduce(feats: torch.Tensor, rho: float, rank: int) -> Reduction:
    """Keep the n_kept_exact(N, rho) tokens with the highest rank-`rank` SVD leverage score."""
    keep = _lofi_keep_indices(feats, rho, rank).to(feats.device)
    flat = feats.reshape(-1, feats.shape[-1])
    tokens = flat[keep]
    area_k = torch.ones(tokens.shape[0], dtype=torch.long, device=feats.device)
    return Reduction(tokens=tokens, area_k=area_k, merge_mask=None)


def _tome_merge(x: torch.Tensor, size: torch.Tensor, first: torch.Tensor, target: int):
    """Bipartite soft matching (float32 x) until `target` tokens remain.

    Returns (x, size, first), ordered by `first` (earliest raster position in each cluster).
    """
    while x.shape[0] > target:
        n = x.shape[0]
        r = min(n - target, n // 2)
        xn = torch.nn.functional.normalize(x, dim=-1, eps=1e-12)
        sim = xn[0::2] @ xn[1::2].T                                  # [|a|, |b|]
        # near-equal similarities (identical tokens) must tie: round, then lowest index wins
        sim = torch.round(sim / 1e-6)
        best_val = sim.max(dim=1).values
        best_b = (sim == best_val[:, None]).float().argmax(dim=1)    # first max on ties
        order = torch.sort(-best_val, stable=True).indices
        merge = order[:r]
        a_idx = torch.arange(0, n, 2, device=x.device)
        b_idx = torch.arange(1, n, 2, device=x.device)
        keep_a = torch.ones(a_idx.shape[0], dtype=torch.bool, device=x.device)
        keep_a[merge] = False
        dest = best_b[merge]
        xb, sb, fb = x[b_idx], size[b_idx], first[b_idx]
        sa = size[a_idx[merge]].to(x.dtype)
        num = (xb * sb.to(x.dtype)[:, None]).index_add(0, dest, x[a_idx[merge]] * sa[:, None])
        sb_new = sb.index_add(0, dest, size[a_idx[merge]])
        xb = num / sb_new.to(x.dtype)[:, None]
        fb = fb.scatter_reduce(0, dest, first[a_idx[merge]], reduce="amin")
        x = torch.cat([x[a_idx[keep_a]], xb])
        size = torch.cat([size[a_idx[keep_a]], sb_new])
        first = torch.cat([first[a_idx[keep_a]], fb])
        perm = torch.sort(first).indices
        x, size, first = x[perm], size[perm], first[perm]
    return x, size, first


def tome_reduce(feats: torch.Tensor, rho: float) -> Reduction:
    """Inference-only post-ViT ToMe; area_k records each cluster's original token count."""
    if feats.dim() != 3:
        raise ValueError(f"feats must be [n_tiles, n, C], got shape {tuple(feats.shape)}")
    n_tiles, n, c = feats.shape
    total = n_tiles * n
    target = n_kept_exact(total, rho)
    x = feats.detach().reshape(total, c).float()
    size = torch.ones(total, dtype=torch.long, device=feats.device)
    first = torch.arange(total, device=feats.device)
    x, size, _ = _tome_merge(x, size, first, target)
    return Reduction(tokens=x.to(feats.dtype), area_k=size, merge_mask=None)
