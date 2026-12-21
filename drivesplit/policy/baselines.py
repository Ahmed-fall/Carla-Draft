"""Member 3: matched-budget region-selection baselines for the hazard-recall comparison.

The plan's M3 target: "beat uniform resizing and pixel-entropy (APT) on small-hazard recall by >= 8
points at rho = 0.50". These selectors answer the same question as the policy (which 56 px regions
stay at 28 px) at exactly the same budget (``geometry.kept_for_budget``), so recall differences come
from *where* tokens go, not how many:

* ``uniform``: spatially even allocation (the token-space analogue of resizing the whole image to a
  lower resolution). Regions are ranked by a bit-reversed Morton code, so every prefix of the order
  is spread evenly over the grid.
* ``entropy``: APT, exactly M4's canonical rule (docs/DECISIONS.md D5b): M4's ``block_entropy`` on
  the pixels the ViT sees (tile-major, ``calibration.baselines.apt_entropy_bins`` bins), and the
  ``merge_count`` lowest-entropy blocks are merged, ties to the lower tile-major index
  (``calibration.reduction.apt_reduce``). M3's own entropy copy was deleted (different binning,
  opposite tie order, canvas order).
* ``random``: seeded uniform random choice (the M5 random-split control at matched rho).
* ``prior``: the command/speed prior alone (no image, no learning).

M4 owns the APT / LoFi / ToMe *vision modules*; these are selection-level controls used inside M3's
evaluation so that the comparison isolates the allocation rule.
"""

from __future__ import annotations

import zlib
from typing import Optional, Sequence

import numpy as np

from drivesplit.policy.geometry import RegionGrid, kept_for_budget

SELECTORS = ("uniform", "entropy", "random", "prior")


def _bit_reverse(x: int, bits: int) -> int:
    out = 0
    for _ in range(bits):
        out = (out << 1) | (x & 1)
        x >>= 1
    return out


def uniform_order(grid: RegionGrid) -> np.ndarray:
    """Region indices ordered so that every prefix is spatially even (bit-reversed Morton order)."""
    bits = max(1, int(np.ceil(np.log2(max(grid.rows, grid.cols)))))
    keys = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            morton = 0
            for b in range(bits):
                morton |= ((c >> b) & 1) << (2 * b) | ((r >> b) & 1) << (2 * b + 1)
            keys.append((_bit_reverse(morton, 2 * bits), r * grid.cols + c))
    return np.array([idx for _, idx in sorted(keys)], dtype=np.int64)


def tile_major_entropy(tiles, bins: int, tokens_per_side: int = 16) -> np.ndarray:
    """M4's ``block_entropy`` of ImageNet-normalised tiles ``[n_tiles, 3, H, W]``.

    Returns ``[n_tiles * (tokens_per_side / 2) ** 2]`` bits in tile-major block order (the
    ``merged_mask`` order). ``tokens_per_side`` is SimLingo's 16 LLM tokens per tile side.
    """
    from drivesplit.calibration.reduction import block_entropy

    return block_entropy(tiles, int(tokens_per_side), int(bins))


def canvas_to_tiles(canvas, n_tiles: int):
    """``[3, H, T * W]`` canvas -> ``[T, 3, H, W]`` tiles (inverse of ``budget_policy.tiles_to_canvas``)."""
    c, h, w = canvas.shape
    if w % int(n_tiles):
        raise ValueError(f"canvas width {w} is not divisible by {n_tiles} tiles")
    return canvas.reshape(c, h, int(n_tiles), w // int(n_tiles)).permute(2, 0, 1, 3)


def apt_keep(entropy_tile_major: np.ndarray, rho: float, grid: RegionGrid, base_num_tokens: int) -> np.ndarray:
    """APT's decision as a canvas keep mask: merge the lowest-entropy blocks (stable, tile-major ties)."""
    from drivesplit.budget import merge_count
    from drivesplit.policy.geometry import tile_major_to_canvas

    ent = np.asarray(entropy_tile_major, dtype=np.float64)
    if ent.shape != (grid.n_regions,):
        raise ValueError(f"entropy must have {grid.n_regions} tile-major entries, got {ent.shape}")
    merged = np.zeros(grid.n_regions, dtype=bool)
    m = merge_count(int(base_num_tokens), grid.n_regions, float(rho))
    merged[np.argsort(ent, kind="stable")[:m]] = True
    return ~tile_major_to_canvas(merged, grid)


def top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
    keep = np.zeros(scores.shape[-1], dtype=bool)
    if k > 0:
        keep[np.argsort(-scores, kind="stable")[:k]] = True
    return keep


def select(
    name: str,
    rho: float,
    grid: RegionGrid,
    base_num_tokens: int,
    *,
    frame_id: str = "",
    seed: int = 42,
    entropy: Optional[np.ndarray] = None,
    prior: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Keep mask ``[n_regions]`` (canvas order) for one frame at the matched budget for ``rho``.

    ``entropy`` is M4's tile-major block entropy of the frame (``tile_major_entropy``).
    """
    k = kept_for_budget(rho, grid.n_regions, base_num_tokens)
    if name == "uniform":
        keep = np.zeros(grid.n_regions, dtype=bool)
        keep[uniform_order(grid)[:k]] = True
        return keep
    if name == "random":
        rng = np.random.default_rng([int(seed), zlib.crc32(frame_id.encode("utf-8")), 3])
        keep = np.zeros(grid.n_regions, dtype=bool)
        keep[rng.choice(grid.n_regions, size=k, replace=False)] = True
        return keep
    if name == "entropy":
        if entropy is None:
            raise ValueError("entropy selector needs M4's tile-major block entropy (task.entropy)")
        return apt_keep(entropy, rho, grid, base_num_tokens)
    if name == "prior":
        if prior is None:
            raise ValueError("prior selector needs the command prior")
        return top_k_mask(np.asarray(prior, dtype=np.float64), k)
    raise ValueError(f"unknown selector {name!r}; known: {SELECTORS}")


def select_batch(name: str, rho: float, grid: RegionGrid, base_num_tokens: int, *, frame_ids: Sequence[str],
                 seed: int = 42, entropy: Optional[np.ndarray] = None, prior: Optional[np.ndarray] = None) -> np.ndarray:
    rows = []
    for i, fid in enumerate(frame_ids):
        rows.append(select(name, rho, grid, base_num_tokens, frame_id=fid, seed=seed,
                           entropy=None if entropy is None else entropy[i], prior=None if prior is None else prior[i]))
    return np.stack(rows) if rows else np.zeros((0, grid.n_regions), dtype=bool)
