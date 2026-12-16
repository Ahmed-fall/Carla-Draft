"""Member 3: matched-budget region-selection baselines for the hazard-recall comparison.

The plan's M3 target: "beat uniform resizing and pixel-entropy (APT) on small-hazard recall by >= 8
points at rho = 0.50". These selectors answer the same question as the policy (which 56 px regions
stay at 28 px) at exactly the same budget (``geometry.kept_for_budget``), so recall differences come
from *where* tokens go, not how many:

* ``uniform``: spatially even allocation (the token-space analogue of resizing the whole image to a
  lower resolution). Regions are ranked by a bit-reversed Morton code, so every prefix of the order
  is spread evenly over the grid.
* ``entropy``: APT's criterion, Shannon entropy of the grey-level histogram (``bins`` from
  ``calibration.baselines.apt_entropy_bins``) per region; highest entropy kept.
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


def region_entropy(grey: np.ndarray, grid: RegionGrid, bins: int = 16) -> np.ndarray:
    """Grey-level entropy (bits) per region; ``grey`` is ``[H, W]`` in [0, 1] covering the canvas."""
    h, w = grey.shape
    q = np.clip((grey * bins).astype(np.int64), 0, bins - 1)
    out = np.zeros(grid.n_regions, dtype=np.float64)
    for r in range(grid.rows):
        for c in range(grid.cols):
            patch = q[r * h // grid.rows:(r + 1) * h // grid.rows, c * w // grid.cols:(c + 1) * w // grid.cols]
            if patch.size == 0:
                continue
            p = np.bincount(patch.reshape(-1), minlength=bins).astype(np.float64) / patch.size
            nz = p[p > 0]
            out[r * grid.cols + c] = float(-(nz * np.log2(nz)).sum())
    return out


def grey_from_rgb_uint8(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img, dtype=np.float64) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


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
    """Keep mask ``[n_regions]`` for one frame at the matched budget for ``rho``."""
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
            raise ValueError("entropy selector needs per-region entropy")
        return top_k_mask(np.asarray(entropy, dtype=np.float64), k)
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
