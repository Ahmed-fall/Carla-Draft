"""Junction-frame sampler for the offline command-swap audit (M4)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

COMMANDS = (1, 2, 3)  # left, right, straight
REQUIRED = ("tp_x", "tp_y", "command", "scenario", "route", "frame")


def _bin_labels(bins):
    return [f"{a:g}-{b:g}" for a, b in zip(bins[:-1], bins[1:])]


def sample_junction_frames(index_csv: Path, bins: list[float], n_total: int, seed: int):
    """Pick ~n_total frames near junctions, stratified by (command, distance bin).

    Returns (frames, counts). Bins are half-open [edge_i, edge_i+1); frames outside
    [bins[0], bins[-1]) and commands other than 1/2/3 are dropped.
    """
    df = pd.read_csv(index_csv, dtype={"scenario": str, "route": str, "route_id": str, "sample_id": str})
    native = "sample_id" in df.columns and "image_path" in df.columns
    required = ("junction_distance", "command", "scenario", "route_id", "frame_id") if native else REQUIRED
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"index CSV missing columns {missing}; available columns: {list(df.columns)}")

    labels = _bin_labels(bins)
    d = (pd.to_numeric(df["junction_distance"], errors="raise") if native
         else np.hypot(df["tp_x"].astype(float), df["tp_y"].astype(float)))
    df = df.assign(d_junction_m=d)
    df = df[df["command"].isin(COMMANDS)]
    idx = np.searchsorted(np.asarray(bins, dtype=float), df["d_junction_m"].to_numpy(), side="right") - 1
    ok = (idx >= 0) & (idx < len(labels))
    df = df[ok].copy()
    df["dist_bin"] = [labels[i] for i in idx[ok]]

    cells = [(c, b) for c in COMMANDS for b in labels]
    pools = {cell: df[(df["command"] == cell[0]) & (df["dist_bin"] == cell[1])] for cell in cells}
    avail = [len(pools[c]) for c in cells]
    n_cells = len(cells)

    base, rem = divmod(n_total, n_cells)
    quota = [base + (1 if i < rem else 0) for i in range(n_cells)]
    taken = [min(q, a) for q, a in zip(quota, avail)]

    left = n_total - sum(taken)
    while left > 0:
        spare = [i for i in range(n_cells) if taken[i] < avail[i]]
        if not spare:
            break
        share, extra = divmod(left, len(spare))
        for k, i in enumerate(spare):
            give = min(share + (1 if k < extra else 0), avail[i] - taken[i])
            taken[i] += give
        new_left = n_total - sum(taken)
        if new_left == left:
            break
        left = new_left
    if left > 0:
        warnings.warn(
            f"only {sum(taken)} junction frames available for n_total={n_total}; taking all",
            UserWarning, stacklevel=2,
        )

    rng = np.random.default_rng(seed)
    parts = []
    for cell, n in zip(cells, taken):
        pool = pools[cell]
        if n > 0:
            parts.append(pool.sample(n=n, random_state=rng))
    frames = pd.concat(parts) if parts else df.iloc[0:0]
    order = ["scenario", "route_id", "frame_id"] if native else ["scenario", "route", "frame"]
    frames = frames.sort_values(order, kind="stable").reset_index(drop=True)

    counts = pd.DataFrame({
        "command": [c for c, _ in cells],
        "dist_bin": [b for _, b in cells],
        "available": avail,
        "quota": quota,
        "taken": taken,
    })
    return frames, counts
