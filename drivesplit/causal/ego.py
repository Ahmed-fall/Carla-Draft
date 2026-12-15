"""Ego-state interventions (handoff Section 5.1): ES_SWAP_SPEED and ES_SWAP_TP.

SimLingo has no ego history: speed enters only as prompt text ("Current speed: v m/s.", v
rounded to 0.1) and the target points through <TARGET_POINT> placeholders. A swap therefore
rebuilds the prompt with ``adapter.prepare_tiles`` on the same image tiles. The donor values come
from the donor picker (metrics.md C.1). ``split_mask`` is carried over unchanged here; under
mask_free phase1.run_phase1_frame gives the swapped input its own mask (metrics.md C.3).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import numpy as np

from drivesplit.causal.adapters.base import Prepared

MIN_SPEED_GAP_MPS = 3.0


def speed_gap_ok(speed: float, donor_speed: float, min_gap: float = MIN_SPEED_GAP_MPS) -> bool:
    """Section 5.1: a speed donor needs |dv| >= 3 m/s."""
    return abs(float(donor_speed) - float(speed)) >= min_gap


def _rebuild(adapter: Any, prep: Prepared, speed: float, tps: np.ndarray) -> Prepared:
    nav = getattr(prep, "navigation", None)
    kw = {} if nav is None else {"command": nav[0], "next_command": nav[1]}  # the command stays the frame's
    out = adapter.prepare_tiles(
        prep.frame_id,
        prep.pixel_values[0, 0],
        speed=speed,
        target_point=tps[0],
        target_point_next=tps[1],
        **kw,
    )
    return dataclasses.replace(out, split_mask=prep.split_mask)


def swap_speed(adapter: Any, prep: Prepared, donor_speed: float) -> Prepared:
    return _rebuild(adapter, prep, float(donor_speed), np.asarray(prep.target_points, dtype=np.float64))


def swap_target_points(adapter: Any, prep: Prepared, donor_tps: Sequence[Sequence[float]], *, speed: float) -> Prepared:
    """Donor target points [[tp], [tp_next]]; ``speed`` is the frame's own raw speed."""
    tps = np.asarray(donor_tps, dtype=np.float64)
    if tps.shape != (2, 2):
        raise ValueError(f"donor target points must be [2, 2], got {tps.shape}")
    return _rebuild(adapter, prep, float(speed), tps)
