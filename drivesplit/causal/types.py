"""Shared data types for the M5 causal audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# SimLingo DrivingAdaptor (third_party/simlingo/simlingo_training/models/adaptors/adaptors.py:111,128)
N_PATH_WAYPOINTS = 20  # q_p: path waypoints, 1 m apart, ego frame (x forward, y right)
N_SPEED_WAYPOINTS = 10  # q_w: 2-D speed waypoints, 0.25 s apart, ego frame


def to_numpy_points(x: Any) -> np.ndarray:
    """Convert a tensor/array of 2-D points to float64 numpy, dropping a leading batch dim of 1."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


@dataclass(frozen=True)
class Action:
    """One model action a = (q_p, q_w) in metres, ego frame."""

    q_p: np.ndarray
    q_w: np.ndarray

    def __post_init__(self) -> None:
        q_p = to_numpy_points(self.q_p)
        q_w = to_numpy_points(self.q_w)
        if q_p.shape != (N_PATH_WAYPOINTS, 2):
            raise ValueError(f"q_p must have shape ({N_PATH_WAYPOINTS}, 2), got {q_p.shape}")
        if q_w.shape != (N_SPEED_WAYPOINTS, 2):
            raise ValueError(f"q_w must have shape ({N_SPEED_WAYPOINTS}, 2), got {q_w.shape}")
        object.__setattr__(self, "q_p", q_p)
        object.__setattr__(self, "q_w", q_w)
