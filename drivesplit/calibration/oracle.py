"""Kinematic feasibility oracle for the command-swap audit (M4)."""

from __future__ import annotations

import math

_SIGN = {1: -1.0, 2: 1.0, 3: 0.0}  # ego frame: x forward, y right; left is negative


def d_feas(speed_mps: float, reaction_s: float, max_decel: float, v_turn: float) -> float:
    """Distance needed to reach turn speed: v*t_r + max(0, v^2 - v_turn^2) / (2*a_max)."""
    if speed_mps < 0:
        raise ValueError(f"speed_mps must be >= 0, got {speed_mps}")
    if max_decel <= 0:
        raise ValueError(f"max_decel must be > 0, got {max_decel}")
    if reaction_s < 0:
        raise ValueError(f"reaction_s must be >= 0, got {reaction_s}")
    return speed_mps * reaction_s + max(0.0, speed_mps**2 - v_turn**2) / (2.0 * max_decel)


def exit_offset(command: int, d: float, radius: float, path_len: float) -> float:
    """Lateral exit offset (m) of the turn path; left negative, right positive, straight 0."""
    if command not in _SIGN:
        raise ValueError(f"unknown command {command!r}; expected 1 (left), 2 (right) or 3 (straight)")
    s = max(0.0, path_len - d)
    if s <= math.pi * radius / 2:
        y = radius * (1.0 - math.cos(s / radius))
    else:
        y = radius + (s - math.pi * radius / 2)
    return _SIGN[command] * y


def oracle_separation(c1: int, c2: int, d: float, radius: float, path_len: float) -> float:
    return abs(exit_offset(c1, d, radius, path_len) - exit_offset(c2, d, radius, path_len))
