"""Follow-through (handoff Section 5.2).

Over frames whose decision is committed (not keep/straight):
  stop/slow => end speed < v - 1.0 m/s;  accel => end speed > v + 1.0 m/s;
  left/right => path endpoint lateral offset > 0.5 m on that side (ego frame: left is y < 0).

Two parts had options (metrics.md C.2); the decided ones are ``simlingo_end`` + ``floor``, the
``causal.phase1.follow_through`` default in config.yaml:

* ``speed_method``: how the end speed comes from q_w (10 waypoints, 0.25 s apart).
  ``simlingo_end`` = |q_w[-3] - q_w[-1]| * 2, SimLingo's own ``get_desired_end_speed``
  (models/driving.py); ``last_segment`` = |q_w[-1] - q_w[-2]| / 0.25.
* ``stopped_rule``: stop/slow when v < 1 m/s, where "end < v - 1" cannot hold.
  ``literal`` = apply it anyway (always False); ``floor`` = end < max(v - 1, 0.5) for every
  frame; ``exclude`` = not counted (None).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

from drivesplit.causal.types import Action

SPEED_METHODS = ("simlingo_end", "last_segment")
STOPPED_RULES = ("literal", "floor", "exclude")
SPEED_MARGIN_MPS = 1.0
LATERAL_MARGIN_M = 0.5
STOPPED_BELOW_MPS = 1.0
FLOOR_MPS = 0.5
WP_DT_S = 0.25


def end_speed(q_w: np.ndarray, method: str) -> float:
    q_w = np.asarray(q_w, dtype=np.float64)
    if method == "simlingo_end":
        return float(np.linalg.norm(q_w[-3] - q_w[-1]) * 2.0)
    if method == "last_segment":
        return float(np.linalg.norm(q_w[-1] - q_w[-2]) / WP_DT_S)
    raise ValueError(f"speed_method must be one of {SPEED_METHODS}, got {method!r}")


@dataclass(frozen=True)
class FollowThroughRule:
    speed_method: Optional[str]
    stopped_rule: Optional[str]

    def __post_init__(self) -> None:
        if self.speed_method not in SPEED_METHODS:
            raise ValueError(f"follow_through.speed_method must be one of {SPEED_METHODS} (metrics.md C.2)")
        if self.stopped_rule not in STOPPED_RULES:
            raise ValueError(f"follow_through.stopped_rule must be one of {STOPPED_RULES} (metrics.md C.2)")

    @classmethod
    def from_config(cls, cfg: Optional[Mapping[str, Any]]) -> Optional["FollowThroughRule"]:
        """None (follow-through not computed) unless both options are set."""
        if not cfg or (cfg.get("speed_method") is None and cfg.get("stopped_rule") is None):
            return None
        return cls(cfg.get("speed_method"), cfg.get("stopped_rule"))

    def longitudinal(self, label: str, action: Action, speed: float) -> Optional[bool]:
        end = end_speed(action.q_w, self.speed_method)
        v = float(speed)
        if label == "accel":
            return bool(end > v + SPEED_MARGIN_MPS)
        if label not in ("stop", "slow"):
            return None
        if self.stopped_rule == "floor":
            return bool(end < max(v - SPEED_MARGIN_MPS, FLOOR_MPS))
        if self.stopped_rule == "exclude" and v < STOPPED_BELOW_MPS:
            return None
        return bool(end < v - SPEED_MARGIN_MPS)


def lateral(label: str, action: Action) -> Optional[bool]:
    y = float(np.asarray(action.q_p)[-1, 1])
    if label == "left":
        return bool(y < -LATERAL_MARGIN_M)
    if label == "right":
        return bool(y > LATERAL_MARGIN_M)
    return None
