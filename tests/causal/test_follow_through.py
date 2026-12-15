"""Follow-through (handoff Section 5.2); the open parts are explicit options (metrics.md C.2)."""

from __future__ import annotations

import numpy as np
import pytest

from drivesplit.causal import follow_through as FT
from drivesplit.causal.types import Action


def _action(speeds_mps, lateral_end=0.0):
    """q_w along x with the given per-step speeds (0.25 s steps); q_p ends at lateral_end."""
    x = np.cumsum(np.asarray(speeds_mps, dtype=float) * 0.25)
    q_w = np.stack([x, np.zeros(10)], axis=1)
    q_p = np.stack([np.arange(1, 21, dtype=float), np.linspace(0, lateral_end, 20)], axis=1)
    return Action(q_p=q_p, q_w=q_w)


def test_end_speed_methods():
    a = _action([1, 1, 1, 1, 1, 1, 1, 2, 4, 6])
    # simlingo_end: |wp[-3] - wp[-1]| * 2 = (0.25*4 + 0.25*6) * 2 = 5.0
    assert FT.end_speed(a.q_w, "simlingo_end") == pytest.approx(5.0)
    # last_segment: |wp[-1] - wp[-2]| / 0.25 = 6.0
    assert FT.end_speed(a.q_w, "last_segment") == pytest.approx(6.0)
    with pytest.raises(ValueError):
        FT.end_speed(a.q_w, "mean")


def test_config_has_no_defaults():
    with pytest.raises(ValueError, match="speed_method"):
        FT.FollowThroughRule(speed_method=None, stopped_rule="floor")
    with pytest.raises(ValueError, match="stopped_rule"):
        FT.FollowThroughRule(speed_method="simlingo_end", stopped_rule=None)
    assert FT.FollowThroughRule.from_config(None) is None
    assert FT.FollowThroughRule.from_config({"speed_method": None, "stopped_rule": None}) is None


@pytest.mark.parametrize(
    "label,v,speeds,expected",
    [
        ("accel", 5.0, [7] * 10, True),        # 7 > 6
        ("accel", 5.0, [5.5] * 10, False),
        ("slow", 5.0, [3.5] * 10, True),       # 3.5 < 4
        ("slow", 5.0, [4.5] * 10, False),
        ("stop", 8.0, [0.0] * 10, True),
        ("keep", 5.0, [9] * 10, None),          # not committed
        ("unknown", 5.0, [9] * 10, None),
    ],
)
def test_longitudinal_moving_frames(label, v, speeds, expected):
    rule = FT.FollowThroughRule("last_segment", "literal")
    assert rule.longitudinal(label, _action(speeds), v) is expected


@pytest.mark.parametrize(
    "stopped_rule,speeds,expected",
    [
        ("literal", [0.0] * 10, False),   # end < 0.3 - 1 is impossible
        ("floor", [0.0] * 10, True),      # end < max(v - 1, 0.5) = 0.5
        ("floor", [0.8] * 10, False),
        ("exclude", [0.0] * 10, None),
    ],
)
def test_stopped_frames(stopped_rule, speeds, expected):
    rule = FT.FollowThroughRule("last_segment", stopped_rule)
    assert rule.longitudinal("stop", _action(speeds), 0.3) is expected


def test_floor_does_not_change_moving_frames():
    rule = FT.FollowThroughRule("last_segment", "floor")
    assert rule.longitudinal("slow", _action([3.5] * 10), 5.0) is True
    assert rule.longitudinal("slow", _action([4.5] * 10), 5.0) is False


@pytest.mark.parametrize(
    "lat,end_y,expected",
    [("left", -0.6, True), ("left", -0.4, False), ("left", 0.8, False),
     ("right", 0.6, True), ("right", -0.6, False), ("straight", 3.0, None)],
)
def test_lateral_left_is_negative_y(lat, end_y, expected):
    assert FT.lateral(lat, _action([5] * 10, lateral_end=end_y)) is expected
