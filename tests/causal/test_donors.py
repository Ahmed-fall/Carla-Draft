"""Donor picking (drivesplit/causal/donors.py). The rule itself is a config choice (metrics.md C.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from drivesplit.causal import donors as D
from drivesplit.causal import labels as L
from drivesplit.causal.data import FrameRecord

SUB = {"remain_stopped": ["Remain stopped"], "accelerate": ["Accelerate"], "decelerate": ["Decelerate"]}
TXT = {"stop": "Follow the route. Remain stopped due to the car.",
       "accel": "Follow the route. Accelerate.", "slow": "Follow the route. Decelerate."}


def _rec(scenario, route, frame, speed, label):
    return FrameRecord(frame_id=f"{scenario}/{route}/{frame:04d}", scenario=scenario, route=route, frame=frame,
                       rgb_path=Path("x"), speed=speed, target_point=(10.0 + frame, 0.0),
                       target_point_next=(20.0, 1.0), command=4, commentary=TXT[label],
                       commentary_template="t", decision_lon=label, decision_lat="straight")


@pytest.fixture()
def pool():
    lex = L.Lexicon.from_subsentences(SUB)
    recs = [
        _rec("A", "r1", 0, 0.0, "stop"), _rec("A", "r1", 1, 5.0, "accel"),
        _rec("A", "r2", 0, 0.5, "stop"), _rec("A", "r2", 1, 6.0, "accel"), _rec("A", "r3", 0, 2.0, "slow"),
        _rec("B", "r9", 0, 9.0, "accel"), _rec("B", "r9", 1, 0.0, "stop"),
    ]
    return D.DonorPool(recs, lex), recs


def test_rules_are_explicit():
    assert set(D.DONOR_RULES) == {"same_shard_other_route", "other_shard"}
    with pytest.raises(ValueError, match="donor_rule"):
        D.check_rule(None)
    with pytest.raises(ValueError, match="donor_rule"):
        D.check_rule("same_shard")


def test_same_shard_other_route_candidates(pool):
    p, recs = pool
    target = recs[0]  # A/r1
    c = p.candidates(target, "same_shard_other_route")
    assert {r.route for r in c} == {"r2", "r3"} and {r.scenario for r in c} == {"A"}


def test_other_shard_candidates(pool):
    p, recs = pool
    c = p.candidates(recs[0], "other_shard")
    assert {r.scenario for r in c} == {"B"}


def test_swap_donor_has_different_label(pool):
    p, recs = pool
    target = recs[1]  # A/r1 accel
    picks = {p.pick("SWAP", target, "same_shard_other_route", target_label="accel", seed=s).frame_id
             for s in range(30)}
    assert picks == {"A/r2/0000", "A/r3/0000"}  # stop and slow; never the accel frame


def test_speed_donor_needs_3_mps_gap(pool):
    p, recs = pool
    target = recs[0]  # speed 0.0
    for s in range(20):
        d = p.pick("ES_SWAP_SPEED", target, "same_shard_other_route", target_label="stop", seed=s)
        assert abs(d.speed - target.speed) >= 3.0
        assert d.frame_id == "A/r2/0001"


def test_tp_donor_any_other_route_frame(pool):
    p, recs = pool
    d = p.pick("ES_SWAP_TP", recs[0], "same_shard_other_route", target_label="stop", seed=1)
    assert d.route != "r1"


def test_pick_is_deterministic_and_order_independent(pool):
    p, recs = pool
    a = p.pick("ES_SWAP_TP", recs[0], "same_shard_other_route", target_label="stop", seed=42)
    p2 = D.DonorPool(list(reversed(recs)), L.Lexicon.from_subsentences(SUB))
    b = p2.pick("ES_SWAP_TP", recs[0], "same_shard_other_route", target_label="stop", seed=42)
    assert a.frame_id == b.frame_id


def test_speed_gap_with_no_eligible_donor(pool):
    p, recs = pool
    lex = L.Lexicon.from_subsentences(SUB)
    q = D.DonorPool([recs[0], _rec("A", "r5", 0, 2.9, "accel")], lex)  # gap 2.9 < 3
    with pytest.raises(D.NoDonor, match="3"):
        q.pick("ES_SWAP_SPEED", recs[0], "same_shard_other_route", target_label="stop", seed=0)


def test_no_donor_raises_not_applicable(pool):
    p, recs = pool
    target = recs[5]  # B/r9 accel speed 9; other_shard pool = A; SWAP needs non-accel -> exists
    assert p.pick("SWAP", target, "other_shard", target_label="accel", seed=0).scenario == "A"
    with pytest.raises(D.NoDonor):
        p.pick("ES_SWAP_TP", recs[5], "same_shard_other_route", target_label="accel", seed=0)  # B has one route
    with pytest.raises(D.NoDonor):
        p.pick("SWAP", recs[0], "same_shard_other_route", target_label="unknown", seed=0)


def test_pool_labels_come_from_lexicon_not_m6(pool):
    p, recs = pool
    assert p.label_of(recs[0]) == "stop" and p.label_of(recs[1]) == "accel"
