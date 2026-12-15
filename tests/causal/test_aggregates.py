"""Section 5.2 aggregates: rho_op, SR, MS and the 0.05 m denominator flag."""

from __future__ import annotations

import math

import numpy as np
import pytest

from drivesplit.causal import metrics as M


def test_rho_uses_median_of_paired_differences():
    d_op = {"a": 1.0, "b": 3.0, "c": 10.0}
    d_para = {"a": 0.5, "b": 0.5, "c": 9.0}
    d_cb = {"a": 2.0, "b": 4.0, "c": 6.0}
    r = M.rho_op(d_op, d_para, d_cb)
    # differences 0.5, 2.5, 1.0 -> median 1.0 (not median(d_op) - median(d_para) = 2.5)
    assert r.numerator == pytest.approx(1.0)
    assert r.denominator == pytest.approx(4.0)
    assert r.value == pytest.approx(0.25)
    assert r.n == 3 and not r.flagged


def test_rho_keeps_negative_values_unclipped():
    r = M.rho_op({"a": 0.0}, {"a": 1.0}, {"a": 2.0})
    assert r.value == pytest.approx(-0.5)


def test_pairs_only_frames_present_everywhere():
    r = M.rho_op({"a": 1.0, "b": 2.0}, {"a": 0.0, "b": 0.0, "c": 5.0}, {"a": 1.0, "c": 1.0})
    assert r.n == 1 and r.frames_dropped == 2
    assert r.value == pytest.approx(1.0)


def test_shortcut_ratio_and_log2():
    r = M.shortcut_ratio({"a": 2.0, "b": 4.0, "c": 8.0}, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert r.value == pytest.approx(4.0)
    assert r.log2 == pytest.approx(2.0)


def test_modality_share():
    r = M.modality_share({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 4.0, "b": 8.0, "c": 4.0})
    assert r.value == pytest.approx(1 - 2.0 / 4.0)


def test_small_denominator_is_flagged():
    r = M.shortcut_ratio({"a": 0.2}, {"a": 0.04})
    assert r.flagged
    assert r.value == pytest.approx(5.0)  # raw value kept; reporting decides what to show
    assert not M.shortcut_ratio({"a": 0.2}, {"a": 0.05}).flagged


def test_zero_denominator_gives_nan_not_error():
    r = M.modality_share({"a": 1.0}, {"a": 0.0})
    assert r.flagged and math.isnan(r.value)
    assert math.isnan(M.shortcut_ratio({"a": 0.0}, {"a": 0.0}).log2)


def test_empty_pairing_raises():
    with pytest.raises(ValueError, match="no frame"):
        M.rho_op({"a": 1.0}, {"b": 1.0}, {"a": 1.0})


def test_nan_inputs_rejected():
    with pytest.raises(ValueError, match="NaN"):
        M.shortcut_ratio({"a": float("nan")}, {"a": 1.0})


def test_ratio_result_as_dict():
    d = M.shortcut_ratio({"a": 2.0}, {"a": 1.0}).as_dict(prefix="sr")
    assert d["sr"] == pytest.approx(2.0) and d["sr_log2"] == pytest.approx(1.0)
    assert d["sr_n"] == 1 and d["sr_flagged"] is False


def test_command_influence_share():
    """CIS = med d_CMD / (med d_CMD + med d_CAMBLANK + med d_ESSWAP) over frames present in all three."""
    from drivesplit.causal.metrics import command_influence_share

    cmd = {"a": 1.0, "b": 2.0, "c": 3.0}
    cb = {"a": 4.0, "b": 4.0, "c": 4.0, "d": 9.0}
    es = {"a": 2.0, "b": 2.0, "c": 2.0}
    r = command_influence_share(cmd, cb, es)
    assert r.value == pytest.approx(2.0 / 8.0) and r.n == 3 and r.frames_dropped == 1
    assert r.numerator == 2.0 and r.denominator == 8.0 and not r.flagged
    small = command_influence_share(cmd, {"a": 0.01, "b": 0.02, "c": 0.03}, es)
    assert small.flagged  # median d_CAMBLANK < 0.05 m (Section 8), even though the sum is not small
