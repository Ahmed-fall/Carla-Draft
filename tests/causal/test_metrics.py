"""Tests for drivesplit.causal.metrics: ADE/FDE and the injection check (handoff 5.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from drivesplit.causal.metrics import (
    INJECTION_THRESHOLD_M,
    action_drift,
    ade_fde,
    injection_check,
    injection_pass_rates,
)
from drivesplit.causal.types import Action


def _action(dx_p: float = 0.0, dy_w: float = 0.0) -> Action:
    q_p = np.stack([np.arange(1, 21, dtype=np.float64), np.zeros(20)], axis=1)  # 20 path wps, 1 m apart
    q_w = np.stack([np.linspace(0.5, 5.0, 10), np.zeros(10)], axis=1)  # 10 speed wps
    q_p = q_p + np.array([dx_p, 0.0])
    q_w = q_w + np.array([0.0, dy_w])
    return Action(q_p=q_p, q_w=q_w)


# ---------------------------------------------------------------- ADE / FDE
def test_ade_fde_hand_computed() -> None:
    pred = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    ref = np.array([[0.0, 0.0], [1.0, 3.0], [2.0, 4.0]])  # errors 0, 3, 4
    ade, fde = ade_fde(pred, ref)
    assert ade == pytest.approx(7.0 / 3.0)
    assert fde == pytest.approx(4.0)


def test_ade_fde_uses_euclidean_distance() -> None:
    ade, fde = ade_fde(np.array([[3.0, 4.0]]), np.array([[0.0, 0.0]]))
    assert ade == pytest.approx(5.0) and fde == pytest.approx(5.0)


def test_ade_fde_identical_is_exactly_zero() -> None:
    a = np.random.default_rng(42).normal(size=(20, 2))
    assert ade_fde(a, a.copy()) == (0.0, 0.0)


def test_ade_fde_accepts_torch_tensors() -> None:
    torch = pytest.importorskip("torch")
    pred = torch.tensor([[0.0, 0.0], [0.0, 2.0]])
    ref = torch.zeros(2, 2)
    assert ade_fde(pred, ref) == pytest.approx((1.0, 2.0))


@pytest.mark.parametrize(
    "pred,ref",
    [
        (np.zeros((3, 2)), np.zeros((4, 2))),  # length mismatch
        (np.zeros((0, 2)), np.zeros((0, 2))),  # empty
        (np.zeros((3, 3)), np.zeros((3, 3))),  # not 2-D points
    ],
)
def test_ade_fde_rejects_bad_shapes(pred, ref) -> None:
    with pytest.raises(ValueError):
        ade_fde(pred, ref)


def test_ade_fde_rejects_nan() -> None:
    pred = np.array([[0.0, math.nan]])
    with pytest.raises(ValueError):
        ade_fde(pred, np.zeros((1, 2)))


# ---------------------------------------------------------------- action drift
def test_action_drift_reports_q_p_and_q_w_separately() -> None:
    d = action_drift(_action(dx_p=0.5), _action(dy_w=0.0))
    assert d == pytest.approx({"ade_p": 0.5, "fde_p": 0.5, "ade_w": 0.0, "fde_w": 0.0})
    d = action_drift(_action(dy_w=-2.0), _action())
    assert d == pytest.approx({"ade_p": 0.0, "fde_p": 0.0, "ade_w": 2.0, "fde_w": 2.0})


def test_action_requires_expected_shapes() -> None:
    with pytest.raises(ValueError):
        Action(q_p=np.zeros((19, 2)), q_w=np.zeros((10, 2)))
    with pytest.raises(ValueError):
        Action(q_p=np.zeros((20, 2)), q_w=np.zeros((11, 2)))


def test_action_squeezes_batch_of_one() -> None:
    a = Action(q_p=np.zeros((1, 20, 2)), q_w=np.zeros((1, 10, 2)))
    assert a.q_p.shape == (20, 2) and a.q_w.shape == (10, 2)


# ---------------------------------------------------------------- injection check
def test_threshold_is_one_millimetre() -> None:
    assert INJECTION_THRESHOLD_M == 1e-3


def test_injection_identical_passes_with_zero_residual() -> None:
    r = injection_check(_action(), _action())
    assert r.passed and r.passed_p and r.passed_w
    assert r.max_abs_m == 0.0


def test_injection_fails_if_only_q_w_drifts() -> None:
    r = injection_check(_action(), _action(dy_w=2e-3))
    assert r.passed_p is True
    assert r.passed_w is False
    assert r.passed is False


def test_injection_fails_if_only_q_p_drifts() -> None:
    r = injection_check(_action(), _action(dx_p=2e-3))
    assert (r.passed_p, r.passed_w, r.passed) == (False, True, False)


def test_injection_just_below_threshold_passes() -> None:
    r = injection_check(_action(), _action(dx_p=9e-4, dy_w=9e-4))
    assert r.passed


def test_injection_fde_alone_can_fail_the_check() -> None:
    # ADE below threshold but final point drifts by 5 mm -> D=FDE >= 1e-3 -> fail.
    orig = _action()
    q_p = orig.q_p.copy()
    q_p[-1, 1] += 5e-3
    r = injection_check(orig, Action(q_p=q_p, q_w=orig.q_w.copy()))
    assert r.drift["ade_p"] < INJECTION_THRESHOLD_M
    assert r.passed_p is False


def test_pass_rates() -> None:
    results = [
        injection_check(_action(), _action()),
        injection_check(_action(), _action(dx_p=1.0)),
        injection_check(_action(), _action(dy_w=1.0)),
        injection_check(_action(), _action()),
    ]
    rates = injection_pass_rates(results)
    assert rates == pytest.approx({"q_p": 0.75, "q_w": 0.75, "both": 0.5, "n": 4})


def test_pass_rates_empty_raises() -> None:
    with pytest.raises(ValueError):
        injection_pass_rates([])
