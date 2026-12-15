"""M5 frame-resampling bootstrap for ratio metrics (flagged: not M6's bootstrap)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from drivesplit.causal import metrics as M


def _frames(n, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return {f"f{i}": float(v) for i, v in enumerate(rng.lognormal(0, 0.5, n) * scale)}


def test_ci_is_flagged_and_brackets_point_estimate():
    es, cb = _frames(300, 1, 2.0), _frames(300, 2, 1.0)
    ci = M.shortcut_ratio_ci(es, cb, n_resamples=2000, seed=42)
    assert ci.method == M.BOOTSTRAP_METHOD and "M5" in ci.method
    assert ci.point == pytest.approx(M.shortcut_ratio(es, cb).value)
    assert ci.low < ci.point < ci.high
    assert ci.n == 300 and ci.n_resamples == 2000 and ci.confidence == 0.95


def test_ci_is_deterministic_per_seed():
    es, cb = _frames(50, 1), _frames(50, 2)
    a = M.shortcut_ratio_ci(es, cb, n_resamples=500, seed=42)
    b = M.shortcut_ratio_ci(es, cb, n_resamples=500, seed=42)
    c = M.shortcut_ratio_ci(es, cb, n_resamples=500, seed=43)
    assert (a.low, a.high) == (b.low, b.high) and (a.low, a.high) != (c.low, c.high)


def test_resampling_is_paired_across_inputs():
    # identical inputs -> every resample gives ratio exactly 1
    d = _frames(40, 3)
    ci = M.shortcut_ratio_ci(d, dict(d), n_resamples=300, seed=0)
    assert ci.low == ci.high == 1.0


def test_resampled_statistic_matches_definition():
    # resample with a known index set and compare against a direct computation
    op, para, cb = _frames(30, 1), _frames(30, 2, 0.3), _frames(30, 3, 2.0)
    stats = M.bootstrap_distribution(M.rho_op, op, para, cb, n_resamples=5, seed=7)
    keys = sorted(op)
    idx = np.random.default_rng(7).integers(0, 30, size=(5, 30))
    for s, row in zip(stats, idx):
        sub = [{f"r{j}": d[keys[i]] for j, i in enumerate(row)} for d in (op, para, cb)]
        assert s == pytest.approx(M.rho_op(*sub).value)


def test_modality_share_and_rho_wrappers():
    held, regen = _frames(100, 4, 0.5), _frames(100, 5)
    ms = M.modality_share_ci(held, regen, n_resamples=500)
    assert ms.point == pytest.approx(M.modality_share(held, regen).value)
    r = M.rho_op_ci(_frames(100, 6, 2.0), _frames(100, 7, 0.2), regen, n_resamples=500)
    assert r.low <= r.point <= r.high


def test_zero_denominator_resamples_are_dropped_and_counted():
    es = {"a": 1.0, "b": 1.0, "c": 1.0}
    cb = {"a": 0.0, "b": 0.0, "c": 1.0}
    ci = M.shortcut_ratio_ci(es, cb, n_resamples=400, seed=0)
    assert 0 < ci.n_invalid < 400
    assert math.isnan(ci.point)  # median denominator of the real data is 0


def test_bad_arguments():
    d = _frames(5)
    with pytest.raises(ValueError):
        M.shortcut_ratio_ci(d, d, n_resamples=0)
    with pytest.raises(ValueError):
        M.shortcut_ratio_ci(d, d, confidence=1.0)


def test_as_dict():
    d = M.shortcut_ratio_ci(_frames(20, 1), _frames(20, 2), n_resamples=100).as_dict()
    assert {"point", "low", "high", "n", "n_resamples", "n_invalid", "confidence", "method"} <= set(d)


def test_cis_ci_brackets_point():
    from drivesplit.causal.metrics import command_influence_share_ci

    rng = np.random.default_rng(0)
    ids = [str(i) for i in range(200)]
    cmd = {k: float(v) for k, v in zip(ids, rng.gamma(2.0, 0.5, 200))}
    cb = {k: float(v) for k, v in zip(ids, rng.gamma(2.0, 1.0, 200))}
    es = {k: float(v) for k, v in zip(ids, rng.gamma(2.0, 0.7, 200))}
    ci = command_influence_share_ci(cmd, cb, es, n_resamples=2000, seed=1)
    assert 0 < ci.low <= ci.point <= ci.high < 1 and ci.n == 200
