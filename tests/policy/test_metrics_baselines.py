"""M3 metrics and matched-budget selection baselines."""

from __future__ import annotations

import numpy as np
import pytest

from drivesplit.policy import baselines as B
from drivesplit.policy import metrics as M
from drivesplit.policy.geometry import SIMLINGO_GRID, RegionGrid, kept_for_budget


def test_budget_stats_and_target():
    s = M.budget_stats([0.5, 0.52, 0.48, 0.54], 0.5)
    assert s.mean_realised == pytest.approx(0.51) and s.budget_error == pytest.approx(0.01)
    assert s.mean_abs_frame_error == pytest.approx(0.02)
    ok = M.check_budget_target([s, M.budget_stats([0.36], 0.35)])
    assert ok["passed"] and ok["worst_rho"] == 0.5
    assert not M.check_budget_target([M.budget_stats([0.6], 0.5)])["passed"]
    with pytest.raises(ValueError):
        M.budget_stats([], 0.5)


def _table():
    cov = np.zeros((3, 4))
    cov[0, 0] = 1.0  # hazard 0 fully in region 0 (frame 0)
    cov[1, 1], cov[1, 2] = 0.6, 0.4  # hazard 1 split (frame 0)
    cov[2, 3] = 1.0  # hazard 2 in region 3 (frame 1)
    return {"frame": np.array([0, 0, 1]), "coverage": cov, "category": np.array(["a", "b", "a"])}


def test_hazard_recall_and_per_frame():
    keep = np.array([[True, True, False, False], [False, False, False, False]])
    t = _table()
    assert M.hazard_fine_share(keep, t).tolist() == pytest.approx([1.0, 0.6, 0.0])
    r = M.hazard_recall(keep, t, 0.5)
    assert r["n_hazards"] == 3 and r["recall"] == pytest.approx(2 / 3)
    assert M.per_frame_recall(keep, t, 2, 0.7).tolist() == [[1.0, 2.0], [0.0, 1.0]]
    assert np.isnan(M.hazard_recall(keep, {"frame": np.zeros(0, int), "coverage": np.zeros((0, 4))})["recall"])


def test_bootstrap_cis():
    keep = np.ones((2, 4), dtype=bool)
    ci = M.recall_ci(keep, _table(), 2, n_resamples=200)
    assert ci["estimate"] == pytest.approx(1.0) and ci["ci_low"] == pytest.approx(1.0)
    d = M.paired_recall_diff_ci(keep, keep, _table(), 2, n_resamples=200)
    assert d["estimate"] == 0.0 and d["ci_low"] == 0.0 and d["ci_high"] == 0.0
    m = M.mean_ci([1.0, 2.0, 3.0, 4.0], n_resamples=500)
    assert m["ci_low"] <= 2.5 <= m["ci_high"]


def test_uniform_order_is_spread_out():
    order = B.uniform_order(SIMLINGO_GRID)
    assert sorted(order.tolist()) == list(range(128))
    first = order[:4]
    quadrants = {(i // 16 >= 4, i % 16 >= 8) for i in first.tolist()}
    assert len(quadrants) == 4
    small = B.uniform_order(RegionGrid(rows=3, cols=5))
    assert sorted(small.tolist()) == list(range(15))


def test_selectors_match_budget_and_criteria():
    grid = SIMLINGO_GRID
    k = kept_for_budget(0.5, 128, 512)
    ent = np.arange(128, dtype=float)
    for name in ("uniform", "random"):
        assert B.select(name, 0.5, grid, 512, frame_id="f").sum() == k
    e = B.select("entropy", 0.5, grid, 512, entropy=ent)
    assert e.sum() == k and e[-k:].all()
    p = B.select("prior", 0.5, grid, 512, prior=-ent)
    assert p[:k].all()
    a = B.select("random", 0.5, grid, 512, frame_id="f", seed=1)
    assert np.array_equal(a, B.select("random", 0.5, grid, 512, frame_id="f", seed=1))
    assert not np.array_equal(a, B.select("random", 0.5, grid, 512, frame_id="g", seed=1))
    with pytest.raises(ValueError):
        B.select("entropy", 0.5, grid, 512)
    with pytest.raises(ValueError):
        B.select("lofi", 0.5, grid, 512)
    batch = B.select_batch("uniform", 0.7, grid, 512, frame_ids=["a", "b"])
    assert batch.shape == (2, 128)


def test_region_entropy():
    grid = RegionGrid(rows=1, cols=2)
    grey = np.zeros((8, 16))
    grey[:, 8:] = np.tile(np.linspace(0, 0.999, 16), (8, 1))[:, :8]
    e = B.region_entropy(grey, grid, bins=16)
    assert e[0] == 0.0 and e[1] > 2.0
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    assert B.grey_from_rgb_uint8(img).shape == (2, 2)
