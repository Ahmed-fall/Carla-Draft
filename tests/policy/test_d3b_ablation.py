"""D3b ablation: the prior without SimLingo's "in N meter" distance (docs/DECISIONS.md section 4.1)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drivesplit.policy import evaluate as E  # noqa: E402
from drivesplit.policy.budget_policy import BudgetPolicy  # noqa: E402
from drivesplit.policy.command_prior import DEFAULT_PRIOR_CFG, build_command_prior  # noqa: E402
from drivesplit.policy.rewards import SyntheticHazardTask  # noqa: E402


@pytest.fixture(scope="module")
def task():
    return SyntheticHazardTask(24, seed=7)


def test_distance_dropped_rebuilds_only_the_prior(task):
    idx = list(range(len(task)))
    base, view = task.batch(idx), E.DistanceDropped(task).batch(idx)
    assert torch.equal(base.region_tokens, view.region_tokens) and torch.equal(base.command, view.command)
    assert view.prior.dtype == base.prior.dtype and view.prior.shape == base.prior.shape
    for j in idx:
        want = build_command_prior(float(base.speed[j]), int(base.command[j]), None, grid=task.grid, cfg=task.prior_cfg)
        np.testing.assert_allclose(view.prior[j].numpy(), want)
    # junction frames whose distance is not the 20 m fallback get a different prior; others are unchanged
    moved = [j for j in idx if not np.allclose(base.prior[j].numpy(), view.prior[j].numpy())]
    assert moved, "no frame depends on the distance"
    for j in moved:
        assert task.dist[j] is not None and int(task.dist[j]) != int(DEFAULT_PRIOR_CFG.default_junction_m)
    assert E.DistanceDropped(task).grid is task.grid and len(E.DistanceDropped(task)) == len(task)
    with pytest.raises(ValueError, match="unknown ablation"):
        E.ablation_task(task, "no_speed")


def test_ablation_rows_only_at_the_ablation_rho(task):
    torch.manual_seed(0)
    policy = BudgetPolicy(in_dim=task.feature_dim, base_num_tokens=512, head_dim=16, num_heads=2, num_layers=1,
                          n_freq=2)
    idx = list(range(len(task)))
    res = E.evaluate_hazards(policy, task, idx, [task.hazards[i] for i in idx], rhos=(0.7, 0.5), n_resamples=50,
                             ablations=("no_distance",))
    half, other = res["per_rho"]["0.50"], res["per_rho"]["0.70"]
    assert {"policy_exact_no_distance", "prior_no_distance"} <= set(half["methods"])
    assert not any(k.endswith("_no_distance") for k in other["methods"])
    assert {"policy_exact_no_distance", "prior_no_distance"} <= set(half["paired_vs_policy_exact"])
    assert half["methods"]["policy_exact_no_distance"]["mean_fine_share"] == pytest.approx(
        half["methods"]["policy_exact"]["mean_fine_share"])  # same matched budget
    none = E.evaluate_hazards(policy, task, idx, [task.hazards[i] for i in idx], rhos=(0.5,), n_resamples=50)
    assert not any(k.endswith("_no_distance") for k in none["per_rho"]["0.50"]["methods"])
