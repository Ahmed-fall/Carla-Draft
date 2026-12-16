"""M3 PPO-Lagrangian trainer on a fast toy task (no images)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drivesplit.policy.budget_policy import BudgetPolicy  # noqa: E402
from drivesplit.policy.geometry import RegionGrid, budget_from_kept  # noqa: E402
from drivesplit.policy.ppo_lagrangian import PPOLagrangianConfig  # noqa: E402
from drivesplit.policy.rewards import FrameBatch  # noqa: E402
from drivesplit.policy.trainer import PPOLagrangianTrainer, region_log_prob  # noqa: E402


class ToyTask:
    """Regions 0..7 of a 4 x 8 grid hold 'hazards' (feature 0 = 1); reward = share of them kept."""

    name = "toy"

    def __init__(self, n=64, seed=0):
        self.grid = RegionGrid(rows=4, cols=8, n_tiles=1)
        self.base_num_tokens = 128
        self.feature_dim = 4
        g = torch.Generator().manual_seed(seed)
        self.tokens = torch.randn(n, 32, 4, generator=g) * 0.1
        self.hot = torch.zeros(n, 32, dtype=torch.bool)
        for i in range(n):
            self.hot[i, torch.randperm(32, generator=g)[:6]] = True
        self.tokens[..., 0] = self.hot.float()
        self.frame_ids = [f"toy/{i}/0" for i in range(n)]

    def __len__(self):
        return len(self.frame_ids)

    def batch(self, indices):
        idx = torch.as_tensor(np.asarray(indices))
        n = len(idx)
        return FrameBatch(indices=np.asarray(indices), frame_ids=[self.frame_ids[i] for i in idx.tolist()],
                          region_tokens=self.tokens[idx], grid_hw=(4, 8), speed=torch.full((n,), 5.0),
                          command=torch.full((n,), 4, dtype=torch.long), prior=torch.zeros(n, 32))

    def reward(self, batch, keep):
        hot = self.hot[torch.as_tensor(batch.indices)].numpy()
        return (np.asarray(keep) & hot).sum(1) / hot.sum(1)


def _trainer(**kw):
    torch.manual_seed(0)
    task = ToyTask()
    pol = BudgetPolicy(in_dim=4, base_num_tokens=128, head_dim=32, num_heads=4, num_layers=1)
    cfg = PPOLagrangianConfig(rollout_frames=32, minibatch_size=16, lr_policy=3e-3, lr_critic=3e-3, seed=0,
                              rho_min=0.35, rho_max=0.6, **kw)
    return PPOLagrangianTrainer(pol, task, cfg), task


def test_region_log_prob_shape():
    lp = region_log_prob(torch.zeros(2, 5), torch.ones(2, 5, dtype=torch.bool))
    assert lp.shape == (2, 5) and torch.allclose(lp, torch.full((2, 5), np.log(0.5), dtype=torch.float32))


def test_collect_shapes_and_budget_terms():
    tr, _ = _trainer()
    roll = tr.collect()
    assert roll.keep.shape == (32, 32) and roll.old_logp.shape == (32, 32)
    assert np.allclose(roll.rho_real, budget_from_kept(roll.keep.sum(1).numpy(), 32, 128))
    assert torch.allclose(roll.reward, torch.as_tensor(roll.task_reward - roll.penalty, dtype=torch.float32))


def test_learns_to_keep_hazards_and_tracks_budget():
    tr, _ = _trainer(dual_mode="equality", lagrangian_eta=1.0, augmented_coef=10.0, total_updates=60)
    first = tr.update(tr.collect())
    tr.train(59)
    last = tr.history[-10:]
    assert np.mean([h["task_reward"] for h in last]) > first.task_reward + 0.2
    assert abs(np.mean([h["mean_signed_budget_err"] for h in last])) < 0.03
    assert len(tr.history) == 60 and tr.updates_done == 60


def test_state_round_trip_resumes_identically():
    tr1, _ = _trainer()
    tr1.train(2)
    state = tr1.state_dict()
    tr1.train(2)
    tr2, _ = _trainer()
    tr2.load_state_dict(state)
    tr2.train(2)
    for a, b in zip(tr1.history[2:], tr2.history[2:]):
        assert a["task_reward"] == pytest.approx(b["task_reward"]) and a["policy_loss"] == pytest.approx(b["policy_loss"])


def test_encoder_is_frozen_and_joint_ratio_runs():
    from drivesplit.policy.budget_policy import ConvRegionEncoder

    task = ToyTask()
    pol = BudgetPolicy(in_dim=4, base_num_tokens=128, head_dim=32, encoder=ConvRegionEncoder(out_dim=4))
    tr = PPOLagrangianTrainer(pol, task, PPOLagrangianConfig(rollout_frames=8, minibatch_size=8, ratio_mode="joint"))
    assert not any(p.requires_grad for p in pol.encoder.parameters())
    tr.train(1)
    with pytest.raises(ValueError):
        PPOLagrangianTrainer(pol, task, PPOLagrangianConfig(), train_indices=[])
