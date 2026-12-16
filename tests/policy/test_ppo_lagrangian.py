"""M3 Lagrangian dual variables and PPO loss."""

from __future__ import annotations

import numpy as np
import pytest

from drivesplit.policy.ppo_lagrangian import BinnedLagrangian, LagrangianBudgetController, PPOLagrangianConfig


def test_config_from_yaml_and_validation():
    from drivesplit.config import load_config

    cfg = load_config()
    c = PPOLagrangianConfig.from_cfg(cfg["policy"], cfg["vision"])
    assert (c.rho_min, c.rho_max) == (0.35, 0.85) and c.ppo_epochs >= 1
    for bad in ({"dual_mode": "both"}, {"ratio_mode": "mean"}, {"rho_min": 0.9, "rho_max": 0.5}, {"dual_bins": 0}):
        with pytest.raises(ValueError):
            PPOLagrangianConfig.from_cfg(bad)


def test_bin_weights_interpolate_and_sum_to_one():
    d = BinnedLagrangian(PPOLagrangianConfig(dual_bins=5))
    w = d.weights(np.array([0.35, d.centres[2], 0.6, 0.85]))
    assert np.allclose(w.sum(1), 1.0)
    assert w[1, 2] == pytest.approx(1.0)
    assert w[0, 0] == pytest.approx(1.0) and w[3, 4] == pytest.approx(1.0)  # clamped at the ends
    d.lam = np.arange(5, dtype=float)
    assert d.multiplier(np.array([d.centres[1]]))[0] == pytest.approx(1.0)


def test_dual_update_per_bin_and_modes():
    cfg = PPOLagrangianConfig(dual_bins=2, lagrangian_init=0.1, lagrangian_eta=1.0)
    d = BinnedLagrangian(cfg)
    lo, hi = d.centres
    info = d.update(rho_real=np.array([lo + 0.2, hi - 0.3]), rho=np.array([lo, hi]))
    assert d.lam[0] == pytest.approx(0.3) and d.lam[1] == pytest.approx(0.0)  # [.]_+ clamps
    assert info["bin_error"] == pytest.approx([0.2, -0.3])
    eq = BinnedLagrangian(PPOLagrangianConfig(dual_bins=2, lagrangian_init=0.1, lagrangian_eta=1.0, dual_mode="equality"))
    eq.update(rho_real=np.array([lo + 0.2, hi - 0.3]), rho=np.array([lo, hi]))
    assert eq.lam[1] == pytest.approx(-0.2)
    big = BinnedLagrangian(PPOLagrangianConfig(dual_bins=1, lagrangian_eta=1e6, lambda_max=5.0))
    big.update(np.array([0.9]), np.array([0.5]))
    assert big.lam[0] == 5.0


def test_penalty_with_augmented_term_and_state():
    d = BinnedLagrangian(PPOLagrangianConfig(dual_bins=1, lagrangian_init=2.0, augmented_coef=10.0))
    assert d.penalty(np.array([0.6]), np.array([0.5]))[0] == pytest.approx(2.0 * 0.1 + 5.0 * 0.01)
    st = d.state_dict()
    d2 = BinnedLagrangian(PPOLagrangianConfig(dual_bins=1))
    d2.load_state_dict(st)
    assert d2.lam.tolist() == [2.0]
    with pytest.raises(ValueError):
        BinnedLagrangian(PPOLagrangianConfig(dual_bins=3)).load_state_dict(st)


def test_legacy_scalar_controller_unchanged():
    c = LagrangianBudgetController()
    assert c.compute_penalized_reward(1.0, 0.6, 0.5) == pytest.approx(1.0 - 0.1)
    c.load_state_dict({"lambda": 3.0})
    assert c.state_dict() == {"lambda": 3.0}


def test_ppo_loss_clipping():
    torch = pytest.importorskip("torch")
    from drivesplit.policy.ppo_lagrangian import ppo_policy_loss

    old = torch.zeros(4, 3)
    adv = torch.tensor([1.0, -1.0, 2.0, 0.0])
    loss, info = ppo_policy_loss(old.clone(), old, adv, 0.2)
    assert loss.item() == pytest.approx(-adv.mean().item()) and info["approx_kl"] == pytest.approx(0.0)
    big = old + 1.0  # ratio e > 1.2: positive advantages are clipped at 1.2
    loss2, info2 = ppo_policy_loss(big, old, torch.ones(4), 0.2)
    assert loss2.item() == pytest.approx(-1.2) and info2["clip_frac"] == 1.0
    joint, _ = ppo_policy_loss(old.sum(-1), old.sum(-1), adv, 0.2)
    assert joint.item() == pytest.approx(-adv.mean().item())
