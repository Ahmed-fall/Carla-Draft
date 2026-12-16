"""M3 conditioned decision head and budget policy."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drivesplit.policy.budget_policy import (  # noqa: E402
    BudgetPolicy,
    ConvRegionEncoder,
    PixelStatsRegionEncoder,
    budget_offset_logit,
    keep_fraction_for_rho,
    tiles_to_canvas,
)
from drivesplit.policy.conditioning import CommandConditionedDecisionHead, build_m2_head, fourier_positions  # noqa: E402
from drivesplit.policy.geometry import budget_from_kept, kept_for_budget  # noqa: E402


def _inputs(b=2, n=128, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, n, d, generator=g), torch.tensor([5.0, 12.0])[:b], torch.rand(b, n, generator=g)


def test_zero_init_reproduces_m2_head_exactly():
    torch.manual_seed(0)
    base = build_m2_head(64, head_dim=32, num_heads=4, num_layers=2).eval()
    head = CommandConditionedDecisionHead(base).eval()
    tok, v, prior = _inputs()
    ref = base(tok, rho=0.5, v_ego=v / 30.0, corridor_mask=prior)
    logits, feats = head(tok, rho=0.5, v_ego_mps=v, command=torch.tensor([1, 4]), prior=prior, grid_hw=(8, 16))
    assert torch.equal(torch.sigmoid(logits), ref)
    assert feats.shape == (2, 128, 32)


def test_m2_head_is_permutation_equivariant_but_wrapper_is_not():
    """Documents design.md D.3: M2's head cannot tell regions apart; the wrapper's positions can."""
    torch.manual_seed(0)
    base = build_m2_head(16, head_dim=32).eval()
    head = CommandConditionedDecisionHead(base).eval()
    torch.nn.init.normal_(head.query_cond.weight, std=0.5)
    tok, v, prior = _inputs(d=16)
    perm = torch.randperm(128)
    ref = base(tok, rho=0.5, v_ego=v / 30, corridor_mask=prior)
    ref_p = base(tok[:, perm], rho=0.5, v_ego=v / 30, corridor_mask=prior[:, perm])
    assert torch.allclose(ref[:, perm], ref_p, atol=1e-5)
    out, _ = head(tok, rho=0.5, v_ego_mps=v, prior=prior, grid_hw=(8, 16))
    out_p, _ = head(tok[:, perm], rho=0.5, v_ego_mps=v, prior=prior[:, perm], grid_hw=(8, 16))
    assert not torch.allclose(out[:, perm], out_p, atol=1e-3)


def test_command_embedding_changes_output_once_trained():
    head = CommandConditionedDecisionHead(build_m2_head(16, head_dim=32)).eval()
    tok, _, prior = _inputs(d=16)
    a, _ = head(tok, rho=0.5, command=torch.tensor([1, 1]), prior=prior)
    b, _ = head(tok, rho=0.5, command=torch.tensor([2, 2]), prior=prior)
    assert torch.equal(a, b)  # zero init
    torch.nn.init.normal_(head.cmd_emb.weight)
    a, _ = head(tok, rho=0.5, command=torch.tensor([1, 1]), prior=prior)
    b, _ = head(tok, rho=0.5, command=torch.tensor([2, 2]), prior=prior)
    assert not torch.allclose(a, b)
    c, _ = head(tok, rho=0.5, command=torch.tensor([-1, 99]), prior=prior)  # unknown ids -> 0
    d, _ = head(tok, rho=0.5, command=torch.tensor([0, 0]), prior=prior)
    assert torch.equal(c, d)


def test_head_input_validation_and_positions():
    head = CommandConditionedDecisionHead(build_m2_head(16, head_dim=32))
    with pytest.raises(ValueError):
        head(torch.randn(2, 10, 16), rho=0.5, grid_hw=(3, 4))
    with pytest.raises(ValueError):
        head(torch.randn(2, 10, 16), rho=torch.tensor([0.5, 0.5, 0.5]))
    with pytest.raises(TypeError):
        CommandConditionedDecisionHead(torch.nn.Linear(2, 2))
    pos = fourier_positions(8, 16, 4)
    assert pos.shape == (128, 16) and torch.isfinite(pos).all()


def test_budget_offset_meets_rho_in_expectation():
    torch.manual_seed(0)
    pol = BudgetPolicy(in_dim=16, head_dim=32).eval()
    tok, v, prior = _inputs(b=2, d=16)
    for rho in (0.35, 0.5, 0.7, 0.85):
        out = pol(tok, rho=rho, v_ego_mps=v, prior=prior, grid_hw=(8, 16))
        expected = budget_from_kept(out.probs.sum(-1).detach().numpy(), 128, 512)
        assert abs(float(expected.mean()) - rho) < 0.06
    q = keep_fraction_for_rho(torch.tensor([0.25, 1.0, 0.5]), 128, 512)
    assert q.tolist() == pytest.approx([0.0, 1.0, 1.0 / 3.0])
    assert torch.isfinite(budget_offset_logit(torch.tensor([0.25, 1.0]), 128, 512)).all()


def test_decision_modes():
    torch.manual_seed(1)
    pol = BudgetPolicy(in_dim=16, head_dim=32).eval()
    tok, v, prior = _inputs(b=2, d=16)
    out = pol(tok, rho=torch.tensor([0.5, 0.7]), v_ego_mps=v, prior=prior, grid_hw=(8, 16))
    exact = pol.decide(out, torch.tensor([0.5, 0.7]), mode="exact")
    assert exact.sum(-1).tolist() == [kept_for_budget(0.5, 128, 512), kept_for_budget(0.7, 128, 512)]
    exp = pol.decide(out, 0.5, mode="expected")
    assert exp.sum(-1).tolist() == torch.round(out.probs.sum(-1)).long().tolist()
    assert torch.equal(pol.decide(out, 0.5, mode="threshold"), out.probs > 0.5)
    g = torch.Generator().manual_seed(0)
    s = pol.decide(out, 0.5, mode="sample", generator=g)
    assert s.dtype == torch.bool and s.shape == (2, 128)
    with pytest.raises(ValueError):
        pol.decide(out, 0.5, mode="argmax")
    real = pol.realised_rho(exact)
    assert real.tolist() == pytest.approx([float(budget_from_kept(k, 128, 512)) for k in exact.sum(-1).tolist()])


def test_log_prob_and_entropy_match_torch_bernoulli():
    logits = torch.randn(3, 20)
    keep = torch.rand(3, 20) < 0.5
    dist = torch.distributions.Bernoulli(logits=logits)
    assert torch.allclose(BudgetPolicy.log_prob(logits, keep), dist.log_prob(keep.float()).sum(-1), atol=1e-5)
    assert torch.allclose(BudgetPolicy.entropy(logits), dist.entropy().sum(-1), atol=1e-5)


def test_critic_and_describe():
    pol = BudgetPolicy(in_dim=16, head_dim=32)
    tok, v, prior = _inputs(d=16)
    out = pol(tok, rho=0.5, v_ego_mps=v, prior=prior, grid_hw=(8, 16))
    assert out.value.shape == (2,) and torch.equal(out.value, torch.zeros(2))  # zero-init last layer
    d = pol.describe()
    assert d["m3_conditioning_params"] > 0 and d["m2_head_params"] > 0


def test_default_head_size_matches_m2_plan():
    pol = BudgetPolicy(in_dim=1024)
    assert 1.0e6 < pol.describe()["m2_head_params"] < 1.5e6  # ~1.1M (M2 branch) / 1.4M (main stub)


def test_region_encoders():
    canvas = torch.randn(2, 3, 448, 896)
    enc = PixelStatsRegionEncoder()
    f, hw = enc(canvas)
    assert hw == (8, 16) and f.shape == (2, 128, enc.out_dim) and torch.isfinite(f).all()
    f2, hw2 = enc(torch.randn(1, 3, 230, 450))  # padded to /56
    assert hw2 == (5, 9) and f2.shape == (1, 45, enc.out_dim)
    c, hwc = ConvRegionEncoder(out_dim=8)(canvas)
    assert hwc == (8, 16) and c.shape == (2, 128, 8)
    with pytest.raises(ValueError):
        enc(torch.randn(2, 4, 56, 56))
    tiles = torch.randn(2, 2, 3, 448, 448)
    cv = tiles_to_canvas(tiles)
    assert cv.shape == (2, 3, 448, 896) and torch.equal(cv[..., 448:], tiles[:, 1])
