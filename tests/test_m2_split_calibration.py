import math

import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.split_calibration import (  # noqa: E402
    cosine_dissimilarity,
    dual_ascent_tau_update,
    retained_token_fraction,
    split_pseudo_labels,
)


def test_cosine_dissimilarity_identical_opposite_orthogonal():
    # [B=1,P=1,D=2]
    parent = torch.tensor([[[1.0, 0.0]]])
    child = torch.tensor([[[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]]])
    d = cosine_dissimilarity(parent, child)
    assert d.shape == (1, 1, 4)
    assert torch.isclose(d[0, 0, 0], torch.tensor(0.0), atol=1e-6)   # identical
    assert torch.isclose(d[0, 0, 1], torch.tensor(1.0), atol=1e-6)   # opposite
    assert torch.isclose(d[0, 0, 2], torch.tensor(0.5), atol=1e-6)   # orthogonal
    assert torch.all((d >= 0.0) & (d <= 1.0))


def test_cosine_dissimilarity_supports_unbatched_and_grad():
    parent = torch.randn(2, 8, requires_grad=True)
    child = torch.randn(2, 4, 8, requires_grad=True)
    d = cosine_dissimilarity(parent, child)
    assert d.shape == (2, 4)
    loss = d.sum()
    loss.backward()
    assert parent.grad is not None
    assert child.grad is not None
    assert torch.isfinite(parent.grad).all()
    assert torch.isfinite(child.grad).all()


def test_cosine_dissimilarity_zero_norm_error_policy():
    parent = torch.zeros(1, 1, 4)
    child = torch.ones(1, 1, 4, 4)
    with pytest.raises(ValueError, match="zero/near-zero"):
        cosine_dissimilarity(parent, child, zero_norm_policy="error")


def test_cosine_dissimilarity_zero_norm_explicit_policy():
    parent = torch.zeros(1, 1, 4)
    child = torch.ones(1, 1, 4, 4)
    d = cosine_dissimilarity(parent, child, zero_norm_policy="zero_similarity")
    # explicit policy: undefined cosine treated as similarity 0 => dissimilarity 0.5
    assert torch.allclose(d, torch.full((1, 1, 4), 0.5))


def test_cosine_dissimilarity_rejects_invalid_eps_and_policy():
    parent = torch.ones(1, 1, 4)
    child = torch.ones(1, 1, 4, 4)
    for bad_eps in [0.0, -1e-8, float("nan"), float("inf"), True, "1e-8"]:
        with pytest.raises((ValueError, TypeError)):
            cosine_dissimilarity(parent, child, eps=bad_eps)
    with pytest.raises(ValueError, match="zero_norm_policy"):
        cosine_dissimilarity(parent, child, zero_norm_policy="bad")


def test_cosine_dissimilarity_very_small_norms_are_rejected_by_default():
    # Very small but finite vector norms should be treated as unstable by policy.
    parent = torch.full((1, 1, 4), 1e-12)
    child = torch.ones(1, 1, 4, 4)
    with pytest.raises(ValueError, match="zero/near-zero"):
        cosine_dissimilarity(parent, child, eps=1e-8, zero_norm_policy="error")
    # Explicit policy still returns the defined fallback (no NaN/Inf).
    d = cosine_dissimilarity(parent, child, eps=1e-8, zero_norm_policy="zero_similarity")
    assert torch.allclose(d, torch.full((1, 1, 4), 0.5))
    assert torch.isfinite(d).all()


def test_cosine_dissimilarity_rejects_bad_shape_and_nonfinite():
    parent = torch.randn(1, 2, 8)
    bad_child = torch.randn(1, 2, 3, 8)  # C!=4
    with pytest.raises(ValueError, match="exactly 4 children"):
        cosine_dissimilarity(parent, bad_child)

    child = torch.randn(1, 2, 4, 8)
    child[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        cosine_dissimilarity(parent, child)


def test_split_pseudo_labels_max_and_strict_threshold():
    # max over 4 children is used; strict '>' means equality does not split.
    dissim = torch.tensor([
        [[0.1, 0.2, 0.3, 0.4], [0.5, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]],
    ])
    labels = split_pseudo_labels(dissim, tau_split=0.4)
    assert labels.shape == (1, 3)
    assert labels.dtype == torch.bool
    assert labels[0, 0].item() is False   # max 0.4 is not > 0.4
    assert labels[0, 1].item() is True    # max 0.5 > 0.4
    assert labels[0, 2].item() is False   # all below

    # Any one child above tau causes split.
    dissim2 = torch.tensor([[[0.0, 0.0, 0.9, 0.0]]])
    assert split_pseudo_labels(dissim2, tau_split=0.5).item() is True


def test_split_pseudo_labels_tau_domain_boundaries():
    dissim = torch.tensor([[[0.0, 0.0, 0.0, 0.0]]])
    assert split_pseudo_labels(dissim, tau_split=0.0).item() is False  # equality at 0
    dissim_one = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    assert split_pseudo_labels(dissim_one, tau_split=1.0).item() is False  # cannot be > 1
    dissim_mid = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    assert split_pseudo_labels(dissim_mid, tau_split=0.0).item() is True


def test_split_pseudo_labels_rejects_bad_inputs():
    with pytest.raises(ValueError, match="exactly 4 children"):
        split_pseudo_labels(torch.randn(1, 2, 3), tau_split=0.5)
    with pytest.raises(ValueError, match="finite"):
        split_pseudo_labels(torch.tensor([[[0.1, float('inf'), 0.2, 0.3]]]), tau_split=0.5)
    for bad_tau in [-0.001, 1.001, float("nan"), float("inf"), True, "0.5"]:
        with pytest.raises((ValueError, TypeError)):
            split_pseudo_labels(torch.zeros(1, 1, 4), tau_split=bad_tau)


def test_retained_token_fraction_mean_and_per_sample():
    # Paper: P(x,M)=||T(x,M)||/||T_fine(x)||, Pbar = mean of per-sample fractions.
    ret = torch.tensor([128, 256, 64])
    fine = torch.tensor([256, 256, 256])
    per = retained_token_fraction(ret, fine, reduction="none")
    assert torch.allclose(per, torch.tensor([0.5, 1.0, 0.25]))
    mean = retained_token_fraction(ret, fine, reduction="mean")
    assert torch.isclose(mean, torch.tensor((0.5 + 1.0 + 0.25) / 3))

    # Variable sample sizes (different fine denominators) handled correctly.
    ret2 = torch.tensor([10, 30])
    fine2 = torch.tensor([20, 60])
    assert torch.isclose(retained_token_fraction(ret2, fine2, reduction="mean"), torch.tensor(0.5))


def test_retained_token_fraction_sum_and_empty_rejected():
    ret = torch.tensor([128, 256, 64])
    fine = torch.tensor([256, 256, 256])
    total = retained_token_fraction(ret, fine, reduction="sum")
    assert torch.isclose(total, torch.tensor(1.75))

    # Empty inputs rejected for every reduction mode.
    for reduction in ["none", "mean", "sum"]:
        with pytest.raises(ValueError, match="must not be empty"):
            retained_token_fraction(torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64), reduction=reduction)


def test_retained_token_fraction_rejects_invalid():
    with pytest.raises(ValueError, match="positive"):
        retained_token_fraction([1], [0])
    with pytest.raises(ValueError, match="cannot exceed"):
        retained_token_fraction([5], [4])
    with pytest.raises(ValueError, match="non-negative"):
        retained_token_fraction([-1], [4])
    with pytest.raises(ValueError, match="integer counts"):
        retained_token_fraction([1.5], [4])


def test_dual_ascent_tau_update_direction_and_bounds():
    # Over budget: retained too much => increase tau (split less).
    up = dual_ascent_tau_update(0.5, measured_fraction=0.8, target_rho=0.7, eta_tau=1e-3)
    assert up > 0.5
    assert math.isclose(up, 0.5 + 1e-3 * (0.8 - 0.7), rel_tol=0, abs_tol=1e-12)

    # Under budget: retained too little => decrease tau.
    down = dual_ascent_tau_update(0.5, measured_fraction=0.6, target_rho=0.7, eta_tau=1e-3)
    assert down < 0.5

    # Exact match => unchanged.
    same = dual_ascent_tau_update(0.5, measured_fraction=0.7, target_rho=0.7, eta_tau=1e-3)
    assert same == 0.5

    # Boundary values for fractions/rho are valid.
    assert dual_ascent_tau_update(0.5, measured_fraction=0.0, target_rho=0.0, eta_tau=1e-3) == 0.5
    assert dual_ascent_tau_update(0.5, measured_fraction=1.0, target_rho=1.0, eta_tau=1e-3) == 0.5

    # Explicit caller-supplied bounds.
    clipped = dual_ascent_tau_update(0.99, measured_fraction=1.0, target_rho=0.0, eta_tau=0.1, bounds=(0.0, 1.0))
    assert clipped == 1.0
    with pytest.raises(ValueError, match="outside bounds"):
        dual_ascent_tau_update(0.99, measured_fraction=1.0, target_rho=0.0, eta_tau=0.1, bounds=(0.0, 1.0), bounds_policy="error")

    # No hidden defaults: no bounds arg means no clipping.
    no_bounds = dual_ascent_tau_update(0.99, measured_fraction=1.0, target_rho=0.0, eta_tau=0.1)
    assert no_bounds > 1.0


def test_dual_ascent_tau_update_rejects_invalid():
    with pytest.raises(ValueError, match="eta_tau must be > 0"):
        dual_ascent_tau_update(0.5, measured_fraction=0.7, target_rho=0.7, eta_tau=0.0)
    with pytest.raises(ValueError, match="finite"):
        dual_ascent_tau_update(float("nan"), measured_fraction=0.7, target_rho=0.7, eta_tau=1e-3)
    with pytest.raises(ValueError, match="within \\[0,1\\]"):
        dual_ascent_tau_update(0.5, measured_fraction=-0.1, target_rho=0.7, eta_tau=1e-3)
    with pytest.raises(ValueError, match="within \\[0,1\\]"):
        dual_ascent_tau_update(0.5, measured_fraction=1.1, target_rho=0.7, eta_tau=1e-3)
    with pytest.raises(ValueError, match="within \\[0,1\\]"):
        dual_ascent_tau_update(0.5, measured_fraction=0.7, target_rho=-0.01, eta_tau=1e-3)
    with pytest.raises(ValueError, match="within \\[0,1\\]"):
        dual_ascent_tau_update(0.5, measured_fraction=0.7, target_rho=1.01, eta_tau=1e-3)
    with pytest.raises(TypeError, match="real number"):
        dual_ascent_tau_update(0.5, measured_fraction=0.7, target_rho=0.7, eta_tau=True)  # bool
    with pytest.raises(ValueError, match="bounds"):
        dual_ascent_tau_update(0.5, measured_fraction=0.7, target_rho=0.7, eta_tau=1e-3, bounds=(1.0, 0.0))
    with pytest.raises(ValueError, match="bounds_policy"):
        dual_ascent_tau_update(0.5, measured_fraction=0.7, target_rho=0.7, eta_tau=1e-3, bounds=(0.0, 1.0), bounds_policy="bad")
    with pytest.raises(ValueError, match="bounds must be an explicit"):
        dual_ascent_tau_update(0.5, measured_fraction=0.7, target_rho=0.7, eta_tau=1e-3, bounds=(0.0,))
