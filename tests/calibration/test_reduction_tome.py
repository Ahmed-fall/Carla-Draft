"""ToMe (bipartite soft matching, post-ViT single shot) reduction."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drivesplit.calibration.reduction import _tome_merge, n_kept_exact, tome_reduce


@pytest.mark.parametrize("rho", [0.7, 0.5, 0.35])
def test_tome_exact_budget(rho):
    torch.manual_seed(0)
    feats = torch.randn(2, 256, 16)
    red = tome_reduce(feats, rho)
    k = n_kept_exact(512, rho)
    assert k == round(rho * 512)
    assert red.tokens.shape == (k, 16)
    assert red.area_k.shape == (k,)
    assert red.area_k.dtype == torch.long
    assert int(red.area_k.sum()) == 512
    assert red.keep_mask is None


def test_tome_merges_duplicates_first():
    feats = torch.eye(8).reshape(1, 8, 8).clone()
    feats[0, 3] = feats[0, 2]
    red = tome_reduce(feats, rho=7 / 8)
    assert red.tokens.shape == (7, 8)
    assert sorted(red.area_k.tolist()) == [1, 1, 1, 1, 1, 1, 2]
    i = int(red.area_k.argmax())
    assert torch.allclose(red.tokens[i], feats[0, 2])
    # the merged cluster sits at its earliest member's raster position (2)
    assert i == 2


def test_tome_size_weighted_mean():
    x = torch.tensor([[1.0], [5.0]])
    size = torch.tensor([3, 1])
    first = torch.arange(2)
    out, out_size, _ = _tome_merge(x, size, first, target=1)
    assert out.shape == (1, 1)
    assert float(out[0, 0]) == pytest.approx(2.0)
    assert int(out_size[0]) == 4


def test_tome_identical_tokens_deterministic():
    feats = torch.full((2, 16, 4), 0.37)
    a = tome_reduce(feats, rho=0.5)
    b = tome_reduce(feats, rho=0.5)
    assert torch.equal(a.tokens, b.tokens)
    assert torch.equal(a.area_k, b.area_k)
    assert torch.isfinite(a.tokens).all()
    assert int(a.area_k.sum()) == 32
    assert a.tokens.shape[0] == 16


def test_tome_zero_norm_tokens_finite():
    feats = torch.zeros(1, 8, 4)
    red = tome_reduce(feats, rho=0.5)
    assert torch.isfinite(red.tokens).all()
    assert int(red.area_k.sum()) == 8


def test_tome_rho_one_identity():
    torch.manual_seed(1)
    feats = torch.randn(2, 16, 4)
    red = tome_reduce(feats, rho=1.0)
    assert torch.equal(red.tokens, feats.reshape(-1, 4))
    assert torch.equal(red.area_k, torch.ones(32, dtype=torch.long))


def test_tome_dtype_and_input_checks():
    feats = torch.randn(1, 16, 4).half()
    assert tome_reduce(feats, 0.5).tokens.dtype == torch.float16
    with pytest.raises(ValueError):
        tome_reduce(torch.randn(16, 4), 0.5)
    with pytest.raises(ValueError):
        tome_reduce(torch.randn(1, 16, 4), 0.0)
