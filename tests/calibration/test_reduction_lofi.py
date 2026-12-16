"""LoFi / SVD-Prune (leverage-score) reduction."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drivesplit.calibration.reduction import _lofi_keep_indices, lofi_reduce


def _kept_indices(feats: torch.Tensor, tokens: torch.Tensor) -> list[int]:
    flat = feats.reshape(-1, feats.shape[-1])
    idx = []
    for row in tokens:
        hits = (flat == row).all(dim=1).nonzero().flatten()
        idx.append(int(hits[0]))
    return idx


def test_lofi_keeps_outlier_tokens():
    feats = torch.ones(1, 32, 8)
    feats[0, 17] = torch.arange(8, dtype=torch.float32)
    red = lofi_reduce(feats, rho=1 / 32, rank=4)
    assert red.tokens.shape == (1, 8)
    assert torch.equal(red.tokens[0], feats[0, 17])
    assert red.keep_mask is None
    assert torch.equal(red.area_k, torch.ones(1, dtype=torch.long))


def test_lofi_exact_budget_and_order():
    torch.manual_seed(0)
    feats = torch.randn(2, 256, 16)
    red = lofi_reduce(feats, rho=0.5, rank=8)
    assert red.tokens.shape == (256, 16)
    assert red.area_k.shape == (256,)
    idx = _kept_indices(feats, red.tokens)
    assert all(b > a for a, b in zip(idx, idx[1:]))


def test_lofi_all_identical_tokens():
    feats = torch.full((2, 256, 16), 0.7)
    red = lofi_reduce(feats, rho=0.5, rank=8)
    assert red.tokens.shape == (256, 16)
    assert torch.isfinite(red.tokens).all()
    # all rows are equal, so check by position: lowest indices kept -> first 256 of 512
    assert _lofi_keep_indices(feats, 0.5, 8).tolist() == list(range(256))


def test_lofi_preserves_dtype():
    torch.manual_seed(0)
    feats = torch.randn(1, 64, 8).to(torch.bfloat16)
    red = lofi_reduce(feats, rho=0.25, rank=4)
    assert red.tokens.dtype == torch.bfloat16
    assert red.tokens.shape == (16, 8)


@pytest.mark.parametrize(
    "shape,val",
    [((2, 256, 64), 0.7), ((2, 256, 896), 0.7), ((1, 256, 2048), -2.71), ((1, 200, 64), 0.7)],
)
def test_lofi_identical_ties_keep_lowest_indices(shape, val):
    feats = torch.full(shape, val)
    n = shape[0] * shape[1]
    k = n // 2
    assert _lofi_keep_indices(feats, 0.5, 8).tolist() == list(range(k))
