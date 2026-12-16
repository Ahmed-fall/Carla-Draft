"""APT (pixel-entropy 2x2 merging) reduction core."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drivesplit.calibration.reduction import (
    Reduction,
    apt_reduce,
    block_entropy,
    merge_blocks,
    n_kept_exact,
    n_kept_merge,
)
from drivesplit.causal.adapters.random_split import merge_tokens

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _tiles(gray: np.ndarray) -> torch.Tensor:
    """gray [n, H, W] in 0..255 -> ImageNet-normalised tiles [n, 3, H, W]."""
    g = torch.from_numpy(gray.astype(np.float32)) / 255.0
    return (g.unsqueeze(1).expand(-1, 3, -1, -1) - MEAN) / STD


def test_merge_blocks_matches_m5() -> None:
    gen = torch.Generator().manual_seed(0)
    feats = torch.randn(2, 16, 8, generator=gen)
    mask = np.zeros(8, dtype=bool)
    mask[[1, 4, 6]] = True
    red = merge_blocks(feats, mask)
    assert isinstance(red, Reduction)
    assert torch.equal(red.tokens, merge_tokens(feats, mask))
    assert int((red.area_k == 4).sum()) == 3
    assert int((red.area_k == 1).sum()) == red.tokens.shape[0] - 3
    assert int(red.area_k.sum()) == 32
    assert red.area_k.shape[0] == red.tokens.shape[0]


def test_block_entropy_constant_tile_is_zero() -> None:
    ent = block_entropy(_tiles(np.full((2, 8, 8), 128.0)), grid=4, bins=16)
    assert ent.shape == (8,)
    assert np.all(ent == 0.0)


def test_block_entropy_two_level_block_is_one_bit() -> None:
    gray = np.full((1, 8, 8), 100.0)
    gray[0, 0:2, 0:4] = 0.0     # block 0: top half black ...
    gray[0, 2:4, 0:4] = 255.0   # ... bottom half white
    ent = block_entropy(_tiles(gray), grid=4, bins=16)
    assert ent[0] == pytest.approx(1.0)
    assert np.all(ent[1:] == 0.0)


def test_apt_merges_lowest_entropy_first() -> None:
    rng = np.random.default_rng(0)
    gray = np.full((2, 8, 8), 128.0)
    gray[0, 4:8, 0:4] = rng.integers(0, 256, (4, 4))  # tile 0 row 1 col 0 -> block 2
    gray[1, 0:4, 4:8] = rng.integers(0, 256, (4, 4))  # tile 1 row 0 col 1 -> block 5
    feats = torch.randn(2, 16, 4)
    rho = (32 - 3 * 6) / 32  # merge_count == 6
    red = apt_reduce(feats, _tiles(gray), rho, bins=16)
    expected = np.ones(8, dtype=bool)
    expected[[2, 5]] = False
    assert red.keep_mask is not None
    # keep_mask: True = merged
    assert np.array_equal(red.keep_mask, expected)
    assert red.tokens.shape[0] == 32 - 18


@pytest.mark.parametrize("rho,expected", [(0.7, 359), (0.5, 257), (0.35, 179)])
def test_apt_budget_matches_random_split(rho: float, expected: int) -> None:
    assert n_kept_merge(512, 128, rho) == expected


def test_apt_rho_below_floor_raises() -> None:
    feats = torch.randn(2, 16, 4)
    tiles = _tiles(np.full((2, 8, 8), 128.0))
    with pytest.raises(ValueError):
        apt_reduce(feats, tiles, 0.2, bins=16)


def test_apt_rho_one_is_identity() -> None:
    feats = torch.randn(2, 16, 4)
    red = apt_reduce(feats, _tiles(np.full((2, 8, 8), 128.0)), 1.0, bins=16)
    assert torch.equal(red.tokens, feats.reshape(32, 4))
    assert torch.equal(red.area_k, torch.ones(32, dtype=torch.long))


def test_n_kept_exact() -> None:
    assert n_kept_exact(512, 0.5) == 256
    assert n_kept_exact(512, 1.0) == 512
    assert n_kept_exact(4, 0.01) == 1
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            n_kept_exact(512, bad)


def test_block_entropy_integer_gray_binning_is_exact() -> None:
    gray = np.full((1, 8, 8), 16.0)
    gray[0, 0:4, 4:8] = np.tile([16.0, 17.0], (4, 2))  # block 1 mixes 16 and 17 (same bin of 16)
    ent = block_entropy(_tiles(gray), grid=4, bins=16)
    assert np.all(ent == 0.0)


def test_apt_ties_merge_lowest_index_first() -> None:
    feats = torch.randn(2, 16, 4)
    rho = (32 - 3 * 3) / 32  # merge 3 of 8 equally flat blocks
    red = apt_reduce(feats, _tiles(np.full((2, 8, 8), 128.0)), rho, bins=16)
    assert np.array_equal(red.keep_mask, np.arange(8) < 3)


def test_apt_tile_count_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        apt_reduce(torch.randn(2, 16, 4), _tiles(np.full((1, 8, 8), 128.0)), 0.5, bins=16)


def test_apt_block_count_mismatch_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import drivesplit.calibration.reduction as red_mod

    monkeypatch.setattr(red_mod, "block_entropy", lambda *a, **k: np.zeros(7))
    with pytest.raises(ValueError):
        apt_reduce(torch.randn(2, 16, 4), _tiles(np.full((2, 8, 8), 128.0)), 0.5, bins=16)


def test_block_entropy_indivisible_tile_raises() -> None:
    with pytest.raises(ValueError):
        block_entropy(_tiles(np.full((1, 9, 9), 128.0)), grid=4, bins=16)
