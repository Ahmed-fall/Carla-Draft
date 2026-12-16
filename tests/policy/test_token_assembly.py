"""M3 token assembly from a keep mask (M2's quadtree order)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drivesplit.policy.geometry import budget_from_kept  # noqa: E402
from drivesplit.policy.token_assembly import assemble_from_keep_mask  # noqa: E402


def _tokens(b=2, sh=2, sw=3, d=4):
    n = sh * sw
    coarse = torch.arange(b * 4 * n * d, dtype=torch.float32).reshape(b, 4 * n, d)
    sup = -torch.arange(1, b * n * d + 1, dtype=torch.float32).reshape(b, n, d)
    return coarse, sup, (sh, sw)


def test_all_merged_and_all_kept():
    coarse, sup, hw = _tokens()
    a = assemble_from_keep_mask(coarse, sup, torch.zeros(2, 6, dtype=torch.bool), hw)
    assert torch.equal(a.tokens, sup) and (a.area_k == 16).all() and not a.packed
    k = assemble_from_keep_mask(coarse, sup, torch.ones(2, 6, dtype=torch.bool), hw)
    assert k.tokens.shape == (2, 24, 4) and (k.area_k == 4).all()
    # region (0, 1) emits coarse cells (0,2), (0,3), (1,2), (1,3) of the 4 x 6 coarse grid
    idx = [2, 3, 8, 9]
    assert torch.equal(k.tokens[0, 4:8], coarse[0, idx])
    assert k.token_row[0, 4:8].tolist() == [0, 0, 2, 2] and k.token_col[0, 4:8].tolist() == [4, 6, 4, 6]


def test_metadata_for_merged_region():
    coarse, sup, hw = _tokens()
    keep = torch.ones(2, 6, dtype=torch.bool)
    keep[:, 4] = False  # region (1, 1)
    a = assemble_from_keep_mask(coarse, sup, keep, hw)
    i = 4 * 4  # after four kept regions
    assert a.area_k[0, i] == 16 and a.token_patch_size[0, i] == 56
    assert (a.token_row[0, i], a.token_col[0, i], a.token_height[0, i]) == (4, 4, 4)
    assert torch.equal(a.tokens[0, i], sup[0, 4])


def test_variable_lengths_are_packed():
    coarse, sup, hw = _tokens()
    keep = torch.zeros(2, 6, dtype=torch.bool)
    keep[0, :2] = True
    a = assemble_from_keep_mask(coarse, sup, keep, hw)
    assert a.packed and a.sample_lengths == (12, 6) and a.cu_seqlens.tolist() == [0, 12, 18]
    assert a.tokens.shape == (18, 4) and a.area_k.shape == (18,)


def test_shape_validation():
    coarse, sup, _ = _tokens()
    with pytest.raises(ValueError):
        assemble_from_keep_mask(coarse, sup, torch.zeros(2, 6, dtype=torch.bool), (3, 3))


def test_equals_m2_selection_when_available():
    sel = pytest.importorskip("drivesplit.vision.selection")
    torch.manual_seed(0)
    sh, sw, n = 8, 16, 128
    fine, coarse, sup = torch.randn(2, 16 * n, 6), torch.randn(2, 4 * n, 6), torch.randn(2, n, 6)
    for k in (0, 40, 128):
        keep = torch.zeros(2, n, dtype=torch.bool)
        for b in range(2):
            keep[b, torch.randperm(n)[:k]] = True
        r = sel.select_multiscale_quadtree(
            fine_tokens=fine, coarse_tokens=coarse, super_tokens=sup, fine_grid_hw=(32, 64), coarse_grid_hw=(16, 32),
            super_grid_hw=(8, 16), rho=float(budget_from_kept(k, n, 512)), base_num_tokens=512,
            merge_scores_56=(~keep).float())
        a = assemble_from_keep_mask(coarse, sup, keep, (sh, sw))
        for f in ("tokens", "area_k", "token_patch_size", "token_row", "token_col", "token_height", "token_width"):
            assert torch.equal(getattr(a, f), getattr(r, f))
