import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.selection import select_multiscale_quadtree_sequential  # noqa: E402


def _make_tokens(bsz, gh, gw, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(bsz, gh * gw, d, generator=g)


def _coverage(sel, fine_hw, b=0):
    covered = torch.zeros(fine_hw, dtype=torch.int32)
    for i in range(sel.area_k.shape[1]):
        r = int(sel.token_row[b, i]); c = int(sel.token_col[b, i])
        h = int(sel.token_height[b, i]); w = int(sel.token_width[b, i])
        covered[r:r+h, c:c+w] += 1
    return covered


def test_sequential_all_keep_56():
    bsz, d = 1, 4
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28, n14 = 4, 16, 64
    sel = select_multiscale_quadtree_sequential(
        fine_tokens=_make_tokens(bsz, *fine_hw, d, 1),
        coarse_tokens=_make_tokens(bsz, *coarse_hw, d, 2),
        super_tokens=_make_tokens(bsz, *super_hw, d, 3),
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        split_probs_56=torch.zeros(bsz, n56),
        split_probs_28=torch.ones(bsz, n28),  # should be ignored because no 56 split
    )
    assert sel.tokens.shape == (bsz, n56, d)
    assert torch.all(sel.area_k == 16)
    assert torch.all(sel.token_patch_size == 56)
    assert torch.all(_coverage(sel, fine_hw) == 1)
    assert sel.selected_mask_summary["num_split_56"] == 0
    assert sel.selected_mask_summary["num_active_28_parents"] == 0
    assert sel.selected_mask_summary["num_split_28"] == 0


def test_sequential_all_split_to_14():
    bsz, d = 1, 4
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28, n14 = 4, 16, 64
    sel = select_multiscale_quadtree_sequential(
        fine_tokens=_make_tokens(bsz, *fine_hw, d, 1),
        coarse_tokens=_make_tokens(bsz, *coarse_hw, d, 2),
        super_tokens=_make_tokens(bsz, *super_hw, d, 3),
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        split_probs_56=torch.ones(bsz, n56),
        split_probs_28=torch.ones(bsz, n28),
    )
    assert sel.tokens.shape == (bsz, n14, d)
    assert torch.all(sel.area_k == 1)
    assert torch.all(sel.token_patch_size == 14)
    assert torch.all(_coverage(sel, fine_hw) == 1)
    assert sel.selected_mask_summary["num_split_56"] == 4
    assert sel.selected_mask_summary["num_active_28_parents"] == 16
    assert sel.selected_mask_summary["num_split_28"] == 16


def test_sequential_mixed_depth_coverage_and_parent_child_rule():
    bsz, d = 1, 4
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28 = 4, 16
    # split only first 56 parent; keep others as 56
    p56 = torch.zeros(bsz, n56)
    p56[0, 0] = 0.9
    # for active 28 parents (children of super 0: indices 0,1,4,5), split only index 0
    p28 = torch.zeros(bsz, n28)
    p28[0, 0] = 0.9  # active -> split to 4x14
    p28[0, 15] = 0.9 # inactive (parent 56 index 3 kept) -> MUST be ignored
    sel = select_multiscale_quadtree_sequential(
        fine_tokens=_make_tokens(bsz, *fine_hw, d, 1),
        coarse_tokens=_make_tokens(bsz, *coarse_hw, d, 2),
        super_tokens=_make_tokens(bsz, *super_hw, d, 3),
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        split_probs_56=p56,
        split_probs_28=p28,
    )
    # 3 kept 56 + (3 kept 28 + 4 fine 14) = 10 tokens
    assert sel.tokens.shape == (bsz, 10, d)
    assert torch.all(_coverage(sel, fine_hw) == 1)
    # ensure no 14 tokens came from inactive 28 parent index 15 (row 3,col 3 coarse -> fine rows 6-7 cols 6-7)
    # index 15 is in super 3 (kept), so no fine tokens there
    rows = sel.token_row[0].tolist(); cols = sel.token_col[0].tolist(); ps = sel.token_patch_size[0].tolist()
    for r,c,p in zip(rows,cols,ps):
        if p == 14:
            assert not (r >= 6 and c >= 6), "child of kept 56 parent was selected"
    assert sel.selected_mask_summary["num_split_56"] == 1
    assert sel.selected_mask_summary["num_active_28_parents"] == 4
    assert sel.selected_mask_summary["num_split_28"] == 1


def test_sequential_threshold_is_deterministic_gt_0_5():
    bsz, d = 1, 2
    super_hw, coarse_hw, fine_hw = (1, 1), (2, 2), (4, 4)
    n56, n28 = 1, 4
    base = dict(
        fine_tokens=_make_tokens(bsz, *fine_hw, d, 1),
        coarse_tokens=_make_tokens(bsz, *coarse_hw, d, 2),
        super_tokens=_make_tokens(bsz, *super_hw, d, 3),
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
    )
    # exactly 0.5 should NOT split (rule is p > 0.5)
    sel_eq = select_multiscale_quadtree_sequential(split_probs_56=torch.full((bsz,n56), 0.5), split_probs_28=torch.full((bsz,n28), 0.5), **base)
    assert torch.all(sel_eq.token_patch_size == 56)
    sel_gt = select_multiscale_quadtree_sequential(split_probs_56=torch.full((bsz,n56), 0.5001), split_probs_28=torch.full((bsz,n28), 0.0), **base)
    assert torch.all(sel_gt.token_patch_size == 28)


def test_sequential_batch_independent():
    bsz, d = 2, 4
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28 = 4, 16
    fine = _make_tokens(bsz, *fine_hw, d, 1)
    coarse = _make_tokens(bsz, *coarse_hw, d, 2)
    super = _make_tokens(bsz, *super_hw, d, 3)
    p56 = torch.zeros(bsz, n56)
    p56[1, 0] = 0.9  # only batch 1 splits first super
    p28 = torch.zeros(bsz, n28)
    p28[0, 0] = 0.9  # should be ignored for batch 0 because batch 0 kept all 56
    p28[1, 0] = 0.9
    sel = select_multiscale_quadtree_sequential(
        fine_tokens=fine, coarse_tokens=coarse, super_tokens=super,
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        split_probs_56=p56, split_probs_28=p28,
    )

    def _covered_from_flat(ps, rows, cols, hs, ws):
        covered = torch.zeros(fine_hw, dtype=torch.int32)
        for i in range(len(ps)):
            r = int(rows[i]); c = int(cols[i]); h = int(hs[i]); w = int(ws[i])
            covered[r:r+h, c:c+w] += 1
        return covered

    if sel.tokens.ndim == 3:
        # Stacked [B,N,...]
        b0_ps = sel.token_patch_size[0]
        b1_ps = sel.token_patch_size[1]
        cov0 = _coverage(sel, fine_hw, b=0)
        cov1 = _coverage(sel, fine_hw, b=1)
    else:
        # Packed [sum_N,...] for variable-length batch: batch 0 then batch 1.
        n0 = int((sel.selected_mask_summary["num_active_28_parents"][0] == 0) and 4)  # no splits => 4 kept 56
        # Compute n0/n1 from actual split counts in summary.
        n_split56_0 = int(sel.selected_mask_summary["num_split_56"][0])
        n_split28_0 = int(sel.selected_mask_summary["num_split_28"][0])
        n_split56_1 = int(sel.selected_mask_summary["num_split_56"][1])
        n_split28_1 = int(sel.selected_mask_summary["num_split_28"][1])
        n0 = (n56 - n_split56_0) + (n_split56_0 * 4 - n_split28_0) + (n_split28_0 * 4)
        n1 = (n56 - n_split56_1) + (n_split56_1 * 4 - n_split28_1) + (n_split28_1 * 4)
        assert n0 + n1 == sel.tokens.shape[0]
        b0_ps = sel.token_patch_size[:n0]
        b1_ps = sel.token_patch_size[n0:n0+n1]
        cov0 = _covered_from_flat(b0_ps.tolist(), sel.token_row[:n0].tolist(), sel.token_col[:n0].tolist(), sel.token_height[:n0].tolist(), sel.token_width[:n0].tolist())
        cov1 = _covered_from_flat(b1_ps.tolist(), sel.token_row[n0:n0+n1].tolist(), sel.token_col[n0:n0+n1].tolist(), sel.token_height[n0:n0+n1].tolist(), sel.token_width[n0:n0+n1].tolist())

    # batch 0: no splits => 4 tokens, all 56, full coverage
    assert int((b0_ps == 56).sum().item()) == 4
    assert b0_ps.numel() == 4
    assert torch.all(cov0 == 1)
    # batch 1: one 56 split, one of its 28 children split; full coverage
    assert torch.all(cov1 == 1)
    assert int(sel.selected_mask_summary["num_active_28_parents"][0]) == 0
    assert int(sel.selected_mask_summary["num_active_28_parents"][1]) == 4
