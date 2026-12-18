import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.selection import (  # noqa: E402
    select_multiscale_quadtree_budgeted_faithful,
    select_multiscale_quadtree_faithful_budgeted,
    select_multiscale_quadtree_sequential,
)
from drivesplit.interfaces import NavInput  # noqa: E402
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision  # noqa: E402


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


def _base_args(bsz=1, d=4):
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    return dict(
        fine_tokens=_make_tokens(bsz, *fine_hw, d, 1),
        coarse_tokens=_make_tokens(bsz, *coarse_hw, d, 2),
        super_tokens=_make_tokens(bsz, *super_hw, d, 3),
        fine_grid_hw=fine_hw,
        coarse_grid_hw=coarse_hw,
        super_grid_hw=super_hw,
    )


def test_faithful_budgeted_rho1_dense_baseline_n14_keeps_all_fine():
    # Dense baseline defined as n14 => rho=1.0 means full fine (no compression).
    args = _base_args()
    n14 = 64
    sel = select_multiscale_quadtree_budgeted_faithful(
        **args,
        split_probs_56=torch.ones(1, 4),
        split_probs_28=torch.ones(1, 16),
        rho=1.0,
        base_num_tokens=n14,
    )
    assert sel.tokens.shape[1] == n14
    assert torch.all(sel.area_k == 1)
    assert sel.selected_mask_summary["requested_tokens"] == n14
    assert sel.selected_mask_summary["achieved_tokens"] == n14
    assert sel.selected_mask_summary["budget_feasible"] is True
    assert sel.selected_mask_summary["effective_rho"] == pytest.approx(1.0)
    assert torch.all(_coverage(sel, (8, 8)) == 1)


def test_faithful_budgeted_rho1_baseline_n28_keeps_all_28():
    args = _base_args()
    n28 = 16
    sel = select_multiscale_quadtree_budgeted_faithful(
        **args,
        # A 28-pixel baseline means every 56-pixel parent is split and every
        # 28-pixel child is kept.  p56=0 correctly prefers 56 merges, so it is
        # not the probability configuration for an all-28 expectation.
        split_probs_56=torch.ones(1, 4),
        split_probs_28=torch.zeros(1, 16),
        rho=1.0,
        base_num_tokens=n28,
    )
    assert sel.tokens.shape[1] == n28
    assert torch.all(sel.area_k == 4)
    assert sel.selected_mask_summary["achieved_tokens"] == n28
    assert sel.selected_mask_summary["effective_rho"] == pytest.approx(1.0)
    assert torch.all(_coverage(sel, (8, 8)) == 1)


def test_faithful_budgeted_respects_budget_and_faithful_probs():
    # Need fewer tokens: should merge lowest-p56 groups first.
    args = _base_args()
    n28 = 16
    p56 = torch.tensor([[0.9, 0.1, 0.8, 0.2]])  # merge low-p56 first: indices 1,3
    p28 = torch.zeros(1, 16)
    # rho gives requested below n28: target 10 => k=-2 merges
    sel = select_multiscale_quadtree_budgeted_faithful(
        **args, split_probs_56=p56, split_probs_28=p28, rho=10 / 16, base_num_tokens=n28
    )
    assert sel.selected_mask_summary["requested_tokens"] == 10
    assert sel.selected_mask_summary["target_tokens"] == 10
    assert sel.selected_mask_summary["achieved_tokens"] == 10
    assert sel.selected_mask_summary["budget_feasible"] is True
    # merged super regions should be the low-prob ones (1 and 3).
    # merged region is represented as 56 token covering its 4x4 fine area.
    ps = sel.token_patch_size[0].tolist()
    rows = sel.token_row[0].tolist(); cols = sel.token_col[0].tolist()
    merged_origins = {(r, c) for r, c, p in zip(rows, cols, ps) if p == 56}
    assert (0, 4) in merged_origins  # super idx 1 (sr=0,sc=1)
    assert (4, 4) in merged_origins  # super idx 3 (sr=1,sc=1)
    assert torch.all(_coverage(sel, (8, 8)) == 1)


def test_faithful_budgeted_split_direction_uses_highest_p28():
    args = _base_args()
    n28 = 16
    p56 = torch.ones(1, 4)  # irrelevant for split mode
    p28 = torch.zeros(1, 16)
    p28[0, 5] = 0.99
    p28[0, 2] = 0.8
    # request 22 tokens => k=+2 splits
    sel = select_multiscale_quadtree_budgeted_faithful(
        **args, split_probs_56=p56, split_probs_28=p28, rho=22 / 16, base_num_tokens=n28
    )
    assert sel.selected_mask_summary["achieved_tokens"] == 22
    assert sel.selected_mask_summary["num_splits"] == 2
    assert torch.all(_coverage(sel, (8, 8)) == 1)
    # split 28 indices 5 and 2 should produce 14-patch tokens at their fine locations.
    rows = sel.token_row[0].tolist(); cols = sel.token_col[0].tolist(); ps = sel.token_patch_size[0].tolist()
    fine_origins = {(r, c) for r, c, p in zip(rows, cols, ps) if p == 14}
    # coarse idx 2 -> (cr=0,cc=2) fine origins (0,4),(0,5),(1,4),(1,5)
    assert (0, 4) in fine_origins
    # coarse idx 5 -> (cr=1,cc=1) fine origins (2,2),(2,3),(3,2),(3,3)
    assert (2, 2) in fine_origins


def test_faithful_budgeted_infeasible_reports_nearest_lattice():
    args = _base_args()
    n28 = 16
    # requested 11 is not on n28+3*k lattice (10 or 13). nearest is 10 (k=-2).
    sel = select_multiscale_quadtree_budgeted_faithful(
        **args,
        split_probs_56=torch.linspace(0, 1, 4).unsqueeze(0),
        split_probs_28=torch.zeros(1, 16),
        rho=11 / 16,
        base_num_tokens=n28,
    )
    s = sel.selected_mask_summary
    assert s["requested_tokens"] == 11
    assert s["budget_feasible"] is False
    assert s["achieved_tokens"] in (10, 13)
    assert abs(s["achieved_tokens"] - 11) <= 2
    assert (s["achieved_tokens"] - 16) % 3 == 0
    assert torch.all(_coverage(sel, (8, 8)) == 1)


def test_faithful_budgeted_deterministic_and_non512_baseline():
    args = _base_args()
    p56 = torch.rand(1, 4)
    p28 = torch.rand(1, 16)
    # non-512 baseline
    sel1 = select_multiscale_quadtree_budgeted_faithful(**args, split_probs_56=p56, split_probs_28=p28, rho=0.7, base_num_tokens=200)
    sel2 = select_multiscale_quadtree_budgeted_faithful(**args, split_probs_56=p56, split_probs_28=p28, rho=0.7, base_num_tokens=200)
    assert torch.equal(sel1.tokens, sel2.tokens)
    assert torch.equal(sel1.token_patch_size, sel2.token_patch_size)
    assert sel1.selected_mask_summary["dense_baseline_tokens"] == 200
    assert sel1.selected_mask_summary["requested_tokens"] == 140
    assert sel1.selected_mask_summary["achieved_tokens"] == sel1.tokens.shape[1]
    assert sel1.selected_mask_summary["effective_rho"] == pytest.approx(sel1.tokens.shape[1] / 200)
    assert torch.all(_coverage(sel1, (8, 8)) == 1)


def test_faithful_budgeted_invalid_inputs_and_probability_edges():
    args = _base_args()
    # invalid base/rho type issues surface as normal python errors; invalid probs raise.
    with pytest.raises(ValueError, match="finite"):
        select_multiscale_quadtree_budgeted_faithful(
            **args,
            split_probs_56=torch.tensor([[0.0, float('nan'), 0.0, 0.0]]),
            split_probs_28=torch.zeros(1, 16),
            rho=1.0,
            base_num_tokens=16,
        )
    with pytest.raises(ValueError, match="base_num_tokens"):
        select_multiscale_quadtree_budgeted_faithful(
            **args, split_probs_56=torch.zeros(1, 4), split_probs_28=torch.zeros(1, 16), rho=1.0, base_num_tokens=0
        )

    # edge probs 0/1 are valid
    sel = select_multiscale_quadtree_budgeted_faithful(
        **args,
        split_probs_56=torch.zeros(1, 4),
        split_probs_28=torch.ones(1, 16),
        rho=4.0,
        base_num_tokens=16,
    )
    assert sel.selected_mask_summary["achieved_tokens"] == 64
    assert torch.all(_coverage(sel, (8, 8)) == 1)


def test_existing_sequential_selector_still_available_backward_compat():
    # Old sequential function remains callable with old semantics.
    args = _base_args()
    sel = select_multiscale_quadtree_sequential(
        **args,
        split_probs_56=torch.zeros(1, 4),
        split_probs_28=torch.ones(1, 16),
    )
    assert sel.tokens.shape == (1, 4, 4)
    assert sel.selected_mask_summary["budget_policy"] == "none_phase_a_sequential_p_gt_0_5"


def test_patchifier_faithful_path_consumes_rho_and_reports_budget_metadata():
    model = MultiScaleSplitVision(
        cfg={
            "vision": {"image_size": [56, 56], "num_tiles": 2, "base_num_tokens": 64, "embed_dim": 32},
            "patchifier": {
                "selection_mode": "sequential_split_p_gt_0_5",
                "decision_head_arch": "split_faithful",
                "embedding_mode": "legacy_derived_conv",
            },
        }
    )
    images = torch.randn(1, 2, 3, 56, 56)
    nav = NavInput.build(torch.tensor([[[15.0, 0.0], [30.0, 0.0]]]))
    out_lo = model(images, ego_state=None, nav=nav, rho=0.25)
    out_hi = model(images, ego_state=None, nav=nav, rho=4.0)
    n_lo = out_lo.aux_timing["num_tokens"]
    n_hi = out_hi.aux_timing["num_tokens"]
    assert n_hi > n_lo
    for out, rho in [(out_lo, 0.25), (out_hi, 4.0)]:
        sel = out.aux_timing["selection"]
        assert "requested_tokens" in sel
        assert "achieved_tokens" in sel
        assert "budget_feasible" in sel
        assert sel["dense_baseline_tokens"] == 64
        assert sel["rho_requested"] == pytest.approx(float(rho))
        assert out.aux_timing["effective_rho"] == pytest.approx(sel["achieved_tokens"] / 64)
        assert out.aux_timing["target_rho"] == pytest.approx(float(rho))

def _all_valid_group_configs(p56_g, p28_children, eps=1e-6):
    # Exhaustive valid configs for one 56-group: (cost, score, merged, child_split)
    import math
    def lp(p):
        p=min(1.0-eps,max(eps,float(p))); return math.log(p)
    opts=[]
    opts.append((1, lp(1-p56_g), True, (False,False,False,False)))
    for mask in range(16):
        child_split=tuple(((mask>>i)&1)==1 for i in range(4))
        cost=4+3*sum(child_split)
        score=lp(p56_g)+sum(lp(p28_children[i]) if child_split[i] else lp(1-p28_children[i]) for i in range(4))
        opts.append((cost,score,False,child_split))
    return opts


def _exhaustive_best(target, p56_list, p28_by_group, eps=1e-6):
    # brute force over all valid group assignments (small n56 only)
    best=None
    best_cfg=None
    def rec(i, cost, score, cfg):
        nonlocal best,best_cfg
        if cost>target: return
        if i==len(p56_list):
            if cost==target and (best is None or score>best):
                best=score; best_cfg=list(cfg)
            return
        for opt in _all_valid_group_configs(p56_list[i], p28_by_group[i], eps):
            cfg.append(opt)
            rec(i+1,cost+opt[0],score+opt[1],cfg)
            cfg.pop()
    rec(0,0,0.0,[])
    return best,best_cfg


def test_dp_matches_exhaustive_optimum_small_hierarchy():
    # 2x1 super => n56=2, n28=8, n14=32
    super_hw, coarse_hw, fine_hw = (1,2),(2,4),(4,8)
    bsz,d=1,2
    args=dict(
        fine_tokens=_make_tokens(bsz,*fine_hw,d,1),
        coarse_tokens=_make_tokens(bsz,*coarse_hw,d,2),
        super_tokens=_make_tokens(bsz,*super_hw,d,3),
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
    )
    p56=torch.tensor([[0.2,0.8]])
    p28=torch.tensor([[0.1,0.9,0.2,0.8, 0.7,0.3,0.6,0.4]])
    n56,n28,n14=2,8,32
    for rho in [0.2, 0.5, 1.0, 2.0, 4.0]:
        sel=select_multiscale_quadtree_faithful_budgeted(**args, split_probs_56=p56, split_probs_28=p28, rho=rho, base_num_tokens=n28)
        s=sel.selected_mask_summary
        assert s["achieved_tokens"]==s["target_tokens"]
        assert (s["achieved_tokens"]-n28)%3==0
        # exhaustive
        p56_list=p56[0].tolist()
        p28_values = p28[0].tolist()
        p28_by_group=[
            [p28_values[i] for i in (0, 1, 4, 5)],
            [p28_values[i] for i in (2, 3, 6, 7)],
        ]
        best,_=_exhaustive_best(s["target_tokens"], p56_list, p28_by_group, eps=1e-6)
        assert best is not None
        assert s["objective_score"] == pytest.approx(best, rel=1e-5, abs=1e-5)
        assert torch.all(_coverage(sel, fine_hw) == 1)


def test_mixed_merge_and_split_selected_when_optimal():
    # Construct case where pure-merge/split at same count is worse than mixed.
    super_hw, coarse_hw, fine_hw = (1,2),(2,4),(4,8)
    bsz,d=1,2
    args=dict(
        fine_tokens=_make_tokens(bsz,*fine_hw,d,1),
        coarse_tokens=_make_tokens(bsz,*coarse_hw,d,2),
        super_tokens=_make_tokens(bsz,*super_hw,d,3),
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
    )
    # target = n28 = 8 (k=0). Pure all-28 is one option.
    # Make group0 very likely to merge (low p56) and group1 very likely to split with one child very likely split.
    # Mixed: merge group0 (-3) and split group1 + split one child (+3) => total 8, but better score.
    p56=torch.tensor([[0.01, 0.99]])
    p28=torch.tensor([[0.5,0.5,0.5,0.5,  0.01,0.01,0.01,0.99]])
    sel=select_multiscale_quadtree_faithful_budgeted(**args, split_probs_56=p56, split_probs_28=p28, rho=1.0, base_num_tokens=8)
    s=sel.selected_mask_summary
    assert s["achieved_tokens"]==8
    ps=sel.token_patch_size[0].tolist(); rows=sel.token_row[0].tolist(); cols=sel.token_col[0].tolist()
    merged={(r,c) for r,c,p in zip(rows,cols,ps) if p==56}
    fine={(r,c) for r,c,p in zip(rows,cols,ps) if p==14}
    # mixed solution expected: group0 merged, group1 split with last child split to 14
    assert (0,0) in merged
    assert len(fine) == 4  # one 28-child split
    # exhaustive check
    p56_list=p56[0].tolist()
    p28_values = p28[0].tolist()
    p28_by_group=[
        [p28_values[i] for i in (0, 1, 4, 5)],
        [p28_values[i] for i in (2, 3, 6, 7)],
    ]
    best,_=_exhaustive_best(8,p56_list,p28_by_group,eps=1e-6)
    assert s["objective_score"] == pytest.approx(best, rel=1e-5, abs=1e-5)
    assert torch.all(_coverage(sel, fine_hw) == 1)


def test_invalid_rho_and_probability_inputs_rejected():
    args=_base_args()
    with pytest.raises(ValueError, match="rho must be finite"):
        select_multiscale_quadtree_faithful_budgeted(**args, split_probs_56=torch.zeros(1,4), split_probs_28=torch.zeros(1,16), rho=float('nan'), base_num_tokens=16)
    with pytest.raises(ValueError, match="rho must be finite"):
        select_multiscale_quadtree_faithful_budgeted(**args, split_probs_56=torch.zeros(1,4), split_probs_28=torch.zeros(1,16), rho=float('inf'), base_num_tokens=16)
    with pytest.raises(ValueError, match="rho must be finite"):
        select_multiscale_quadtree_faithful_budgeted(**args, split_probs_56=torch.zeros(1,4), split_probs_28=torch.zeros(1,16), rho=-0.1, base_num_tokens=16)
    with pytest.raises(ValueError, match="within \\[0,1\\]"):
        select_multiscale_quadtree_faithful_budgeted(**args, split_probs_56=torch.tensor([[0,0,0,1.2]]), split_probs_28=torch.zeros(1,16), rho=1.0, base_num_tokens=16)
    with pytest.raises(ValueError, match="last dim"):
        select_multiscale_quadtree_faithful_budgeted(**args, split_probs_56=torch.zeros(1,3), split_probs_28=torch.zeros(1,16), rho=1.0, base_num_tokens=16)
