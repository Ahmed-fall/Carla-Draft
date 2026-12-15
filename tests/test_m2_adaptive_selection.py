"""M2 Batch 2 tests: split-decision head and adaptive quadtree token selection.

Covers:
- SplitDecisionHead output shape/range and parameter-count budget
- deterministic selection
- rho boundary/intermediate values and token-budget compliance
- no spatial coverage gaps/overlaps (exact-once coverage)
- 3-level hierarchy (56/28/14) correctness
- batch handling
- token/area metadata consistency
- edge cases (all-merge / all-base / all-split)
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision, SplitDecisionHead  # noqa: E402
from drivesplit.vision.selection import select_multiscale_quadtree  # noqa: E402
from drivesplit.vision.multiscale_patchifier import pack_variable_length_tokens  # noqa: E402


def _make_tokens(bsz, gh, gw, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(bsz, gh * gw, d, generator=g)


def _expected_base_counts(super_hw, coarse_hw, fine_hw):
    sh, sw = super_hw
    ch, cw = coarse_hw
    fh, fw = fine_hw
    return sh * sw, ch * cw, fh * fw


def test_split_decision_head_shapes_range_and_param_count():
    torch.manual_seed(0)
    head = SplitDecisionHead(in_dim=1024, head_dim=192, num_heads=4, num_layers=2, ff_mult=2)
    n_params = head.parameter_count()
    # Expected exact count for default architecture:
    # in_proj 1024*192+192=196800
    # cond_mlp (3*192+192) + (192*192+192)=768 + 37056 = 37824
    # TransformerDecoderLayer (d=192, nhead=4, ff=384, gelu, batch_first):
    #   self_attn 148224 + cross_attn 148224 + linear1 74112 + linear2 73920 + 3*LayerNorm(384)=1152 = 445632
    # 2 layers = 891264; out_head 192+1=193; total = 1,126,081
    assert n_params == 1_126_081, n_params

    x = torch.randn(2, 64, 1024)
    p = head(x, rho=0.7, v_ego=torch.tensor([10.0, 5.0]), corridor_mask=torch.zeros(2, 64))
    assert p.shape == (2, 64)
    assert torch.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    # Different rho / conditioning should be accepted and produce valid probs.
    p2 = head(x, rho=0.35, v_ego=None, corridor_mask=None)
    assert p2.shape == (2, 64)
    assert torch.isfinite(p2).all()


def test_selection_all_base_rho1_covers_grid_exactly_once():
    # One 448-like tile grid: 56->8x8, 28->16x16, 14->32x32
    bsz, d = 2, 8
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)  # small synthetic
    n56, n28, n14 = _expected_base_counts(super_hw, coarse_hw, fine_hw)
    super_t = _make_tokens(bsz, *super_hw, d, seed=1)
    coarse_t = _make_tokens(bsz, *coarse_hw, d, seed=2)
    fine_t = _make_tokens(bsz, *fine_hw, d, seed=3)

    sel = select_multiscale_quadtree(
        fine_tokens=fine_t,
        coarse_tokens=coarse_t,
        super_tokens=super_t,
        fine_grid_hw=fine_hw,
        coarse_grid_hw=coarse_hw,
        super_grid_hw=super_hw,
        rho=1.0,
        base_num_tokens=n28,
        merge_scores_56=torch.zeros(bsz, n56),
        split_scores_28=torch.zeros(bsz, n28),
    )
    assert sel.tokens.shape == (bsz, n28, d)
    assert sel.area_k.shape == (bsz, n28)
    assert torch.all(sel.area_k == 4)
    assert torch.all(sel.token_patch_size == 28)
    assert sel.selected_mask_summary["num_merges"] == 0
    assert sel.selected_mask_summary["num_splits"] == 0

    # Exact-once coverage in fine-grid units.
    for b in range(bsz):
        covered = torch.zeros(fine_hw, dtype=torch.int32)
        for i in range(sel.area_k.shape[1]):
            r = int(sel.token_row[b, i]); c = int(sel.token_col[b, i])
            h = int(sel.token_height[b, i]); w = int(sel.token_width[b, i])
            covered[r:r+h, c:c+w] += 1
        assert torch.all(covered == 1)


def test_selection_low_rho_merges_to_super_coarse():
    bsz, d = 1, 4
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28, n14 = _expected_base_counts(super_hw, coarse_hw, fine_hw)
    super_t = _make_tokens(bsz, *super_hw, d, 10)
    coarse_t = _make_tokens(bsz, *coarse_hw, d, 11)
    fine_t = _make_tokens(bsz, *fine_hw, d, 12)

    # rho small => target near n56
    sel = select_multiscale_quadtree(
        fine_tokens=fine_t, coarse_tokens=coarse_t, super_tokens=super_t,
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        rho=0.25, base_num_tokens=n28,
        merge_scores_56=torch.linspace(0, 1, n56).unsqueeze(0),
        split_scores_28=torch.zeros(bsz, n28),
    )
    assert sel.tokens.shape[0] == bsz
    assert sel.tokens.shape[1] <= n28
    assert sel.tokens.shape[1] >= n56
    assert torch.all((sel.area_k == 4) | (sel.area_k == 16))
    assert sel.selected_mask_summary["num_splits"] == 0
    # budget compliance: token count should match target from rho
    target = max(n56, min(n14, int(round(0.25 * n28))))
    # implementation may quantize by 3-token steps; must be <= n28 and close
    assert sel.tokens.shape[1] <= n28
    assert abs(sel.tokens.shape[1] - target) <= 3

    covered = torch.zeros(fine_hw, dtype=torch.int32)
    for i in range(sel.area_k.shape[1]):
        r = int(sel.token_row[0, i]); c = int(sel.token_col[0, i])
        h = int(sel.token_height[0, i]); w = int(sel.token_width[0, i])
        covered[r:r+h, c:c+w] += 1
    assert torch.all(covered == 1)


def test_selection_high_rho_splits_to_fine():
    # Full-fine case on this grid: n28=16, n14=64, feasible lattice N=n28+3*k.
    # k=16 (split every coarse region) => target=64. rho=4.0 gives requested=64 exactly.
    bsz, d = 1, 4
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28, n14 = _expected_base_counts(super_hw, coarse_hw, fine_hw)
    super_t = _make_tokens(bsz, *super_hw, d, 20)
    coarse_t = _make_tokens(bsz, *coarse_hw, d, 21)
    fine_t = _make_tokens(bsz, *fine_hw, d, 22)

    sel = select_multiscale_quadtree(
        fine_tokens=fine_t, coarse_tokens=coarse_t, super_tokens=super_t,
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        rho=4.0, base_num_tokens=n28,  # exact full-fine request (64 tokens)
        merge_scores_56=torch.zeros(bsz, n56),
        split_scores_28=torch.linspace(0, 1, n28).unsqueeze(0),
    )
    assert sel.tokens.shape[1] == n14
    assert torch.all(sel.area_k == 1)
    assert torch.all(sel.token_patch_size == 14)
    assert sel.selected_mask_summary["num_merges"] == 0
    assert sel.selected_mask_summary["num_splits"] == n28
    assert sel.selected_mask_summary["requested_tokens"] == n14
    assert sel.selected_mask_summary["achieved_tokens"] == n14
    assert sel.selected_mask_summary["budget_feasible"] is True

    covered = torch.zeros(fine_hw, dtype=torch.int32)
    for i in range(sel.area_k.shape[1]):
        r = int(sel.token_row[0, i]); c = int(sel.token_col[0, i])
        h = int(sel.token_height[0, i]); w = int(sel.token_width[0, i])
        covered[r:r+h, c:c+w] += 1
    assert torch.all(covered == 1)


def test_selection_mid_rho_mixed_scales_no_overlap_and_metadata_consistent():
    bsz, d = 1, 6
    super_hw, coarse_hw, fine_hw = (2, 4), (4, 8), (8, 16)  # rectangular
    n56, n28, n14 = _expected_base_counts(super_hw, coarse_hw, fine_hw)
    super_t = _make_tokens(bsz, *super_hw, d, 30)
    coarse_t = _make_tokens(bsz, *coarse_hw, d, 31)
    fine_t = _make_tokens(bsz, *fine_hw, d, 32)

    # rho > 1 relative to base n28 (split some 28s to 14s)
    rho = 1.5
    sel = select_multiscale_quadtree(
        fine_tokens=fine_t, coarse_tokens=coarse_t, super_tokens=super_t,
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        rho=rho, base_num_tokens=n28,
        merge_scores_56=torch.rand(bsz, n56),
        split_scores_28=torch.linspace(-1, 1, n28).unsqueeze(0),
    )

    assert sel.tokens.shape[0] == 1 and sel.tokens.shape[2] == d
    assert sel.area_k.shape == (1, sel.tokens.shape[1])
    assert sel.token_patch_size.shape == sel.area_k.shape
    # metadata consistency
    for i in range(sel.tokens.shape[1]):
        area = int(sel.area_k[0, i])
        ps = int(sel.token_patch_size[0, i])
        h = int(sel.token_height[0, i]); w = int(sel.token_width[0, i])
        assert ps in (14, 28, 56)
        assert area in (1, 4, 16)
        assert {14: (1, 1, 1), 28: (4, 2, 2), 56: (16, 4, 4)}[ps] == (area, h, w)

    # exact-once coverage
    covered = torch.zeros(fine_hw, dtype=torch.int32)
    for i in range(sel.area_k.shape[1]):
        r = int(sel.token_row[0, i]); c = int(sel.token_col[0, i])
        h = int(sel.token_height[0, i]); w = int(sel.token_width[0, i])
        covered[r:r+h, c:c+w] += 1
    assert torch.all(covered == 1)
    # budget: should be > n28 and < n14
    assert n28 < sel.tokens.shape[1] < n14


def test_selection_deterministic_same_inputs_same_outputs():
    bsz, d = 2, 5
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28, n14 = _expected_base_counts(super_hw, coarse_hw, fine_hw)
    super_t = _make_tokens(bsz, *super_hw, d, 40)
    coarse_t = _make_tokens(bsz, *coarse_hw, d, 41)
    fine_t = _make_tokens(bsz, *fine_hw, d, 42)
    merge = torch.randn(bsz, n56)
    split = torch.randn(bsz, n28)

    kwargs = dict(
        fine_tokens=fine_t, coarse_tokens=coarse_t, super_tokens=super_t,
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        rho=0.7, base_num_tokens=n28, merge_scores_56=merge, split_scores_28=split,
    )
    a = select_multiscale_quadtree(**kwargs)
    b = select_multiscale_quadtree(**kwargs)
    assert torch.equal(a.tokens, b.tokens)
    assert torch.equal(a.area_k, b.area_k)
    assert torch.equal(a.token_patch_size, b.token_patch_size)
    assert torch.equal(a.token_row, b.token_row)
    assert torch.equal(a.token_col, b.token_col)


def test_selection_batch_handling_and_per_item_coverage():
    bsz, d = 3, 4
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28, n14 = _expected_base_counts(super_hw, coarse_hw, fine_hw)
    super_t = _make_tokens(bsz, *super_hw, d, 50)
    coarse_t = _make_tokens(bsz, *coarse_hw, d, 51)
    fine_t = _make_tokens(bsz, *fine_hw, d, 52)

    sel = select_multiscale_quadtree(
        fine_tokens=fine_t, coarse_tokens=coarse_t, super_tokens=super_t,
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        rho=0.6, base_num_tokens=n28,
        merge_scores_56=torch.randn(bsz, n56),
        split_scores_28=torch.randn(bsz, n28),
    )
    assert sel.tokens.shape[0] == bsz
    for b in range(bsz):
        covered = torch.zeros(fine_hw, dtype=torch.int32)
        for i in range(sel.area_k.shape[1]):
            r = int(sel.token_row[b, i]); c = int(sel.token_col[b, i])
            h = int(sel.token_height[b, i]); w = int(sel.token_width[b, i])
            covered[r:r+h, c:c+w] += 1
        assert torch.all(covered == 1), f"coverage broken for batch item {b}"


def test_budget_feasibility_reachable_and_unreachable_rho():
    # 1 tile equivalent grid: 8x8 super, 16x16 coarse, 32x32 fine => n56=64,n28=256,n14=1024
    bsz, d = 1, 4
    super_hw, coarse_hw, fine_hw = (8, 8), (16, 16), (32, 32)
    n56, n28, n14 = 64, 256, 1024
    super_t = _make_tokens(bsz, *super_hw, d, 100)
    coarse_t = _make_tokens(bsz, *coarse_hw, d, 101)
    fine_t = _make_tokens(bsz, *fine_hw, d, 102)

    def run(rho):
        return select_multiscale_quadtree(
            fine_tokens=fine_t, coarse_tokens=coarse_t, super_tokens=super_t,
            fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
            rho=rho, base_num_tokens=n28,
            merge_scores_56=torch.linspace(0, 1, n56).unsqueeze(0),
            split_scores_28=torch.linspace(0, 1, n28).unsqueeze(0),
        )

    # Reachable example: rho=0.25 => requested 64, feasible (64 is n56).
    s = run(0.25)
    assert s.selected_mask_summary["requested_tokens"] == 64
    assert s.selected_mask_summary["achieved_tokens"] == 64
    assert s.selected_mask_summary["budget_feasible"] is True
    assert s.tokens.shape[1] == 64

    # Unreachable example: rho=0.70 => requested round(179.2)=179, not on n28+3*k lattice.
    s = run(0.70)
    assert s.selected_mask_summary["requested_tokens"] == 179
    assert s.selected_mask_summary["budget_feasible"] is False
    # nearest feasible: k=round((179-256)/3)=round(-25.67)=-26 => 256-78=178
    assert s.selected_mask_summary["achieved_tokens"] == 178
    assert s.tokens.shape[1] == 178
    assert (s.selected_mask_summary["achieved_tokens"] - n28) % 3 == 0

    # Another unreachable: rho=0.50 => requested 128, nearest feasible 127 (k=-43)
    s = run(0.50)
    assert s.selected_mask_summary["requested_tokens"] == 128
    assert s.selected_mask_summary["budget_feasible"] is False
    assert s.selected_mask_summary["achieved_tokens"] == 127
    assert abs(s.selected_mask_summary["achieved_tokens"] - 128) <= 2

    # Boundary/min/max
    s_min = run(0.0)   # clamps to n56
    assert s_min.tokens.shape[1] == n56
    assert s_min.selected_mask_summary["achieved_tokens"] == n56
    s_max = run(10.0)  # clamps to n14
    assert s_max.tokens.shape[1] == n14
    assert s_max.selected_mask_summary["achieved_tokens"] == n14
    s_one = run(1.0)
    assert s_one.tokens.shape[1] == n28
    assert s_one.selected_mask_summary["budget_feasible"] is True

    # Intermediate reachable/unreachable sanity: every achieved count is on lattice.
    for rho in [0.35, 0.42, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5]:
        s = run(rho)
        achieved = s.selected_mask_summary["achieved_tokens"]
        assert n56 <= achieved <= n14
        assert (achieved - n28) % 3 == 0
        assert s.tokens.shape[1] == achieved
        # effective achieved rho
        eff = achieved / n28
        assert 0 < eff <= 4.0


def test_multiscale_split_vision_interface_and_metadata():
    # Existing interface-style smoke test with selection active.
    images = torch.randn(2, 2, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    tps = torch.zeros(2, 2, 2)
    model = MultiScaleSplitVision(cfg={"vision": {"embed_dim": 32, "base_num_tokens": 128}, "patchifier": {}})
    out = model(images, ego, tps, rho=0.5)
    tokens, area_k, aux = out
    assert tokens.ndim == 3
    assert tokens.shape[0] == 2
    assert tokens.shape[2] == 32
    assert area_k.shape == tokens.shape[:2]
    assert torch.isfinite(tokens).all()
    assert set(aux.keys()) >= {"t_patch_ms", "t_vit_ms", "effective_rho", "num_tokens"}
    assert 0.0 < aux["effective_rho"] <= 1.05
    # metadata present for spatial reconstruction
    for k in ["token_patch_size", "token_row", "token_col", "token_height", "token_width", "selection"]:
        assert k in aux
    assert aux["token_patch_size"].shape == area_k.shape
    # selection reports requested/achieved budget policy
    assert "requested_tokens" in aux["selection"]
    assert "achieved_tokens" in aux["selection"]
    assert "budget_feasible" in aux["selection"]

def test_hierarchy_parent_child_exclusion_and_alignment():
    bsz, d = 1, 4
    super_hw, coarse_hw, fine_hw = (2, 2), (4, 4), (8, 8)
    n56, n28, n14 = 4, 16, 64
    super_t = _make_tokens(bsz, *super_hw, d, 200)
    coarse_t = _make_tokens(bsz, *coarse_hw, d, 201)
    fine_t = _make_tokens(bsz, *fine_hw, d, 202)

    # Merge mode (rho<1): produces 56 and/or 28 only; merged 56 regions must not have 28/14 descendants.
    merge_scores = torch.tensor([[10.0, 9.0, -1.0, -2.0]])
    split_scores = torch.zeros((1, n28))
    sel = select_multiscale_quadtree(
        fine_tokens=fine_t, coarse_tokens=coarse_t, super_tokens=super_t,
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        rho=0.5, base_num_tokens=n28,
        merge_scores_56=merge_scores, split_scores_28=split_scores,
    )
    areas = sel.area_k[0].tolist(); rows = sel.token_row[0].tolist(); cols = sel.token_col[0].tolist()
    hs = sel.token_height[0].tolist(); ws = sel.token_width[0].tolist()
    covered = torch.zeros(fine_hw, dtype=torch.int32)
    for i in range(len(areas)):
        covered[rows[i]:rows[i]+hs[i], cols[i]:cols[i]+ws[i]] += 1
    assert torch.all(covered == 1)
    # top-2 merge scores are super idx 0 (row0,col0) and idx1 (row0,col1): they must be 56.
    for i in range(len(areas)):
        r,c,h,w,a = rows[i],cols[i],hs[i],ws[i],areas[i]
        in_super0 = (r >= 0 and r+h <= 4 and c >= 0 and c+w <= 4)
        in_super1 = (r >= 0 and r+h <= 4 and c >= 4 and c+w <= 8)
        if in_super0 or in_super1:
            assert a == 16 and h == 4 and w == 4
        if a == 16:
            assert rows[i] % 4 == 0 and cols[i] % 4 == 0 and h == 4 and w == 4
        elif a == 4:
            assert rows[i] % 2 == 0 and cols[i] % 2 == 0 and h == 2 and w == 2
        elif a == 1:
            assert h == 1 and w == 1

    # Split mode (rho>1): produces 28 and/or 14 only; split 28 regions must not also appear as 28.
    # rho=1.75, base_num_tokens=16 => requested=28, k=(28-16)/3=4 splits exactly.
    merge_scores2 = torch.zeros((1, n56))
    split_scores2 = torch.zeros((1, n28))
    for idx in [4, 5, 6, 7]:  # four coarse regions explicitly selected for splitting
        split_scores2[0, idx] = 10.0
    sel2 = select_multiscale_quadtree(
        fine_tokens=fine_t, coarse_tokens=coarse_t, super_tokens=super_t,
        fine_grid_hw=fine_hw, coarse_grid_hw=coarse_hw, super_grid_hw=super_hw,
        rho=1.75, base_num_tokens=n28,
        merge_scores_56=merge_scores2, split_scores_28=split_scores2,
    )
    areas2 = sel2.area_k[0].tolist(); rows2 = sel2.token_row[0].tolist(); cols2 = sel2.token_col[0].tolist()
    hs2 = sel2.token_height[0].tolist(); ws2 = sel2.token_width[0].tolist()
    covered2 = torch.zeros(fine_hw, dtype=torch.int32)
    for i in range(len(areas2)):
        covered2[rows2[i]:rows2[i]+hs2[i], cols2[i]:cols2[i]+ws2[i]] += 1
    assert torch.all(covered2 == 1)
    assert 16 not in areas2  # no merges in split mode
    # coarse regions 4..7 were highest scored; they should be split into 14s (area 1), not present as area 4.
    seen_28 = {(rows2[i], cols2[i]) for i in range(len(areas2)) if areas2[i] == 4}
    for idx in [4,5,6,7]:
        cr, cc = divmod(idx, 4)
        assert (cr*2, cc*2) not in seen_28


def test_pack_variable_length_tokens_packs_metadata_and_cu_seqlens():
    # Two samples with different token counts and deterministic metadata.
    t0 = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
    t1 = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3) + 100
    a0 = torch.tensor([16, 4], dtype=torch.long)
    a1 = torch.tensor([1, 1, 4, 16], dtype=torch.long)
    ps0 = torch.tensor([56, 28], dtype=torch.long)
    ps1 = torch.tensor([14, 14, 28, 56], dtype=torch.long)
    r0 = torch.tensor([0, 4], dtype=torch.long); c0 = torch.tensor([0, 2], dtype=torch.long)
    r1 = torch.tensor([0, 1, 2, 4], dtype=torch.long); c1 = torch.tensor([0, 1, 2, 4], dtype=torch.long)
    h0 = torch.tensor([4, 2], dtype=torch.long); w0 = torch.tensor([4, 2], dtype=torch.long)
    h1 = torch.tensor([1, 1, 2, 4], dtype=torch.long); w1 = torch.tensor([1, 1, 2, 4], dtype=torch.long)

    packed = pack_variable_length_tokens(
        token_list=[t0, t1], area_list=[a0, a1],
        token_patch_size_list=[ps0, ps1], token_row_list=[r0, r1], token_col_list=[c0, c1],
        token_height_list=[h0, h1], token_width_list=[w0, w1],
    )
    assert packed.tokens.shape == (6, 3)
    assert packed.area_k.shape == (6,)
    assert torch.equal(packed.tokens[:2], t0)
    assert torch.equal(packed.tokens[2:], t1)
    assert torch.equal(packed.area_k, torch.tensor([16, 4, 1, 1, 4, 16]))
    assert torch.equal(packed.token_patch_size, torch.tensor([56, 28, 14, 14, 28, 56]))
    assert torch.equal(packed.token_row, torch.tensor([0, 4, 0, 1, 2, 4]))
    assert torch.equal(packed.token_col, torch.tensor([0, 2, 0, 1, 2, 4]))
    assert torch.equal(packed.token_height, torch.tensor([4, 2, 1, 1, 2, 4]))
    assert torch.equal(packed.token_width, torch.tensor([4, 2, 1, 1, 2, 4]))
    assert torch.equal(packed.cu_seqlens, torch.tensor([0, 2, 6], dtype=torch.int32))
    assert packed.cu_seqlens.dtype == torch.int32
    assert packed.max_seqlen == 4
    assert packed.sample_lengths == (2, 4)


def test_pack_variable_length_tokens_invalid_inputs():
    t0 = torch.randn(2, 3)
    a0 = torch.ones((2,), dtype=torch.long)
    with pytest.raises(ValueError):
        pack_variable_length_tokens([], [])
    with pytest.raises(ValueError):
        pack_variable_length_tokens([t0], [a0, a0])
    with pytest.raises(ValueError):
        pack_variable_length_tokens([t0], [torch.ones((3,), dtype=torch.long)])  # length mismatch
    with pytest.raises(ValueError):
        pack_variable_length_tokens([torch.randn(2, 3, 1)], [a0])  # bad token ndim


def test_multiscale_split_vision_packed_mode_preserves_metadata_alignment():
    # Regression for observed bug: pack_variable_length=True must actually return packed outputs.
    images = torch.randn(2, 2, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    tps = torch.zeros(2, 2, 2)
    cfg = {"vision": {"embed_dim": 32, "base_num_tokens": 128}, "patchifier": {"pack_variable_length": True}}
    model = MultiScaleSplitVision(cfg=cfg)
    assert model.pack_varlen is True
    out = model(images, ego, tps, rho=0.5)
    tokens, area_k, aux = out
    # Packed output (must not fall back to stacked [B,N,D]).
    assert tokens.ndim == 2, f"expected packed [sum_N,D], got shape {tuple(tokens.shape)}"
    assert tokens.shape[1] == 32
    assert area_k.ndim == 1
    assert area_k.shape[0] == tokens.shape[0]
    for k in ["cu_seqlens", "max_seqlen", "sample_lengths"]:
        assert k in aux, f"missing packed boundary field: {k}"
    assert torch.equal(aux["cu_seqlens"], torch.tensor([0, tokens.shape[0] // 2, tokens.shape[0]], dtype=torch.int32))
    assert aux["cu_seqlens"].dtype == torch.int32
    assert aux["max_seqlen"] == tokens.shape[0] // 2
    assert aux["sample_lengths"] == [tokens.shape[0] // 2, tokens.shape[0] // 2]
    assert aux["num_tokens"] == tokens.shape[0]
    assert aux["num_tokens_per_sample"] == aux["sample_lengths"]
    # Metadata aligned to packed tokens
    for k in ["token_patch_size", "token_row", "token_col", "token_height", "token_width"]:
        assert k in aux
        assert aux[k].shape == (tokens.shape[0],)
    # Reconstruct per-sample coverage from packed metadata + cu_seqlens.
    cu = aux["cu_seqlens"].tolist()
    for bi in range(2):
        s, e = cu[bi], cu[bi + 1]
        rows = aux["token_row"][s:e].tolist(); cols = aux["token_col"][s:e].tolist()
        hs = aux["token_height"][s:e].tolist(); ws = aux["token_width"][s:e].tolist()
        H = max(r + h for r, h in zip(rows, hs))
        W = max(c + w for c, w in zip(cols, ws))
        covered = torch.zeros((H, W), dtype=torch.int32)
        for i in range(len(rows)):
            covered[rows[i]:rows[i]+hs[i], cols[i]:cols[i]+ws[i]] += 1
        assert torch.all(covered == 1)
    # effective_rho is mean per-sample
    expected_eff = (aux["sample_lengths"][0] + aux["sample_lengths"][1]) / 2 / 128
    assert abs(aux["effective_rho"] - expected_eff) < 1e-6


def test_multiscale_split_vision_stacked_mode_default_unchanged():
    images = torch.randn(2, 2, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    tps = torch.zeros(2, 2, 2)
    # Default pack_variable_length is False unless explicitly enabled.
    model = MultiScaleSplitVision(cfg={"vision": {"embed_dim": 32, "base_num_tokens": 128}, "patchifier": {}})
    out = model(images, ego, tps, rho=0.5)
    tokens, area_k, aux = out
    assert tokens.ndim == 3
    assert tokens.shape[0] == 2
    assert area_k.shape == tokens.shape[:2]
    assert "cu_seqlens" not in aux
    assert "max_seqlen" not in aux
    for k in ["token_patch_size", "token_row", "token_col", "token_height", "token_width"]:
        assert aux[k].shape == area_k.shape


def test_split_decision_head_accepts_bf16_input_keeps_fp32_params():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        try:
            # Capability probe only; test itself uses BF16 inputs (not converted to FP32).
            torch.nn.Linear(4, 4, dtype=torch.float32)(torch.zeros(1, 4, dtype=torch.bfloat16))
        except Exception as e:
            pytest.skip(f"BF16 compute not supported on CPU in this environment: {e}")

    torch.manual_seed(0)
    head = SplitDecisionHead(in_dim=32, head_dim=16, num_heads=4, num_layers=2, ff_mult=2).to(device)
    head.eval()
    assert all(p.dtype == torch.float32 for p in head.parameters())

    coarse_tokens = torch.randn(2, 8, 32, device=device, dtype=torch.bfloat16)
    v_ego = torch.tensor([10.0, 5.0], device=device, dtype=torch.float32)
    corridor_mask = torch.zeros(2, 8, device=device, dtype=torch.float32)

    # Verify the test actually exercises BF16 input + FP32 head parameters.
    assert coarse_tokens.dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in head.parameters())

    out = head(coarse_tokens, rho=0.7, v_ego=v_ego, corridor_mask=corridor_mask)

    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()
    assert ((out >= 0) & (out <= 1)).all()
    # Head parameters must remain FP32 after forward (no whole-head cast).
    assert all(p.dtype == torch.float32 for p in head.parameters())
