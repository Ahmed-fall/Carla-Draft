"""Task 1: mixed-scale projection tests (torch-gated)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from drivesplit.vision.sparse_encoder import (  # noqa: E402
    project_mixed_scale_tokens,
    project_sparse_tokens_guarded,
)


def _make_mlp1(in_dim=16, out_dim=8):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, out_dim))


def _pixel_shuffle_v2(x):
    scale = 0.5
    n, h, w, c = x.size()
    x2 = x.view(n, h, int(w * scale), int(c / scale))
    x2 = x2.permute(0, 2, 1, 3).contiguous()
    x2 = x2.view(n, int(w * scale), int(h * scale), int(c / (scale * scale)))
    x2 = x2.permute(0, 2, 1, 3).contiguous()
    return x2


def test_all14_row_major_exact_dense_path_preserved():
    B, H, W, D = 1, 4, 4, 4
    torch.manual_seed(1)
    spatial = torch.randn(B, H * W, D)
    row = torch.arange(H).repeat_interleave(W).unsqueeze(0)
    col = torch.arange(W).repeat(H).unsqueeze(0)
    ps = torch.full((B, H * W), 14)
    area = torch.ones((B, H * W), dtype=torch.long)
    th = torch.ones((B, H * W), dtype=torch.long)
    tw = torch.ones((B, H * W), dtype=torch.long)
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()

    grid = spatial.reshape(B, H, W, D)
    ref = mlp1(_pixel_shuffle_v2(grid).reshape(B, -1, D * 4))

    proj, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), mlp1=mlp1,
    )
    assert mode == "dense_pixel_shuffle_mlp1"
    assert proj.shape == ref.shape == (B, 4, 8)
    assert torch.isfinite(proj).all()
    assert torch.allclose(proj, ref, atol=0, rtol=0)

    proj2, mode2 = project_sparse_tokens_guarded(
        spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), pixel_shuffle_fn=_pixel_shuffle_v2, mlp1=mlp1,
    )
    assert mode2 == "dense_pixel_shuffle_mlp1"
    assert torch.allclose(proj2, ref, atol=0, rtol=0)


def test_mixed_14_and_28_projection_shape_and_exact_14_group():
    B, H, W, D = 1, 4, 4, 4
    torch.manual_seed(2)
    fine = torch.randn(B, H * W, D)
    tokens = []
    rows = []; cols = []; pss = []; ths = []; tws = []
    tok28 = torch.randn(B, D)
    tokens.append(tok28)
    rows.append(0); cols.append(0); pss.append(28); ths.append(2); tws.append(2)
    for r in range(H):
        for c in range(W):
            if r < 2 and c < 2:
                continue
            tokens.append(fine[0, r * W + c])
            rows.append(r); cols.append(c); pss.append(14); ths.append(1); tws.append(1)
    spatial = torch.stack(tokens, dim=0).unsqueeze(0)
    row = torch.tensor([rows]); col = torch.tensor([cols]); ps = torch.tensor([pss])
    area = torch.where(ps == 28, torch.tensor(4), torch.tensor(1))
    th = torch.tensor([ths]); tw = torch.tensor([tws])
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()

    proj, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), mlp1=mlp1,
    )
    assert proj.shape == (B, 4, 8)
    assert torch.isfinite(proj).all()
    assert mode == "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse"

    # Bottom-right group is all 14px and must be exact.
    parts = [fine[0, 2 * W + 2], fine[0, 2 * W + 3], fine[0, 3 * W + 2], fine[0, 3 * W + 3]]
    ref_group = mlp1(torch.cat(parts, dim=-1).unsqueeze(0))
    assert torch.allclose(proj[0, 3], ref_group[0], atol=1e-6, rtol=1e-6)


def test_mixed_scale_batch_gt1():
    B, H, W, D = 2, 4, 4, 4
    torch.manual_seed(3)
    t0 = torch.randn(H * W, D)
    tokens_list = [t0]
    row_list = [torch.arange(H).repeat_interleave(W)]
    col_list = [torch.arange(W).repeat(H)]
    ps_list = [torch.full((H * W,), 14)]
    th_list = [torch.ones(H * W, dtype=torch.long)]
    tw_list = [torch.ones(H * W, dtype=torch.long)]

    t1_tokens = [torch.randn(D)]
    t1_rows = [0]; t1_cols = [0]; t1_ps = [28]; t1_th = [2]; t1_tw = [2]
    for r in range(H):
        for c in range(W):
            if r < 2 and c < 2:
                continue
            t1_tokens.append(torch.randn(D))
            t1_rows.append(r); t1_cols.append(c); t1_ps.append(14); t1_th.append(1); t1_tw.append(1)
    tokens_list.append(torch.stack(t1_tokens))
    row_list.append(torch.tensor(t1_rows)); col_list.append(torch.tensor(t1_cols))
    ps_list.append(torch.tensor(t1_ps)); th_list.append(torch.tensor(t1_th)); tw_list.append(torch.tensor(t1_tw))

    spatial = torch.stack(tokens_list, dim=0)
    row = torch.stack(row_list, dim=0); col = torch.stack(col_list, dim=0)
    ps = torch.stack(ps_list, dim=0); th = torch.stack(th_list, dim=0); tw = torch.stack(tw_list, dim=0)
    area = torch.where(ps == 28, torch.tensor(4), torch.tensor(1))
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()

    proj, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), mlp1=mlp1,
    )
    assert proj.shape == (2, 4, 8)
    assert torch.isfinite(proj).all()
    assert mode == "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse"


def test_mixed_14_28_56_projection_shape_coverage_and_exact_14_groups():
    # 8x8 fine grid -> 4x4 post-shuffle groups.
    # One 56 token covers top-left 4x4 fine area (covers 4 post-shuffle groups).
    # One 28 token covers a 2x2 fine area at (0,4). Remaining covered by 14s.
    B, H, W, D = 1, 8, 8, 4
    torch.manual_seed(4)
    fine = torch.randn(B, H * W, D)

    covered = [[False] * W for _ in range(H)]
    tokens = []; rows = []; cols = []; pss = []; ths = []; tws = []

    def add(psize, r0, c0, feat):
        step = psize // 14
        tokens.append(feat); rows.append(r0); cols.append(c0); pss.append(psize); ths.append(step); tws.append(step)
        for rr in range(r0, r0 + step):
            for cc in range(c0, c0 + step):
                assert not covered[rr][cc]
                covered[rr][cc] = True

    add(56, 0, 0, torch.randn(D))
    add(28, 0, 4, torch.randn(D))
    for r in range(H):
        for c in range(W):
            if not covered[r][c]:
                add(14, r, c, fine[0, r * W + c])

    assert all(all(row) for row in covered)
    spatial = torch.stack(tokens, dim=0).unsqueeze(0)
    row = torch.tensor([rows]); col = torch.tensor([cols]); ps = torch.tensor([pss])
    th = torch.tensor([ths]); tw = torch.tensor([tws])
    area = (th * tw).to(torch.long)
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()

    proj, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), mlp1=mlp1,
    )
    assert proj.shape == (B, (H // 2) * (W // 2), 8)
    assert torch.isfinite(proj).all()
    assert mode == "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse"

    # Bottom-right output group (oh=3,ow=3) covers fine cells (6,6),(6,7),(7,6),(7,7), all 14px -> exact.
    parts = [fine[0, 6 * W + 6], fine[0, 6 * W + 7], fine[0, 7 * W + 6], fine[0, 7 * W + 7]]
    ref_group = mlp1(torch.cat(parts, dim=-1).unsqueeze(0))
    out_idx = 3 * (W // 2) + 3
    assert torch.allclose(proj[0, out_idx], ref_group[0], atol=1e-6, rtol=1e-6)


def test_guard_still_blocks_mixed_scale():
    B, H, W, D = 1, 4, 4, 4
    spatial = torch.randn(B, 13, D)
    row = torch.zeros((B, 13), dtype=torch.long)
    col = torch.zeros((B, 13), dtype=torch.long)
    ps = torch.full((B, 13), 14, dtype=torch.long); ps[0, 0] = 28
    area = torch.ones((B, 13), dtype=torch.long)
    th = torch.ones((B, 13), dtype=torch.long); th[0, 0] = 2
    tw = torch.ones((B, 13), dtype=torch.long); tw[0, 0] = 2
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()
    proj, mode = project_sparse_tokens_guarded(
        spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), pixel_shuffle_fn=_pixel_shuffle_v2, mlp1=mlp1,
    )
    assert proj is None
    assert mode == "blocked_sparse_mixed_scale_no_dense_pixel_shuffle"
