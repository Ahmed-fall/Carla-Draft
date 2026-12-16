"""Focused M2 sparse-encoder completion tests (torch-gated).

Covers confirmed sparse-encoder/projection contracts without modifying protected tests.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from drivesplit.vision.sparse_encoder import (  # noqa: E402
    build_sparse_positional_embeddings,
    can_use_dense_pixel_shuffle,
    project_dense_tokens,
    project_mixed_scale_tokens,
    project_sparse_tokens_guarded,
    run_internvit_encoder_persample,
)
from drivesplit.vision.sparse_projection_adapter import SparseProjectionAdapter  # noqa: E402


def _make_mlp1(in_dim: int = 16, out_dim: int = 8) -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, out_dim))


class _RecordingVisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, pixel_values=None, pixel_embeds=None, output_hidden_states=False, return_dict=True):
        assert pixel_values is None
        self.calls.append(tuple(pixel_embeds.shape))
        hs = pixel_embeds + 0.5
        return type("Out", (), {"last_hidden_state": hs, "hidden_states": (hs,)})()


def _pixel_shuffle_v2(x):
    scale = 0.5
    n, h, w, c = x.size()
    x2 = x.view(n, h, int(w * scale), int(c / scale))
    x2 = x2.permute(0, 2, 1, 3).contiguous()
    x2 = x2.view(n, int(w * scale), int(h * scale), int(c / (scale * scale)))
    x2 = x2.permute(0, 2, 1, 3).contiguous()
    return x2


def test_shape_validation_for_sparse_embeddings_and_projection():
    d = 4
    cls_pos = torch.zeros(1, 1, d)
    pos14 = torch.zeros(1, 1 + 4, d)
    patch_embeds = torch.zeros(1, 4, d)
    patch_size = torch.full((1, 4), 14, dtype=torch.long)
    row = torch.tensor([[0, 0, 1, 1]])
    col = torch.tensor([[0, 1, 0, 1]])

    # Mismatched metadata shape.
    with pytest.raises(ValueError, match="selected_row must have shape"):
        build_sparse_positional_embeddings(
            selected_patch_embeds=patch_embeds,
            selected_patch_size=patch_size,
            selected_row=row[:, :-1],
            selected_col=col,
            pos_embed_by_patch_size={14: pos14},
            cls_pos_embed=cls_pos,
            grid_hw_by_patch_size={14: (2, 2)},
        )

    # Bad cls_pos batch dim.
    with pytest.raises(ValueError, match="cls_pos_embed batch dim"):
        build_sparse_positional_embeddings(
            selected_patch_embeds=torch.zeros(2, 4, d),
            selected_patch_size=torch.full((2, 4), 14, dtype=torch.long),
            selected_row=torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]]),
            selected_col=torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1]]),
            pos_embed_by_patch_size={14: pos14},
            cls_pos_embed=torch.zeros(3, 1, d),
            grid_hw_by_patch_size={14: (2, 2)},
        )

    # Per-scale pos embed batch dim B is accepted (per-sample positional embeddings).
    out_batched_pos = build_sparse_positional_embeddings(
        selected_patch_embeds=torch.zeros(2, 4, d),
        selected_patch_size=torch.full((2, 4), 14, dtype=torch.long),
        selected_row=torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]]),
        selected_col=torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1]]),
        pos_embed_by_patch_size={14: torch.zeros(2, 5, d)},
        cls_pos_embed=torch.zeros(1, 1, d),
        grid_hw_by_patch_size={14: (2, 2)},
    )
    assert out_batched_pos.shape == (2, 5, d)

    # Bad per-scale pos embed batch dim (incompatible with B=2).
    with pytest.raises(ValueError, match="pos_embed for patch_size=14 batch dim"):
        build_sparse_positional_embeddings(
            selected_patch_embeds=torch.zeros(2, 4, d),
            selected_patch_size=torch.full((2, 4), 14, dtype=torch.long),
            selected_row=torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]]),
            selected_col=torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1]]),
            pos_embed_by_patch_size={14: torch.zeros(3, 5, d)},
            cls_pos_embed=torch.zeros(1, 1, d),
            grid_hw_by_patch_size={14: (2, 2)},
        )

    # Dense projection token count must match grid.
    mlp1 = nn.Linear(16, 8)
    with pytest.raises(ValueError, match="token count"):
        project_dense_tokens(spatial_tokens=torch.randn(1, 3, 4), grid_hw=(2, 2), pixel_shuffle_fn=_pixel_shuffle_v2, mlp1=mlp1)

    # Mixed projection metadata shape must match tokens.
    with pytest.raises(ValueError, match="token_patch_size must have shape"):
        project_mixed_scale_tokens(
            spatial_tokens=torch.randn(1, 4, 4),
            area_k=torch.ones((1, 4), dtype=torch.long),
            token_patch_size=torch.full((1, 3), 14, dtype=torch.long),
            token_row=torch.tensor([[0, 0, 1, 1]]),
            token_col=torch.tensor([[0, 1, 0, 1]]),
            token_height=torch.ones((1, 4), dtype=torch.long),
            token_width=torch.ones((1, 4), dtype=torch.long),
            grid_hw=(2, 2),
            mlp1=_make_mlp1(in_dim=16, out_dim=8),
        )


def test_sparse_projection_adapter_1024_to_896_and_empty_batch():
    adapter = SparseProjectionAdapter(in_dim=1024, out_dim=896)
    x = torch.randn(2, 7, 1024, requires_grad=True)
    y = adapter(x)
    assert y.shape == (2, 7, 896)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert x.grad is not None
    assert any(p.grad is not None for p in adapter.parameters())

    empty = adapter(torch.empty(3, 0, 1024))
    assert empty.shape == (3, 0, 896)
    assert empty.numel() == 0


def test_patch14_and_patch28_positional_embedding_paths_and_empty_tokens():
    d = 4
    cls_tok = torch.full((1, 1, d), 2.0)
    cls_pos = torch.full((1, 1, d), 0.5)
    pos14 = torch.zeros(1, 1 + 4, d)
    pos28 = torch.zeros(1, 1 + 1, d)
    for idx in range(4):
        pos14[0, 1 + idx] = torch.full((d,), float(idx))
    pos28[0, 1 + 0] = torch.full((d,), 10.0)

    patch_embeds = torch.tensor([[[1.0, 1.0, 1.0, 1.0], [3.0, 3.0, 3.0, 3.0]]])
    patch_size = torch.tensor([[28, 14]])
    row = torch.tensor([[0, 0]])
    col = torch.tensor([[0, 1]])
    out = build_sparse_positional_embeddings(
        selected_patch_embeds=patch_embeds,
        selected_patch_size=patch_size,
        selected_row=row,
        selected_col=col,
        pos_embed_by_patch_size={14: pos14, 28: pos28},
        cls_pos_embed=cls_pos,
        grid_hw_by_patch_size={14: (2, 2), 28: (1, 1)},
        cls_token_embed=cls_tok,
    )
    assert out.shape == (1, 3, d)
    assert torch.allclose(out[0, 0], torch.full((d,), 2.5))  # class + pos
    assert torch.allclose(out[0, 1], torch.full((d,), 11.0))  # 28 patch + 28 pos
    assert torch.allclose(out[0, 2], torch.full((d,), 4.0))   # 14 patch + pos idx 1

    # Empty token set is valid: CLS only.
    out_empty = build_sparse_positional_embeddings(
        selected_patch_embeds=torch.empty(1, 0, d),
        selected_patch_size=torch.empty(1, 0, dtype=torch.long),
        selected_row=torch.empty(1, 0, dtype=torch.long),
        selected_col=torch.empty(1, 0, dtype=torch.long),
        pos_embed_by_patch_size={14: pos14, 28: pos28},
        cls_pos_embed=cls_pos,
        grid_hw_by_patch_size={14: (2, 2), 28: (1, 1)},
        cls_token_embed=cls_tok,
    )
    assert out_empty.shape == (1, 1, d)
    assert torch.allclose(out_empty[0, 0], torch.full((d,), 2.5))


def test_variable_sequence_lengths_no_cross_sample_leakage():
    model = _RecordingVisionModel()
    emb1 = torch.ones(1, 2, 4)
    emb2 = torch.ones(1, 4, 4) * 2
    cls_out, spatial_out = run_internvit_encoder_persample(model, [emb1, emb2], select_layer=-1)
    assert model.calls == [(1, 2, 4), (1, 4, 4)]
    assert [t.shape for t in spatial_out] == [(1, 1, 4), (1, 3, 4)]
    assert [t.shape for t in cls_out] == [(1, 4), (1, 4)]
    assert torch.allclose(spatial_out[0], emb1[:, 1:, :] + 0.5)
    assert torch.allclose(spatial_out[1], emb2[:, 1:, :] + 0.5)
    assert torch.all(torch.isfinite(torch.cat([s.reshape(-1) for s in spatial_out])))


def test_mixed_14_28_projection_batch_and_dense_equivalence_for_14_groups():
    torch.manual_seed(0)
    B, H, W, D = 2, 4, 4, 4
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()

    def make_sample(offset: int):
        g = torch.Generator().manual_seed(100 + offset)
        fine = torch.randn(H * W, D, generator=g)
        tokens, rows, cols, pss, ths, tws, areas = [], [], [], [], [], [], []
        tok28 = torch.randn(D, generator=g)
        tokens.append(tok28); rows.append(0); cols.append(0); pss.append(28); ths.append(2); tws.append(2); areas.append(4)
        for r in range(H):
            for c in range(W):
                if r < 2 and c < 2:
                    continue
                tokens.append(fine[r * W + c]); rows.append(r); cols.append(c); pss.append(14); ths.append(1); tws.append(1); areas.append(1)
        return (torch.stack(tokens), torch.tensor(rows), torch.tensor(cols), torch.tensor(pss), torch.tensor(ths), torch.tensor(tws), torch.tensor(areas), fine)

    s0 = make_sample(0)
    s1 = make_sample(1)
    spatial = torch.stack([s0[0], s1[0]])
    row = torch.stack([s0[1], s1[1]]); col = torch.stack([s0[2], s1[2]])
    ps = torch.stack([s0[3], s1[3]]); th = torch.stack([s0[4], s1[4]]); tw = torch.stack([s0[5], s1[5]]); area = torch.stack([s0[6], s1[6]])

    proj, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial,
        area_k=area,
        token_patch_size=ps,
        token_row=row,
        token_col=col,
        token_height=th,
        token_width=tw,
        grid_hw=(H, W),
        mlp1=mlp1,
        patch28_adapter=None,
    )
    assert proj.shape == (2, 4, 8)
    assert mode == "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse"
    assert torch.isfinite(proj).all()

    # Bottom-right group is pure 14px in both samples: exact equivalence to dense reference.
    for bi, s in enumerate([s0, s1]):
        fine = s[7]
        expected = torch.cat([fine[2 * W + 2], fine[2 * W + 3], fine[3 * W + 2], fine[3 * W + 3]], dim=-1)
        ref = mlp1(expected.unsqueeze(0))[0]
        assert torch.allclose(proj[bi, 3], ref, atol=1e-6, rtol=1e-5)


def test_patch56_rejected_in_mixed_adapter_path_and_guard_blocks_unsupported_dense_path():
    B, H, W, D = 1, 8, 8, 4
    fine = torch.randn(B, H * W, D)
    tokens = [torch.randn(D)]  # 56
    rows, cols, pss, ths, tws, areas = [0], [0], [56], [4], [4], [16]
    for r in range(H):
        for c in range(W):
            if r < 4 and c < 4:
                continue
            tokens.append(fine[0, r * W + c]); rows.append(r); cols.append(c); pss.append(14); ths.append(1); tws.append(1); areas.append(1)
    spatial = torch.stack(tokens).unsqueeze(0)
    row = torch.tensor([rows]); col = torch.tensor([cols]); ps = torch.tensor([pss])
    th = torch.tensor([ths]); tw = torch.tensor([tws]); area = torch.tensor([areas])
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()

    # New mixed 14+28 adapter path explicitly rejects 56.
    with pytest.raises(ValueError, match="56px token is unsupported"):
        project_mixed_scale_tokens(
            spatial_tokens=spatial,
            area_k=area,
            token_patch_size=ps,
            token_row=row,
            token_col=col,
            token_height=th,
            token_width=tw,
            grid_hw=(H, W),
            mlp1=mlp1,
            patch28_adapter=nn.Linear(D, D * 4),
        )

    # Guarded dense projection refuses mixed-scale (including 56) as non-dense.
    proj, mode = project_sparse_tokens_guarded(
        spatial_tokens=spatial,
        area_k=area,
        token_patch_size=ps,
        token_row=row,
        token_col=col,
        token_height=th,
        token_width=tw,
        grid_hw=(H, W),
        pixel_shuffle_fn=_pixel_shuffle_v2,
        mlp1=mlp1,
    )
    assert proj is None
    assert mode == "blocked_sparse_mixed_scale_no_dense_pixel_shuffle"


def test_dense_projection_matches_reference_for_batched_full_14_grid():
    torch.manual_seed(0)
    B, H, W, D = 2, 4, 4, 4
    spatial = torch.randn(B, H * W, D)
    row = torch.arange(H).repeat_interleave(W).unsqueeze(0).expand(B, -1).contiguous()
    col = torch.arange(W).repeat(H).unsqueeze(0).expand(B, -1).contiguous()
    ps = torch.full((B, H * W), 14, dtype=torch.long)
    area = torch.ones((B, H * W), dtype=torch.long)
    th = torch.ones((B, H * W), dtype=torch.long)
    tw = torch.ones((B, H * W), dtype=torch.long)
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()

    ref = mlp1(_pixel_shuffle_v2(spatial.reshape(B, H, W, D)).reshape(B, -1, D * 4))
    proj, mode = project_sparse_tokens_guarded(
        spatial_tokens=spatial,
        area_k=area,
        token_patch_size=ps,
        token_row=row,
        token_col=col,
        token_height=th,
        token_width=tw,
        grid_hw=(H, W),
        pixel_shuffle_fn=_pixel_shuffle_v2,
        mlp1=mlp1,
    )
    assert mode == "dense_pixel_shuffle_mlp1"
    assert proj.shape == (2, 4, 8)
    assert torch.isfinite(proj).all()
    assert torch.allclose(proj, ref, atol=1e-6, rtol=1e-5)
