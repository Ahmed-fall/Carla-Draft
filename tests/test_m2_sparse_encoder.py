"""M2 sparse encoder correctness-first tests (CPU logic, torch-gated)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from drivesplit.vision.sparse_encoder import (  # noqa: E402
    build_sparse_positional_embeddings,
    can_use_dense_pixel_shuffle,
    project_sparse_tokens_guarded,
    run_internvit_encoder_persample,
)


class _DummyVisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, pixel_values=None, pixel_embeds=None, output_hidden_states=False, return_dict=True):
        assert pixel_values is None
        assert pixel_embeds is not None
        self.calls.append(pixel_embeds.detach().clone())
        # deterministic transform: scale by (1 + seq_len/100) to make leakage obvious
        scale = 1.0 + pixel_embeds.shape[1] / 100.0
        hs = pixel_embeds * scale
        return type("Out", (), {"last_hidden_state": hs, "hidden_states": (hs,)})()


def test_build_sparse_positional_embeddings_uses_scale_aware_pos_and_cls():
    # Two scales: 14 grid 2x2, 28 grid 1x1
    d = 4
    cls_pos = torch.arange(d, dtype=torch.float32).view(1, 1, d)
    pos14 = torch.zeros(1, 1 + 4, d)
    # encode grid index into pos so selection is verifiable
    for idx in range(4):
        pos14[0, 1 + idx] = torch.full((d,), float(10 + idx))
    pos28 = torch.zeros(1, 1 + 1, d)
    pos28[0, 1 + 0] = torch.full((d,), 100.0)

    patch_embeds = torch.zeros(1, 3, d)
    patch_embeds[0, 0] = 1.0  # 28 token at (0,0)
    patch_embeds[0, 1] = 2.0  # 14 token at fine (0,1)
    patch_embeds[0, 2] = 3.0  # 14 token at fine (1,0)
    patch_size = torch.tensor([[28, 14, 14]])
    row = torch.tensor([[0, 0, 1]])  # fine-grid coords
    col = torch.tensor([[0, 1, 0]])

    out = build_sparse_positional_embeddings(
        selected_patch_embeds=patch_embeds,
        selected_patch_size=patch_size,
        selected_row=row,
        selected_col=col,
        pos_embed_by_patch_size={14: pos14, 28: pos28},
        cls_pos_embed=cls_pos,
        grid_hw_by_patch_size={14: (2, 2), 28: (1, 1)},
    )
    assert out.shape == (1, 1 + 3, d)
    assert out.ndim == 3
    assert torch.allclose(out[0, 0], cls_pos[0, 0])  # CLS+pos
    assert torch.allclose(out[0, 1], torch.full((d,), 1.0) + 100.0)  # 28 pos
    assert torch.allclose(out[0, 2], torch.full((d,), 2.0) + 11.0)   # 14 idx (0,1)=1
    assert torch.allclose(out[0, 3], torch.full((d,), 3.0) + 12.0)   # 14 idx (1,0)=2

    # Unbatched [N,D] input should return [1+N,D].
    out2 = build_sparse_positional_embeddings(
        selected_patch_embeds=patch_embeds[0],
        selected_patch_size=patch_size[0],
        selected_row=row[0],
        selected_col=col[0],
        pos_embed_by_patch_size={14: pos14, 28: pos28},
        cls_pos_embed=cls_pos,
        grid_hw_by_patch_size={14: (2, 2), 28: (1, 1)},
    )
    assert out2.shape == (1 + 3, d)
    assert out2.ndim == 2
    assert torch.allclose(out2[0], cls_pos[0, 0])


def test_run_internvit_encoder_persample_no_cross_sample_leakage():
    model = _DummyVisionModel()
    emb1 = torch.ones(1, 3, 4)   # seq len 3
    emb2 = torch.ones(1, 5, 4) * 2  # seq len 5
    cls_out, spatial_out = run_internvit_encoder_persample(model, [emb1, emb2], select_layer=-1)
    assert len(model.calls) == 2
    # each call saw only its own sample
    assert model.calls[0].shape == (1, 3, 4)
    assert model.calls[1].shape == (1, 5, 4)
    assert torch.allclose(model.calls[0], emb1)
    assert torch.allclose(model.calls[1], emb2)
    # outputs correspond to per-sample scaling
    assert torch.allclose(spatial_out[0], emb1[:, 1:, :] * (1.0 + 3 / 100.0))
    assert torch.allclose(spatial_out[1], emb2[:, 1:, :] * (1.0 + 5 / 100.0))
    assert cls_out[0].shape == (1, 4)
    assert cls_out[1].shape == (1, 4)
    assert spatial_out[0].shape == (1, 2, 4)
    assert spatial_out[1].shape == (1, 4, 4)


def test_dense_pixel_shuffle_guard_and_projection():
    # full 2x2 14-grid row-major
    ps = torch.tensor([14, 14, 14, 14])
    row = torch.tensor([0, 0, 1, 1])
    col = torch.tensor([0, 1, 0, 1])
    assert can_use_dense_pixel_shuffle(token_patch_size=ps, token_row=row, token_col=col, grid_hw=(2, 2))

    # mixed-scale should be rejected
    ps2 = torch.tensor([56, 14, 14, 14, 14])
    row2 = torch.tensor([0, 0, 0, 1, 1])
    col2 = torch.tensor([0, 2, 3, 2, 3])
    assert not can_use_dense_pixel_shuffle(token_patch_size=ps2, token_row=row2, token_col=col2, grid_hw=(2, 2))

    spatial = torch.randn(1, 4, 8)
    # mock pixel_shuffle + mlp1
    def pixel_shuffle_fn(x):
        # x [B,H,W,C]
        b, h, w, c = x.shape
        return x.reshape(b, h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h // 2, w // 2, c * 4)

    mlp1 = nn.Linear(32, 16)
    proj, mode = project_sparse_tokens_guarded(
        spatial_tokens=spatial,
        area_k=torch.tensor([[1, 1, 1, 1]]),
        token_patch_size=ps.unsqueeze(0),
        token_row=row.unsqueeze(0),
        token_col=col.unsqueeze(0),
        token_height=torch.ones((1, 4), dtype=torch.long),
        token_width=torch.ones((1, 4), dtype=torch.long),
        grid_hw=(2, 2),
        pixel_shuffle_fn=pixel_shuffle_fn,
        mlp1=mlp1,
    )
    assert mode == "dense_pixel_shuffle_mlp1"
    assert proj.shape == (1, 1, 16)

    proj2, mode2 = project_sparse_tokens_guarded(
        spatial_tokens=spatial[:, :3, :],
        area_k=torch.tensor([[16, 1, 1]]),
        token_patch_size=ps2[:3].unsqueeze(0),
        token_row=row2[:3].unsqueeze(0),
        token_col=col2[:3].unsqueeze(0),
        token_height=torch.tensor([[2, 1, 1]]),
        token_width=torch.tensor([[2, 1, 1]]),
        grid_hw=(2, 2),
        pixel_shuffle_fn=pixel_shuffle_fn,
        mlp1=mlp1,
    )
    assert proj2 is None
    assert mode2 == "blocked_sparse_mixed_scale_no_dense_pixel_shuffle"
