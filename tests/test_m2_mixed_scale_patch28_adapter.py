import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision  # noqa: E402
from drivesplit.vision.sparse_encoder import project_mixed_scale_tokens  # noqa: E402
from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter  # noqa: E402


def _make_mlp1(in_dim=16, out_dim=8):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, out_dim))


class _RecordingMLP1(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x.detach().clone())
        return self.mlp(x)


class _RecordingAdapter(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x.detach().clone())
        return self.adapter(x)


def _pixel_shuffle_v2(x):
    # x: [B,H,W,C]
    scale = 0.5
    n, h, w, c = x.size()
    x = x.view(n, h, int(w * scale), int(c / scale))
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.view(n, int(w * scale), int(h * scale), int(c / (scale * scale)))
    x = x.permute(0, 2, 1, 3).contiguous()
    return x


def _make_full_14_layout(B, H, W, D):
    fine = torch.randn(B, H * W, D)
    area = torch.ones(B, H * W, dtype=torch.long)
    ps = torch.full((B, H * W), 14, dtype=torch.long)
    row = torch.arange(H).repeat_interleave(W).unsqueeze(0).expand(B, -1).contiguous()
    col = torch.arange(W).repeat(H).unsqueeze(0).expand(B, -1).contiguous()
    th = torch.ones(B, H * W, dtype=torch.long)
    tw = torch.ones(B, H * W, dtype=torch.long)
    return fine, area, ps, row, col, th, tw


def test_exact_14_groups_match_dense_reference_with_and_without_patch28_adapter():
    B, H, W, D = 1, 4, 4, 4
    fine, area, ps, row, col, th, tw = _make_full_14_layout(B, H, W, D)
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()
    rec = _RecordingMLP1(mlp1)
    adapter = Patch28ToMLP1Adapter(in_dim=D, out_dim=D * 4)

    proj, mode = project_mixed_scale_tokens(
        spatial_tokens=fine, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), mlp1=rec, patch28_adapter=adapter,
    )

    grid = fine.reshape(B, H, W, D)
    ref_pre = _pixel_shuffle_v2(grid).reshape(B, -1, D * 4)
    ref = mlp1(ref_pre)
    assert mode in ("mixed_scale_exact_14_groups_plus_mlp1", "dense_pixel_shuffle_mlp1")
    assert proj.shape == ref.shape == (B, 4, 8)
    assert len(rec.inputs) == 1
    assert torch.equal(rec.inputs[0], ref_pre)
    assert torch.allclose(proj, ref, atol=1e-6, rtol=1e-5)


def test_patch28_group_uses_learned_adapter_not_repeat_and_places_correctly():
    B, H, W, D = 1, 4, 4, 4
    fine = torch.randn(B, H * W, D)
    # One 28px token covers top-left 2x2 group (row=0,col=0), rest 14px.
    tokens = []
    rows = []; cols = []; pss = []; ths = []; tws = []; areas = []
    tok28 = torch.randn(D)
    tokens.append(tok28); rows.append(0); cols.append(0); pss.append(28); ths.append(2); tws.append(2); areas.append(4)
    for r in range(H):
        for c in range(W):
            if r < 2 and c < 2:
                continue
            tokens.append(fine[0, r * W + c]); rows.append(r); cols.append(c); pss.append(14); ths.append(1); tws.append(1); areas.append(1)
    spatial = torch.stack(tokens, dim=0).unsqueeze(0)
    row = torch.tensor([rows]); col = torch.tensor([cols]); ps = torch.tensor([pss])
    th = torch.tensor([ths]); tw = torch.tensor([tws]); area = torch.tensor([areas])
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()
    rec_mlp = _RecordingMLP1(mlp1)
    adapter = _RecordingAdapter(Patch28ToMLP1Adapter(in_dim=D, out_dim=D * 4).eval())

    proj, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), mlp1=rec_mlp, patch28_adapter=adapter,
    )

    assert proj.shape == (B, 4, 8)
    assert mode == "mixed_scale_exact14_plus_learned28_patch28adapter_plus_frozen_mlp1"
    # Adapter called once for the single 28 token.
    assert len(adapter.inputs) == 1
    assert adapter.inputs[0].shape == (1, 1, D)
    assert torch.equal(adapter.inputs[0][0, 0], tok28)

    # Top-left output group (oh=0,ow=0) is index 0 in row-major 2x2 output.
    assert len(rec_mlp.inputs) == 1
    actual_pre_28 = rec_mlp.inputs[0][0, 0]
    expected_pre_28 = adapter.adapter(tok28.unsqueeze(0).unsqueeze(0)).reshape(-1)
    assert torch.equal(actual_pre_28, expected_pre_28)

    # Ensure NOT repeat fallback.
    repeated = torch.cat([tok28, tok28, tok28, tok28], dim=-1)
    assert not torch.equal(actual_pre_28, repeated)

    # Bottom-right group is exact 14px (oh=1,ow=1 => index 3).
    expected_pre_14 = torch.cat([fine[0, 2 * W + 2], fine[0, 2 * W + 3], fine[0, 3 * W + 2], fine[0, 3 * W + 3]], dim=-1)
    assert torch.equal(rec_mlp.inputs[0][0, 3], expected_pre_14)
    assert torch.allclose(proj[0, 3], mlp1(expected_pre_14.unsqueeze(0))[0], atol=1e-6, rtol=1e-5)


def test_mixed_14_28_batch_gt1_same_layout():
    B, H, W, D = 2, 4, 4, 4
    torch.manual_seed(0)
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()
    adapter = Patch28ToMLP1Adapter(in_dim=D, out_dim=D * 4).eval()

    def build_sample(seed_offset):
        g = torch.Generator().manual_seed(100 + seed_offset)
        fine = torch.randn(H * W, D, generator=g)
        toks = []; rows = []; cols = []; pss = []; ths = []; tws = []; areas = []
        tok28 = torch.randn(D, generator=g)
        toks.append(tok28); rows.append(0); cols.append(0); pss.append(28); ths.append(2); tws.append(2); areas.append(4)
        for r in range(H):
            for c in range(W):
                if r < 2 and c < 2:
                    continue
                toks.append(fine[r * W + c]); rows.append(r); cols.append(c); pss.append(14); ths.append(1); tws.append(1); areas.append(1)
        return (torch.stack(toks), torch.tensor(rows), torch.tensor(cols), torch.tensor(pss), torch.tensor(ths), torch.tensor(tws), torch.tensor(areas), fine, tok28)

    s0 = build_sample(0)
    s1 = build_sample(1)
    spatial = torch.stack([s0[0], s1[0]])
    row = torch.stack([s0[1], s1[1]]); col = torch.stack([s0[2], s1[2]]); ps = torch.stack([s0[3], s1[3]])
    th = torch.stack([s0[4], s1[4]]); tw = torch.stack([s0[5], s1[5]]); area = torch.stack([s0[6], s1[6]])

    rec_mlp = _RecordingMLP1(mlp1)
    proj, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw,
        grid_hw=(H, W), mlp1=rec_mlp, patch28_adapter=adapter,
    )
    assert proj.shape == (2, 4, 8)
    assert torch.isfinite(proj).all()
    assert mode == "mixed_scale_exact14_plus_learned28_patch28adapter_plus_frozen_mlp1"
    assert len(rec_mlp.inputs) == 1
    assert rec_mlp.inputs[0].shape == (2, 4, D * 4)

    for bi, s in enumerate([s0, s1]):
        fine = s[7]
        expected_pre_14 = torch.cat([fine[2 * W + 2], fine[2 * W + 3], fine[3 * W + 2], fine[3 * W + 3]], dim=-1)
        assert torch.equal(rec_mlp.inputs[0][bi, 3], expected_pre_14)


def test_new_mode_rejects_56px():
    B, H, W, D = 1, 8, 8, 4
    fine = torch.randn(B, H * W, D)
    tokens = [torch.randn(D)]  # 56 token at 0,0
    rows = [0]; cols = [0]; pss = [56]; ths = [4]; tws = [4]; areas = [16]
    for r in range(H):
        for c in range(W):
            if r < 4 and c < 4:
                continue
            tokens.append(fine[0, r * W + c]); rows.append(r); cols.append(c); pss.append(14); ths.append(1); tws.append(1); areas.append(1)
    spatial = torch.stack(tokens).unsqueeze(0)
    row = torch.tensor([rows]); col = torch.tensor([cols]); ps = torch.tensor([pss])
    th = torch.tensor([ths]); tw = torch.tensor([tws]); area = torch.tensor([areas])
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()
    adapter = Patch28ToMLP1Adapter(in_dim=D, out_dim=D * 4).eval()

    with pytest.raises(ValueError, match="56px token is unsupported"):
        project_mixed_scale_tokens(
            spatial_tokens=spatial, area_k=area, token_patch_size=ps,
            token_row=row, token_col=col, token_height=th, token_width=tw,
            grid_hw=(H, W), mlp1=mlp1, patch28_adapter=adapter,
        )


def test_invalid_metadata_rejected():
    B, H, W, D = 1, 4, 4, 4
    fine, area, ps, row, col, th, tw = _make_full_14_layout(B, H, W, D)
    mlp1 = _make_mlp1(in_dim=D * 4, out_dim=8).eval()
    adapter = Patch28ToMLP1Adapter(in_dim=D, out_dim=D * 4).eval()

    bad_area = area.clone(); bad_area[0, 0] = 2
    with pytest.raises(ValueError, match="area_k"):
        project_mixed_scale_tokens(spatial_tokens=fine, area_k=bad_area, token_patch_size=ps,
            token_row=row, token_col=col, token_height=th, token_width=tw, grid_hw=(H, W), mlp1=mlp1, patch28_adapter=adapter)

    bad_row = row.clone(); bad_col_dup = col.clone()
    bad_row[0, 1] = 0; bad_col_dup[0, 1] = 0  # duplicate (0,0) at index 1 (same as index 0)
    with pytest.raises(ValueError, match="Duplicate token"):
        project_mixed_scale_tokens(spatial_tokens=fine, area_k=area, token_patch_size=ps,
            token_row=bad_row, token_col=bad_col_dup, token_height=th, token_width=tw, grid_hw=(H, W), mlp1=mlp1, patch28_adapter=adapter)

    bad_col = col.clone(); bad_col[0, 0] = 99
    with pytest.raises(ValueError):
        project_mixed_scale_tokens(spatial_tokens=fine, area_k=area, token_patch_size=ps,
            token_row=row, token_col=bad_col, token_height=th, token_width=tw, grid_hw=(H, W), mlp1=mlp1, patch28_adapter=adapter)

    # Misaligned 28 token (row not multiple of 2)
    tok28 = torch.randn(D)
    spatial = tok28.unsqueeze(0).unsqueeze(0)
    row_m = torch.tensor([[1]]); col_m = torch.tensor([[0]]); ps_m = torch.tensor([[28]])
    th_m = torch.tensor([[2]]); tw_m = torch.tensor([[2]]); area_m = torch.tensor([[4]])
    with pytest.raises(ValueError, match="not aligned"):
        project_mixed_scale_tokens(spatial_tokens=spatial, area_k=area_m, token_patch_size=ps_m,
            token_row=row_m, token_col=col_m, token_height=th_m, token_width=tw_m, grid_hw=(H, W), mlp1=mlp1, patch28_adapter=adapter)

    # Invalid patch size
    bad_ps = ps.clone(); bad_ps[0, 0] = 7
    with pytest.raises(ValueError, match="Unsupported token_patch_size"):
        project_mixed_scale_tokens(spatial_tokens=fine, area_k=area, token_patch_size=bad_ps,
            token_row=row, token_col=col, token_height=th, token_width=tw, grid_hw=(H, W), mlp1=mlp1, patch28_adapter=adapter)

    # Missing coverage (drop one token)
    with pytest.raises(ValueError, match="Incomplete token coverage"):
        project_mixed_scale_tokens(spatial_tokens=fine[:, 1:, :], area_k=area[:, 1:], token_patch_size=ps[:, 1:],
            token_row=row[:, 1:], token_col=col[:, 1:], token_height=th[:, 1:], token_width=tw[:, 1:], grid_hw=(H, W), mlp1=mlp1, patch28_adapter=adapter)


def test_legacy_mode_still_uses_uniform_expansion_for_28_without_adapter():
    # Regression: existing behavior/mode string preserved when patch28_adapter is not provided.
    B, H, W, D = 1, 4, 4, 4
    fine = torch.randn(B, H * W, D)
    tokens = [torch.randn(D)]; rows=[0]; cols=[0]; pss=[28]; ths=[2]; tws=[2]; areas=[4]
    for r in range(H):
        for c in range(W):
            if r < 2 and c < 2:
                continue
            tokens.append(fine[0, r*W+c]); rows.append(r); cols.append(c); pss.append(14); ths.append(1); tws.append(1); areas.append(1)
    spatial = torch.stack(tokens).unsqueeze(0)
    row = torch.tensor([rows]); col = torch.tensor([cols]); ps = torch.tensor([pss])
    th = torch.tensor([ths]); tw = torch.tensor([tws]); area = torch.tensor([areas])
    mlp1 = _make_mlp1(in_dim=D*4, out_dim=8).eval()
    proj, mode = project_mixed_scale_tokens(spatial_tokens=spatial, area_k=area, token_patch_size=ps,
        token_row=row, token_col=col, token_height=th, token_width=tw, grid_hw=(H,W), mlp1=mlp1)
    assert mode == "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse"
    assert proj.shape == (1, 4, 8)


# --- Integration via MultiScaleSplitVision (fake encoder, no real weights) ---

class FakeEmbOut:
    def __init__(self, patch_embeds, grid_hw):
        self.patch_embeds = patch_embeds
        self.grid_hw = grid_hw


class FakeEmbedder:
    source_patch_size = 14
    def __init__(self):
        self.source_embeddings = type("E", (), {})()
        self.source_embeddings.class_embedding = torch.zeros(1, 1, 8)
        self.source_embeddings.position_embedding = torch.zeros(1, 1 + 4096, 8)
        self.source_embeddings.patch_embedding = type("P", (), {"weight": torch.zeros(8, 3, 14, 14)})()
        self.source_embeddings._get_pos_embed = lambda pos, h, w: torch.zeros(1, h * w, pos.shape[-1])
    def _get_pos_embed(self, pos_embed, h, w):
        return torch.zeros(1, h * w, pos_embed.shape[-1])
    def forward_embeddings(self, x, patch_size=14):
        b = x.shape[0]
        gh = max(1, x.shape[-2] // patch_size)
        gw = max(1, x.shape[-1] // patch_size)
        n = gh * gw
        return FakeEmbOut(torch.zeros(b, n, 8), (gh, gw))


class FakeVisionModel(nn.Module):
    def forward(self, pixel_values=None, pixel_embeds=None, output_hidden_states=False, return_dict=True):
        hs = pixel_embeds + 1.0
        return type("Out", (), {"last_hidden_state": hs, "hidden_states": (hs,)})()


class FakeMLP1(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 16, bias=False)
    def forward(self, x):
        return self.proj(x)


def _make_m2(*, use_mixed=False, use_fixed=False, pack=False):
    cfg = {
        "vision": {"embed_dim": 8, "base_num_tokens": 256},
        "patchifier": {
            "use_pretrained_sparse_encoder": True,
            "pack_variable_length": pack,
            "use_patch28_mlp1_adapter": use_fixed,
            "use_patch28_mixed_scale_adapter": use_mixed,
            "patch28_mlp1_adapter_in_dim": 8,
            "patch28_mlp1_adapter_out_dim": 32,
        },
    }
    return MultiScaleSplitVision(cfg=cfg, embedder=FakeEmbedder(), vision_model=FakeVisionModel(), mlp1=FakeMLP1())


def test_default_config_does_not_activate_mixed_mode():
    m = _make_m2(use_mixed=False, use_fixed=False)
    assert m.use_patch28_mixed_scale_adapter is False


def test_mixed_mode_integration_mixed_14_28_path_and_aux():
    images = torch.randn(1, 1, 3, 448, 448)
    ego = torch.zeros(1, 2); tps = torch.zeros(1, 2, 2)
    m = _make_m2(use_mixed=True)
    # rho>1.0 splits some 28 tokens into 14 (mixed 14+28, no 56). rho<1.0 would merge to 56.
    out = m(images, ego, tps, rho=1.5)
    assert out.tokens.shape[-1] == 8  # main contract unchanged (hidden states)
    assert out.aux_timing["projection_mode"] == "mixed_scale_exact14_plus_learned28_patch28adapter_plus_frozen_mlp1"
    proj = out.aux_timing["projected_tokens"]
    assert proj.shape == (1, 256, 16)  # 16x16 output groups
    assert torch.isfinite(proj).all()
    assert out.aux_timing["mixed_projection_num_learned_28_groups"] > 0
    assert out.aux_timing["mixed_projection_num_exact_14_groups"] > 0
    assert out.aux_timing["mixed_projection_num_56_tokens_rejected_or_unsupported"] == 0


def test_mixed_mode_rejects_56_via_integration():
    images = torch.randn(1, 1, 3, 448, 448)
    ego = torch.zeros(1, 2); tps = torch.zeros(1, 2, 2)
    m = _make_m2(use_mixed=True)
    with pytest.raises(ValueError, match="56px token is unsupported"):
        m(images, ego, tps, rho=0.25)


def test_fixed_all28_path_still_works_unchanged():
    images = torch.randn(1, 1, 3, 448, 448)
    ego = torch.zeros(1, 2); tps = torch.zeros(1, 2, 2)
    m = _make_m2(use_mixed=False, use_fixed=True)
    out = m(images, ego, tps, rho=1.0)
    assert out.tokens.shape == (1, 256, 8)
    assert out.aux_timing["projection_mode"] == "patch28_learned_adapter_plus_frozen_mlp1"
    assert out.aux_timing["projected_tokens"].shape == (1, 256, 16)
    assert out.aux_timing["patch28_pre_mlp1_tokens"].shape == (1, 256, 32)
    rows = out.aux_timing["token_row"][0].tolist()
    cols = out.aux_timing["token_col"][0].tolist()
    assert rows == [r * 2 for r in range(16) for c in range(16)]
    assert cols == [c * 2 for r in range(16) for c in range(16)]


def test_both_patch28_flags_rejected():
    m = _make_m2(use_mixed=True, use_fixed=True)
    images = torch.randn(1, 1, 3, 448, 448)
    ego = torch.zeros(1, 2); tps = torch.zeros(1, 2, 2)
    with pytest.raises(RuntimeError, match="cannot both be enabled"):
        m(images, ego, tps, rho=1.0)
