import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision  # noqa: E402
from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter  # noqa: E402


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
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.proj(x)


def _make_model(*, use_new: bool, adapter=None, mlp1=None, pack=False):
    cfg = {
        "vision": {"embed_dim": 8, "base_num_tokens": 256},
        "patchifier": {
            "use_pretrained_sparse_encoder": True,
            "pack_variable_length": pack,
            "use_patch28_mlp1_adapter": use_new,
            "patch28_mlp1_adapter_in_dim": 8,
            "patch28_mlp1_adapter_out_dim": 32,
        },
    }
    return MultiScaleSplitVision(
        cfg=cfg,
        embedder=FakeEmbedder(),
        vision_model=FakeVisionModel(),
        mlp1=mlp1,
        patch28_mlp1_adapter=adapter,
    )


def test_patch28_adapter_disabled_preserves_default_path():
    images = torch.randn(1, 1, 3, 448, 448)
    ego = torch.zeros(1, 2)
    tps = torch.zeros(1, 2, 2)
    m = _make_model(use_new=False, mlp1=FakeMLP1())
    out = m(images, ego, tps, rho=1.0)
    assert out.tokens.ndim == 3
    assert out.tokens.shape[-1] == 8
    assert "patch28_pre_mlp1_tokens" not in out.aux_timing
    assert "projected_tokens" not in out.aux_timing
    # New adapter path must not run. With pretrained sparse encoder enabled and
    # Patch-28 (non-14) tokens selected, dense pixel-shuffle/mlp1 projection is
    # correctly blocked by project_sparse_tokens_guarded() (pre-existing behavior).
    assert out.aux_timing.get("projection_mode") == "blocked_sparse_mixed_scale_no_dense_pixel_shuffle"


def test_patch28_adapter_enabled_projects_through_frozen_mlp1():
    images = torch.randn(1, 1, 3, 448, 448)
    ego = torch.zeros(1, 2)
    tps = torch.zeros(1, 2, 2)
    adapter = Patch28ToMLP1Adapter(in_dim=8, out_dim=32)
    mlp1 = FakeMLP1()
    for p in mlp1.parameters():
        p.requires_grad = False
    m = _make_model(use_new=True, adapter=adapter, mlp1=mlp1)
    out = m(images, ego, tps, rho=1.0)

    # 256 Patch-28 tokens at rho=1.0
    assert out.tokens.shape == (1, 256, 8)
    assert torch.all(out.aux_timing["token_patch_size"] == 28)
    pre = out.aux_timing["patch28_pre_mlp1_tokens"]
    proj = out.aux_timing["projected_tokens"]
    assert pre.shape == (1, 256, 32)
    assert proj.shape == (1, 256, 16)
    assert out.aux_timing["projection_mode"] == "patch28_learned_adapter_plus_frozen_mlp1"
    assert mlp1.calls == 1
    # CLS preserved separately
    assert out.aux_timing["cls_tokens"].shape == (1, 8)
    # Metadata canonicalized to row-major for dense-teacher spatial correspondence.
    rows = out.aux_timing["token_row"][0].tolist()
    cols = out.aux_timing["token_col"][0].tolist()
    expected_rows = [r * 2 for r in range(16) for c in range(16)]
    expected_cols = [c * 2 for r in range(16) for c in range(16)]
    assert rows == expected_rows
    assert cols == expected_cols
    assert torch.all(out.aux_timing["token_height"] == 2)
    assert torch.all(out.aux_timing["token_width"] == 2)

    # gradients flow to adapter only
    loss = proj.square().mean() + pre.square().mean() * 0.0
    loss.backward()
    assert any(p.grad is not None for p in adapter.parameters())
    assert all(p.grad is None for p in mlp1.parameters())


def test_patch28_adapter_rejects_non_rho1_mixed_scale():
    images = torch.randn(1, 1, 3, 448, 448)
    ego = torch.zeros(1, 2)
    tps = torch.zeros(1, 2, 2)
    m = _make_model(use_new=True, adapter=Patch28ToMLP1Adapter(8, 32), mlp1=FakeMLP1())
    with pytest.raises(ValueError, match="Patch-28 adapter requires"):
        m(images, ego, tps, rho=0.5)


def test_patch28_adapter_rejects_when_mlp1_missing():
    images = torch.randn(1, 1, 3, 448, 448)
    ego = torch.zeros(1, 2)
    tps = torch.zeros(1, 2, 2)
    m = _make_model(use_new=True, adapter=Patch28ToMLP1Adapter(8, 32), mlp1=None)
    with pytest.raises(RuntimeError, match="requires a pretrained mlp1"):
        m(images, ego, tps, rho=1.0)
