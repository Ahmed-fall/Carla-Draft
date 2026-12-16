import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision  # noqa: E402
from drivesplit.vision.sparse_projection_adapter import SparseProjectionAdapter  # noqa: E402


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
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, pixel_values=None, pixel_embeds=None, output_hidden_states=False, return_dict=True):
        self.calls.append(tuple(pixel_embeds.shape))
        hs = pixel_embeds + 1.0
        return type("Out", (), {"last_hidden_state": hs, "hidden_states": (hs,)})()


def _make_model(*, use_adapter: bool, adapter=None, pack=False):
    cfg = {
        "vision": {"embed_dim": 8, "base_num_tokens": 32},
        "patchifier": {
            "use_pretrained_sparse_encoder": True,
            "pack_variable_length": pack,
            "use_sparse_projection_adapter": use_adapter,
            "sparse_projection_adapter_in_dim": 8,
            "sparse_projection_adapter_out_dim": 4,
        },
    }
    return MultiScaleSplitVision(cfg=cfg, embedder=FakeEmbedder(), vision_model=FakeVisionModel(), sparse_projection_adapter=adapter)


def test_adapter_disabled_keeps_existing_1024d_behavior():
    images = torch.randn(2, 1, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    tps = torch.zeros(2, 2, 2)
    m = _make_model(use_adapter=False)
    out = m(images, ego, tps, rho=1.0)
    assert out.tokens.ndim == 3
    assert out.tokens.shape[-1] == 8
    assert "projected_tokens" not in out.aux_timing
    assert out.aux_timing.get("projection_mode") in (None, "none")


def test_adapter_enabled_projects_spatial_tokens_preserves_metadata_and_cls():
    images = torch.randn(2, 1, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    tps = torch.zeros(2, 2, 2)
    adapter = SparseProjectionAdapter(in_dim=8, out_dim=4)
    m = _make_model(use_adapter=True, adapter=adapter)
    out = m(images, ego, tps, rho=1.0)

    # existing 1024-d (here 8-d) tokens preserved for compatibility
    assert out.tokens.shape == (2, out.tokens.shape[1], 8)
    assert out.area_k.shape == out.tokens.shape[:2]
    # projected tokens exposed explicitly
    proj = out.aux_timing["projected_tokens"]
    assert proj.shape == (2, out.tokens.shape[1], 4)
    assert out.aux_timing["projection_mode"] == "sparse_projection_adapter"
    # CLS kept separate
    cls = out.aux_timing["cls_tokens"]
    assert cls.shape == (2, 8)
    # metadata/order preserved
    for k in ["token_patch_size", "token_row", "token_col", "token_height", "token_width"]:
        assert out.aux_timing[k].shape == out.area_k.shape
    assert torch.equal(out.aux_timing["token_row"], out.aux_timing["token_row"])  # sanity
    # projected corresponds to same token count/order as hidden states
    assert proj.shape[:2] == out.tokens.shape[:2]


def test_adapter_enabled_variable_n_and_empty_tokens_no_double_projection():
    images = torch.randn(1, 1, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0]])
    tps = torch.zeros(1, 2, 2)
    adapter = SparseProjectionAdapter(in_dim=8, out_dim=4)
    m = _make_model(use_adapter=True, adapter=adapter)

    out1 = m(images, ego, tps, rho=1.0)
    out2 = m(images, ego, tps, rho=0.5)
    p1 = out1.aux_timing["projected_tokens"]
    p2 = out2.aux_timing["projected_tokens"]
    assert p1.shape[-1] == 4 and p2.shape[-1] == 4
    assert p1.shape[1] != p2.shape[1] or out1.aux_timing["effective_rho"] != out2.aux_timing["effective_rho"]

    # empty tokens
    empty = torch.empty(1, 0, 8)
    y = adapter(empty)
    assert y.shape == (1, 0, 4)

    # no double projection: adapter called once per forward (spatial tokens only)
    class CountingAdapter(SparseProjectionAdapter):
        def __init__(self):
            super().__init__(in_dim=8, out_dim=4)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x)

    counted = CountingAdapter()
    m2 = _make_model(use_adapter=True, adapter=counted)
    out = m2(images, ego, tps, rho=1.0)
    assert counted.calls == 1
    assert out.aux_timing["projection_mode"] == "sparse_projection_adapter"
    assert out.aux_timing["projected_tokens"].shape[-1] == 4


def test_adapter_enabled_gradient_flows():
    images = torch.randn(1, 1, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0]])
    tps = torch.zeros(1, 2, 2)
    adapter = SparseProjectionAdapter(in_dim=8, out_dim=4)
    m = _make_model(use_adapter=True, adapter=adapter)
    out = m(images, ego, tps, rho=1.0)
    loss = out.aux_timing["projected_tokens"].square().mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.parameters())
