"""M2 sparse encoder integration smoke tests (torch-gated)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision  # noqa: E402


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


def test_patchifier_default_behavior_unchanged_without_opt_in():
    images = torch.randn(2, 1, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    tps = torch.zeros(2, 2, 2)
    m = MultiScaleSplitVision(cfg={"vision": {"embed_dim": 8, "base_num_tokens": 32}, "patchifier": {}})
    out = m(images, ego, tps, rho=1.0)
    assert out.tokens.ndim == 3
    assert "encoder_fallback" not in out.aux_timing
    assert "cu_seqlens" not in out.aux_timing


def test_patchifier_opt_in_sparse_encoder_per_sample_no_leakage_and_metadata():
    images = torch.randn(2, 1, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    tps = torch.zeros(2, 2, 2)
    vm = FakeVisionModel()
    m = MultiScaleSplitVision(
        cfg={"vision": {"embed_dim": 8, "base_num_tokens": 32}, "patchifier": {"use_pretrained_sparse_encoder": True, "pack_variable_length": False}},
        embedder=FakeEmbedder(),
        vision_model=vm,
    )
    out = m(images, ego, tps, rho=1.0)
    assert out.tokens.ndim == 3
    assert out.tokens.shape[0] == 2
    assert out.area_k.shape == out.tokens.shape[:2]
    assert out.aux_timing["encoder_fallback"] == "per_sample_original_vision_model"
    assert out.aux_timing["flash_attention"] is False
    assert len(vm.calls) == 2  # per-sample isolation
    # metadata aligned
    for k in ["token_patch_size", "token_row", "token_col", "token_height", "token_width"]:
        assert out.aux_timing[k].shape == out.area_k.shape


def test_patchifier_opt_in_sparse_encoder_packed_mode():
    images = torch.randn(2, 1, 3, 224, 224)
    ego = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    tps = torch.zeros(2, 2, 2)
    vm = FakeVisionModel()
    m = MultiScaleSplitVision(
        cfg={"vision": {"embed_dim": 8, "base_num_tokens": 32}, "patchifier": {"use_pretrained_sparse_encoder": True, "pack_variable_length": True}},
        embedder=FakeEmbedder(),
        vision_model=vm,
    )
    out = m(images, ego, tps, rho=1.0)
    assert out.tokens.ndim == 2  # packed
    assert out.area_k.ndim == 1
    assert "cu_seqlens" in out.aux_timing
    assert "max_seqlen" in out.aux_timing
    assert len(vm.calls) == 2
