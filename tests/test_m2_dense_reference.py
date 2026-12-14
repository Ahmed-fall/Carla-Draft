"""M2 Phase 1 tests: dense InternViT reference wrapper.

These tests validate the reference wrapper against the *original module
behavior* as implemented by InternVL2-1B source contracts:
- patch embedding + CLS + positional embedding reuse
- selected-layer ViT output reuse
- CLS removal + spatial reshape
- pixel shuffle semantics
- optional mlp1 projection
- single patch-embedding execution per forward pass

Real-pretrained InternVL2-1B equivalence validation is provided separately as a
Colab/GPU script (not part of normal lightweight pytest collection):
  scripts/validate_m2_dense_internvit_reference_colab.py
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from drivesplit.vision.dense_internvit_reference import (  # noqa: E402
    DenseInternViTReference,
    flatten_tiles,
    unflatten_tiles,
)


class CountingPatchEmbedding(nn.Module):
    """Wrap a patch embedding module to count forward calls."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.inner(x)

    @property
    def weight(self):
        return self.inner.weight


class TinyEmbeddings(nn.Module):
    """Minimal InternVisionEmbeddings-compatible module for deterministic tests."""

    def __init__(self, image_size: int = 8, patch_size: int = 2, hidden_size: int = 4):
        super().__init__()
        self.embed_dim = hidden_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.class_embedding = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.patch_embedding = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (image_size // patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = nn.Parameter(torch.randn(1, self.num_positions, hidden_size))

    def _get_pos_embed(self, pos_embed, H: int, W: int):
        target_dtype = pos_embed.dtype
        pos_embed = pos_embed.float().reshape(
            1, self.image_size // self.patch_size, self.image_size // self.patch_size, -1
        ).permute(0, 3, 1, 2)
        pos_embed = F.interpolate(pos_embed, size=(H, W), mode="bicubic", align_corners=False)
        pos_embed = pos_embed.reshape(1, -1, H * W).permute(0, 2, 1).to(target_dtype)
        return pos_embed

    def forward(self, pixel_values):
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values)
        batch_size, _, height, width = patch_embeds.shape
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        class_embeds = self.class_embedding.expand(batch_size, 1, -1).to(target_dtype)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        position_embedding = torch.cat(
            [
                self.position_embedding[:, :1, :],
                self._get_pos_embed(self.position_embedding[:, 1:, :], height, width),
            ],
            dim=1,
        )
        return embeddings + position_embedding.to(target_dtype)


class TinyEncoder(nn.Module):
    """Encoder that records calls and applies a deterministic linear transform."""

    def __init__(self, hidden_size: int = 4):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.linear.weight)
        self.calls = 0

    def forward(self, inputs_embeds, output_hidden_states=False, return_dict=True):
        self.calls += 1
        hidden = self.linear(inputs_embeds)
        hidden_states = (inputs_embeds, hidden)
        if not return_dict:
            return (hidden, hidden_states)
        return type("Out", (), {"last_hidden_state": hidden, "hidden_states": hidden_states})()


class TinyVisionModel(nn.Module):
    """InternVisionModel-compatible minimal model for wrapper contract tests."""

    def __init__(self, image_size: int = 8, patch_size: int = 2, hidden_size: int = 4):
        super().__init__()
        self.embeddings = TinyEmbeddings(image_size=image_size, patch_size=patch_size, hidden_size=hidden_size)
        self.encoder = TinyEncoder(hidden_size=hidden_size)

    def forward(self, pixel_values=None, output_hidden_states=False, return_dict=True, pixel_embeds=None):
        if pixel_values is None and pixel_embeds is None:
            raise ValueError("pixel_values or pixel_embeds required")
        hidden_states = self.embeddings(pixel_values) if pixel_embeds is None else pixel_embeds
        enc = self.encoder(hidden_states, output_hidden_states=output_hidden_states, return_dict=return_dict)
        if not return_dict:
            return enc
        last = enc.last_hidden_state
        pooled = last[:, 0, :]
        return type(
            "ModelOut",
            (),
            {
                "last_hidden_state": last,
                "pooler_output": pooled,
                "hidden_states": enc.hidden_states,
            },
        )()


def _manual_pixel_shuffle(x: torch.Tensor, scale_factor: float = 0.5, ps_version: str = "v2") -> torch.Tensor:
    n, w, h, c = x.size()
    x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.view(n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor)))
    if ps_version != "v1":
        x = x.permute(0, 2, 1, 3).contiguous()
    return x


def test_flatten_unflatten_tiles_runtime_dimensions():
    x4 = torch.randn(2, 3, 8, 8)
    tiles, bsz, n_tiles = flatten_tiles(x4)
    assert tiles.shape == (2, 3, 8, 8)
    assert (bsz, n_tiles) == (2, 1)
    assert torch.equal(unflatten_tiles(tiles, bsz, n_tiles), x4.unsqueeze(1))

    x5 = torch.randn(2, 3, 3, 8, 8)
    tiles, bsz, n_tiles = flatten_tiles(x5)
    assert tiles.shape == (6, 3, 8, 8)
    assert (bsz, n_tiles) == (2, 3)
    assert torch.equal(unflatten_tiles(tiles, bsz, n_tiles), x5)

    x6 = torch.randn(2, 1, 2, 3, 8, 8)
    tiles, bsz, n_tiles = flatten_tiles(x6)
    assert tiles.shape == (4, 3, 8, 8)
    assert (bsz, n_tiles) == (2, 2)
    assert torch.equal(unflatten_tiles(tiles, bsz, n_tiles), x6[:, 0])


def test_dense_reference_reuses_original_modules_and_shapes():
    model = TinyVisionModel(image_size=8, patch_size=2, hidden_size=4)
    mlp1 = nn.Linear(16, 6)
    ref = DenseInternViTReference(model, mlp1=mlp1, select_layer=-1, downsample_ratio=0.5, ps_version="v2")

    pixel_values = torch.randn(2, 3, 8, 8)
    out = ref.forward_tiles(pixel_values)

    # Original module reuse: same parameter objects / same embedding module output path.
    assert ref.vision_model is model
    assert ref.mlp1 is mlp1
    assert out.patch_embeds.shape == (2, 16, 4)
    assert out.embeddings.shape == (2, 17, 4)
    assert out.vit_last_hidden_state.shape == (2, 17, 4)
    assert out.vit_cls_token.shape == (2, 4)
    assert out.spatial_tokens.shape == (2, 16, 4)
    assert out.spatial_grid.shape == (2, 4, 4, 4)
    assert out.pixel_shuffled.shape == (2, 2, 2, 16)
    assert out.pixel_shuffled_tokens.shape == (2, 4, 16)
    assert out.projected_tokens is not None and out.projected_tokens.shape == (2, 4, 6)
    assert out.grid_hw == (4, 4)
    assert out.num_spatial_tokens == 16
    assert out.num_visual_tokens_per_tile == 4
    assert out.hidden_size == 4
    assert out.projected_hidden_size == 6


def test_forward_tiles_executes_patch_embedding_once():
    model = TinyVisionModel(image_size=8, patch_size=2, hidden_size=4)
    counter = CountingPatchEmbedding(model.embeddings.patch_embedding)
    model.embeddings.patch_embedding = counter
    ref = DenseInternViTReference(model, mlp1=nn.Linear(16, 5), select_layer=-1, downsample_ratio=0.5)

    _ = ref.forward_tiles(torch.randn(2, 3, 8, 8))

    assert counter.calls == 1, f"patch_embedding should run once per forward_tiles call, got {counter.calls}"


def test_dense_reference_matches_manual_upstream_formula():
    torch.manual_seed(0)
    model = TinyVisionModel(image_size=8, patch_size=2, hidden_size=4)
    mlp1 = nn.Sequential(nn.Linear(16, 6), nn.GELU(), nn.Linear(6, 6))
    ref = DenseInternViTReference(model, mlp1=mlp1, select_layer=-1, downsample_ratio=0.5, ps_version="v2")

    pixel_values = torch.randn(3, 3, 8, 8)  # B>1
    out = ref.forward_tiles(pixel_values)

    # Manual reproduction using the same original modules/weights.
    patch_manual = model.embeddings.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
    emb_manual = model.embeddings(pixel_values)
    vit_manual = model(pixel_values=None, pixel_embeds=emb_manual, return_dict=True).last_hidden_state
    cls_manual = vit_manual[:, 0, :]
    spatial_manual = vit_manual[:, 1:, :]
    grid_manual = spatial_manual.reshape(3, 4, 4, 4)
    shuf_manual = _manual_pixel_shuffle(grid_manual, scale_factor=0.5, ps_version="v2")
    shuf_tokens_manual = shuf_manual.reshape(3, -1, 16)
    proj_manual = mlp1(shuf_tokens_manual)

    assert torch.allclose(out.patch_embeds, patch_manual, atol=0, rtol=0)
    assert torch.allclose(out.embeddings, emb_manual, atol=0, rtol=0)
    assert torch.allclose(out.vit_last_hidden_state, vit_manual, atol=0, rtol=0)
    assert torch.allclose(out.vit_cls_token, cls_manual, atol=0, rtol=0)
    assert torch.allclose(out.spatial_tokens, spatial_manual, atol=0, rtol=0)
    assert torch.allclose(out.pixel_shuffled, shuf_manual, atol=0, rtol=0)
    assert torch.allclose(out.pixel_shuffled_tokens, shuf_tokens_manual, atol=0, rtol=0)
    assert out.projected_tokens is not None
    assert torch.allclose(out.projected_tokens, proj_manual, atol=0, rtol=0)


def test_dense_reference_select_layer_and_no_mlp1():
    torch.manual_seed(0)
    model = TinyVisionModel(image_size=8, patch_size=2, hidden_size=4)
    ref = DenseInternViTReference(model, mlp1=None, select_layer=0, downsample_ratio=0.5)
    x = torch.randn(1, 3, 8, 8)
    out = ref.forward_tiles(x)
    # select_layer=0 should return encoder hidden_states[0] (input embeddings to encoder)
    expected = model.embeddings(x)
    assert torch.allclose(out.vit_last_hidden_state, expected, atol=0, rtol=0)
    assert out.projected_tokens is None
    with pytest.raises(RuntimeError):
        ref.project(out.pixel_shuffled_tokens)


def test_dense_reference_non_contiguous_input_and_no_nans():
    model = TinyVisionModel(image_size=8, patch_size=2, hidden_size=4)
    ref = DenseInternViTReference(model, mlp1=nn.Linear(16, 8), select_layer=-1)
    x = torch.randn(2, 3, 8, 8).transpose(2, 3)  # non-contiguous
    assert not x.is_contiguous()
    out = ref.forward_tiles(x)
    assert torch.isfinite(out.vit_last_hidden_state).all()
    assert torch.isfinite(out.pixel_shuffled_tokens).all()
    assert out.projected_tokens is not None and torch.isfinite(out.projected_tokens).all()


def test_flatten_tiles_rejects_bad_shapes():
    with pytest.raises(ValueError):
        flatten_tiles(torch.randn(1, 2, 2, 3, 8, 8))  # T != 1
    with pytest.raises(ValueError):
        flatten_tiles(torch.randn(2, 3, 8, 8), expected_num_tiles=2)


# Real-pretrained InternVL2-1B equivalence validation is intentionally NOT a
# permanently-skipped pytest test. Use the executable Colab/GPU script instead:
#   scripts/validate_m2_dense_internvit_reference_colab.py
# It loads actual pretrained weights and compares against original extract_feature().
