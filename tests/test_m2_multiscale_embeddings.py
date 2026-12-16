"""M2 Batch 1 tests: pretrained-backed multi-scale InternViT embeddings.

These tests use local Tiny* modules (no pretrained model download) to validate:
- 14x14 embedding equivalence vs DenseInternViTReference / original embeddings
- exact 28/56 weight resampling semantics
- CLS + positional embedding handling
- shapes/spatial alignment for 14/28/56
- batch>1 and multiple tiles
- device/dtype preservation (CPU)
- missing-source failure behavior
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from drivesplit.vision.dense_internvit_reference import DenseInternViTReference  # noqa: E402
from drivesplit.vision.multiscale_embeddings import (  # noqa: E402
    InternViTMultiScalePatchEmbedder,
    build_multiscale_embedder_from_vision_model,
    resample_patch_embed_conv,
)


class TinyEmbeddings(nn.Module):
    """Minimal InternVisionEmbeddings-compatible module for deterministic tests."""

    def __init__(self, image_size: int = 8, patch_size: int = 2, hidden_size: int = 4):
        super().__init__()
        self.embed_dim = hidden_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.class_embedding = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.patch_embedding = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size, bias=True)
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
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))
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


class TinyVisionModel(nn.Module):
    def __init__(self, image_size: int = 8, patch_size: int = 2, hidden_size: int = 4):
        super().__init__()
        self.embeddings = TinyEmbeddings(image_size=image_size, patch_size=patch_size, hidden_size=hidden_size)
        self.encoder = nn.Identity()

    def forward(
        self,
        pixel_values=None,
        pixel_embeds=None,
        output_hidden_states=False,
        return_dict=True,
    ):
        # Minimal InternVisionModel-like forward contract for DenseInternViTReference:
        # it calls vision_model(pixel_values=None, pixel_embeds=embeddings, ...).
        if pixel_embeds is None:
            if pixel_values is None:
                raise ValueError("pixel_values or pixel_embeds is required")
            pixel_embeds = self.embeddings(pixel_values)
        hidden = self.encoder(pixel_embeds)
        from types import SimpleNamespace

        out = SimpleNamespace(last_hidden_state=hidden)
        if output_hidden_states:
            out.hidden_states = (hidden,)
        return out


def _manual_avg_of_fine_patch_embeds(pixel_values, fine_conv: nn.Conv2d, coarse_patch: int, fine_patch: int):
    # Computes average of fine patch embeddings over each coarse patch region.
    # pixel_values: (B,C,H,W), H/W divisible by coarse_patch.
    b, c, h, w = pixel_values.shape
    out = fine_conv(pixel_values.to(dtype=fine_conv.weight.dtype))
    # out: (B,D,H/fine,W/fine)
    b, d, gh, gw = out.shape
    scale = coarse_patch // fine_patch
    out = out.view(b, d, gh // scale, scale, gw // scale, scale)
    out = out.mean(dim=(3, 5))  # average over fine subpatches inside each coarse patch
    return out.flatten(2).transpose(1, 2), (gh // scale, gw // scale)


def test_resample_patch_embed_conv_matches_average_of_fine_embeddings():
    torch.manual_seed(0)
    src = nn.Conv2d(3, 5, kernel_size=2, stride=2, bias=True)
    coarse = resample_patch_embed_conv(src, target_patch_size=4, source_patch_size=2)
    super_coarse = resample_patch_embed_conv(src, target_patch_size=8, source_patch_size=2)

    x = torch.randn(2, 3, 8, 8)
    # Direct coarse conv output
    y_coarse = coarse(x)
    y_super = super_coarse(x)

    # Manual average of fine outputs
    y_manual_coarse, grid_c = _manual_avg_of_fine_patch_embeds(x, src, coarse_patch=4, fine_patch=2)
    y_manual_super, grid_s = _manual_avg_of_fine_patch_embeds(x, src, coarse_patch=8, fine_patch=2)

    assert tuple(y_coarse.shape) == (2, 5, 2, 2)
    assert tuple(y_super.shape) == (2, 5, 1, 1)
    assert torch.allclose(y_coarse.flatten(2).transpose(1, 2), y_manual_coarse, atol=1e-6, rtol=1e-6)
    assert torch.allclose(y_super.flatten(2).transpose(1, 2), y_manual_super, atol=1e-6, rtol=1e-6)
    assert grid_c == (2, 2)
    assert grid_s == (1, 1)

    # Bias must be preserved (not averaged/divided).
    assert torch.allclose(coarse.bias, src.bias, atol=0, rtol=0)
    assert torch.allclose(super_coarse.bias, src.bias, atol=0, rtol=0)


def test_resample_rejects_invalid_source_or_target():
    src = nn.Conv2d(3, 4, kernel_size=2, stride=2)
    with pytest.raises(ValueError):
        resample_patch_embed_conv(src, target_patch_size=3, source_patch_size=2)  # not multiple
    bad = nn.Conv2d(3, 4, kernel_size=2, stride=1)
    with pytest.raises(ValueError):
        resample_patch_embed_conv(bad, target_patch_size=4, source_patch_size=2)


def test_dense_14_path_matches_original_and_reference():
    torch.manual_seed(0)
    model = TinyVisionModel(image_size=8, patch_size=2, hidden_size=4)
    embedder = InternViTMultiScalePatchEmbedder(model.embeddings)
    ref = DenseInternViTReference(model, mlp1=None, select_layer=-1)

    x = torch.randn(2, 3, 8, 8)
    out = embedder.forward_embeddings(x, patch_size=2)  # source patch size in tiny model
    orig = model.embeddings(x)
    ref_out = ref.forward_tiles(x)

    assert out.grid_hw == (4, 4)
    assert out.patch_embeds.shape == (2, 16, 4)
    assert out.embeddings.shape == (2, 17, 4)
    assert torch.allclose(out.embeddings, orig, atol=0, rtol=0)
    # Dense reference computes embeddings through original module too; exact match expected.
    assert torch.allclose(out.embeddings, ref_out.embeddings, atol=0, rtol=0)
    assert torch.allclose(out.patch_embeds, ref_out.patch_embeds, atol=0, rtol=0)


def test_multiscale_shapes_cls_and_pos_alignment_all_scales():
    torch.manual_seed(0)
    emb = TinyEmbeddings(image_size=8, patch_size=2, hidden_size=4)
    ms = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8))
    x = torch.randn(3, 3, 8, 8)  # batch > 1

    out14 = ms.forward_embeddings(x, patch_size=2)
    out28 = ms.forward_embeddings(x, patch_size=4)
    out56 = ms.forward_embeddings(x, patch_size=8)

    # Shapes
    assert out14.patch_embeds.shape == (3, 16, 4)
    assert out14.embeddings.shape == (3, 17, 4)
    assert out14.grid_hw == (4, 4)

    assert out28.patch_embeds.shape == (3, 4, 4)
    assert out28.embeddings.shape == (3, 5, 4)
    assert out28.grid_hw == (2, 2)

    assert out56.patch_embeds.shape == (3, 1, 4)
    assert out56.embeddings.shape == (3, 2, 4)
    assert out56.grid_hw == (1, 1)

    # CLS token is first token; CLS positional embedding must be original CLS pos.
    # embeddings = cat(cls, patch) + cat(pos_cls, pos_grid). So first token equals cls_embed + pos_cls.
    cls_plus_pos = emb.class_embedding.expand(3, 1, -1).to(out28.patch_embeds.dtype) + emb.position_embedding[:, :1, :].to(out28.patch_embeds.dtype)
    assert torch.allclose(out14.embeddings[:, :1, :], cls_plus_pos, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out28.embeddings[:, :1, :], cls_plus_pos, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out56.embeddings[:, :1, :], cls_plus_pos, atol=1e-6, rtol=1e-6)

    # Spatial pos alignment: coarse/super pos grids must equal original interpolation to that grid.
    pos14 = emb._get_pos_embed(emb.position_embedding[:, 1:, :], 4, 4)
    pos28 = emb._get_pos_embed(emb.position_embedding[:, 1:, :], 2, 2)
    pos56 = emb._get_pos_embed(emb.position_embedding[:, 1:, :], 1, 1)
    # embedding = [cls+cls_pos, patch+pos_grid]
    assert torch.allclose(out14.embeddings[:, 1:, :] - out14.patch_embeds, pos14.to(out14.embeddings.dtype), atol=1e-6, rtol=1e-6)
    assert torch.allclose(out28.embeddings[:, 1:, :] - out28.patch_embeds, pos28.to(out28.embeddings.dtype), atol=1e-6, rtol=1e-6)
    assert torch.allclose(out56.embeddings[:, 1:, :] - out56.patch_embeds, pos56.to(out56.embeddings.dtype), atol=1e-6, rtol=1e-6)


def test_multiscale_multiple_tiles_and_no_nans():
    torch.manual_seed(0)
    emb = TinyEmbeddings(image_size=8, patch_size=2, hidden_size=4)
    ms = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8))

    # Multiple tiles as separate batch items (runtime tile count represented by batch dim)
    tiles_2 = torch.randn(2, 3, 8, 8)
    tiles_4 = torch.randn(4, 3, 8, 8)
    for tiles in (tiles_2, tiles_4):
        for p in (2, 4, 8):
            out = ms.forward_embeddings(tiles, patch_size=p)
            assert torch.isfinite(out.patch_embeds).all()
            assert torch.isfinite(out.embeddings).all()
            assert out.embeddings.shape[0] == tiles.shape[0]
            assert out.embeddings.shape[1] == 1 + (8 // p) * (8 // p)


def test_dtype_and_device_preserved_cpu_float32():
    torch.manual_seed(0)
    emb = TinyEmbeddings(image_size=8, patch_size=2, hidden_size=4).to(dtype=torch.float32)
    ms = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8))
    x = torch.randn(1, 3, 8, 8, dtype=torch.float32)
    for p in (2, 4, 8):
        out = ms.forward_embeddings(x, patch_size=p)
        assert out.embeddings.dtype == torch.float32
        assert out.patch_embeds.dtype == torch.float32
        assert out.embeddings.device == x.device


def test_missing_or_invalid_source_fails_clearly():
    with pytest.raises(TypeError):
        InternViTMultiScalePatchEmbedder(object())
    with pytest.raises(TypeError):
        resample_patch_embed_conv(object(), target_patch_size=28)

    class BadEmb(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embedding = nn.Linear(2, 2)  # wrong type
            self.class_embedding = nn.Parameter(torch.randn(1, 1, 2))
            self.position_embedding = nn.Parameter(torch.randn(1, 5, 2))

        def _get_pos_embed(self, pos_embed, H, W):
            return pos_embed

    with pytest.raises(TypeError):
        InternViTMultiScalePatchEmbedder(BadEmb())


def test_builder_from_vision_model():
    model = TinyVisionModel(image_size=8, patch_size=2, hidden_size=4)
    ms = build_multiscale_embedder_from_vision_model(model)
    out = ms.forward_embeddings(torch.randn(1, 3, 8, 8), patch_size=2)
    assert out.embeddings.shape == (1, 17, 4)