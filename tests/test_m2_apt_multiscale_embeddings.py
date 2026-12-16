import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from drivesplit.vision.multiscale_embeddings import InternViTMultiScalePatchEmbedder  # noqa: E402


class TinyEmbeddings(nn.Module):
    def __init__(self, image_size: int = 8, patch_size: int = 2, hidden_size: int = 8):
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


def _make_image(b=2, c=3, h=8, w=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, c, h, w, generator=g)


def test_legacy_mode_default_and_compatibility():
    emb = TinyEmbeddings(image_size=8, patch_size=2, hidden_size=8)
    m = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8))
    assert m.embedding_mode == "legacy_derived_conv"
    x = _make_image()
    out14 = m.forward_embeddings(x, patch_size=2)
    assert out14.patch_embeds.shape == (2, 16, 8)
    assert out14.embeddings.shape == (2, 17, 8)


def test_apt_base_patch_matches_pretrained_base_path():
    emb = TinyEmbeddings(image_size=8, patch_size=2, hidden_size=8)
    legacy = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8), embedding_mode="legacy_derived_conv")
    apt = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8), embedding_mode="apt_dual_path")
    x = _make_image()
    out_legacy = legacy.forward_embeddings(x, patch_size=2)
    out_apt = apt.forward_embeddings(x, patch_size=2)
    assert torch.allclose(out_legacy.patch_embeds, out_apt.patch_embeds, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_legacy.embeddings, out_apt.embeddings, atol=1e-6, rtol=1e-6)


def test_apt_zero_residual_init_parent_matches_resized_parent_path():
    torch.manual_seed(0)
    emb = TinyEmbeddings(image_size=8, patch_size=2, hidden_size=8)
    apt = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8), embedding_mode="apt_dual_path")
    x = _make_image(seed=1)

    # 28-equivalent (patch_size=4, 2x2 children of base size 2)
    out28 = apt.forward_embeddings(x, patch_size=4).patch_embeds
    resized28 = F.interpolate(x, size=(4, 4), mode="bilinear", align_corners=False)
    parent28 = emb.patch_embedding(resized28.to(dtype=emb.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
    assert out28.shape == parent28.shape == (2, 4, 8)
    assert torch.allclose(out28, parent28, atol=1e-6, rtol=1e-6)

    # 56-equivalent (patch_size=8, 4x4 children)
    out56 = apt.forward_embeddings(x, patch_size=8).patch_embeds
    resized56 = F.interpolate(x, size=(2, 2), mode="bilinear", align_corners=False)
    parent56 = emb.patch_embedding(resized56.to(dtype=emb.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
    assert out56.shape == parent56.shape == (2, 1, 8)
    assert torch.allclose(out56, parent56, atol=1e-6, rtol=1e-6)


def test_apt_shapes_and_no_spatial_ownership_mixing():
    torch.manual_seed(0)
    emb = TinyEmbeddings(image_size=8, patch_size=2, hidden_size=8)
    apt = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8), embedding_mode="apt_dual_path")
    x = _make_image(seed=2)
    out28 = apt.forward_embeddings(x, patch_size=4).patch_embeds  # [2,4,8] grid 2x2
    out56 = apt.forward_embeddings(x, patch_size=8).patch_embeds  # [2,1,8] grid 1x1
    assert out28.shape == (2, 4, 8)
    assert out56.shape == (2, 1, 8)

    # Perturb only top-left 2x2 image region (belongs to 28-parent index 0 in row-major 2x2).
    x2 = x.clone()
    x2[:, :, 0:2, 0:2] += 3.0
    out28b = apt.forward_embeddings(x2, patch_size=4).patch_embeds
    unchanged = [1, 2, 3]
    assert torch.allclose(out28[:, unchanged, :], out28b[:, unchanged, :], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out28[:, 0:1, :], out28b[:, 0:1, :])


def test_apt_gradients_reach_aggregation_and_zero_mlp():
    torch.manual_seed(0)
    emb = TinyEmbeddings(image_size=8, patch_size=2, hidden_size=8)
    apt = InternViTMultiScalePatchEmbedder(emb, supported_patch_sizes=(2, 4, 8), embedding_mode="apt_dual_path")
    x = _make_image(seed=3)

    # 28 path: first backward with original zero-initialized residual Linear.
    out28 = apt.forward_embeddings(x, patch_size=4).patch_embeds
    loss = out28.square().mean()
    loss.backward()
    assert apt.apt_zero_mlp_28.linear.weight.grad is not None
    assert apt.apt_zero_mlp_28.linear.weight.grad.abs().sum().item() > 0
    # Conv grad tensor exists on first pass; values may legitimately be all-zero
    # because the final residual Linear weights are zero-initialized.
    assert apt.apt_downsample_28.weight.grad is not None

    # Simulate one optimizer update to the zero MLP only (controlled non-zero update).
    lr = 0.1
    with torch.no_grad():
        for p in apt.apt_zero_mlp_28.linear.parameters():
            assert p.grad is not None
            p.add_(-lr * p.grad)

    # Clear grads and run second pass: conv should now receive non-zero gradient,
    # and zero MLP should still receive gradients.
    apt.zero_grad(set_to_none=True)
    out28b = apt.forward_embeddings(x, patch_size=4).patch_embeds
    out28b.square().mean().backward()
    assert apt.apt_downsample_28.weight.grad is not None
    assert apt.apt_downsample_28.weight.grad.abs().sum().item() > 0
    assert apt.apt_zero_mlp_28.linear.weight.grad is not None
    assert apt.apt_zero_mlp_28.linear.weight.grad.abs().sum().item() > 0

    # 56 path: same two-stage gradient-flow check.
    apt.zero_grad(set_to_none=True)
    out56 = apt.forward_embeddings(x, patch_size=8).patch_embeds
    out56.square().mean().backward()
    assert apt.apt_zero_mlp_56.linear.weight.grad is not None
    assert apt.apt_zero_mlp_56.linear.weight.grad.abs().sum().item() > 0
    assert apt.apt_downsample_56_stage1.weight.grad is not None
    assert apt.apt_downsample_56_stage2.weight.grad is not None

    with torch.no_grad():
        for p in apt.apt_zero_mlp_56.linear.parameters():
            assert p.grad is not None
            p.add_(-lr * p.grad)

    apt.zero_grad(set_to_none=True)
    out56b = apt.forward_embeddings(x, patch_size=8).patch_embeds
    out56b.square().mean().backward()
    assert apt.apt_downsample_56_stage1.weight.grad is not None
    assert apt.apt_downsample_56_stage1.weight.grad.abs().sum().item() > 0
    assert apt.apt_downsample_56_stage2.weight.grad is not None
    assert apt.apt_downsample_56_stage2.weight.grad.abs().sum().item() > 0
    assert apt.apt_zero_mlp_56.linear.weight.grad is not None
    assert apt.apt_zero_mlp_56.linear.weight.grad.abs().sum().item() > 0
