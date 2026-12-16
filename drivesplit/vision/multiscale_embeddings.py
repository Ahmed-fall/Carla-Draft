"""Multi-scale InternViT patch embeddings for DriveSPLIT M2 (Batch 1).

This module builds 14/28/56 patch embeddings from an *original* pretrained
InternVisionEmbeddings module (InternVL2 / InternViT). It is intentionally
limited to embedding construction + CLS/positional handling (no token selection,
no FlashAttention packing, no warm-start training).

Per-tile contract (InternVL2-1B, image_size=448, patch_size=14, embed_dim=1024):
- Input tile: (B, 3, 448, 448)
- Fine   14x14 (k=1):  grid 32x32 -> 1024 patch tokens -> embeddings (B, 1025, 1024) incl. CLS
- Coarse 28x28 (k=4):  grid 16x16 ->  256 patch tokens -> embeddings (B,  257, 1024) incl. CLS
- Super  56x56 (k=16): grid  8x8  ->   64 patch tokens -> embeddings (B,   65, 1024) incl. CLS

Weight transformation (derived, exact for linear patch embedding):
Let W_f, b_f be the original 14x14 Conv2d patch embedding (stride 14). For a
28x28 image region partitioned into 2x2 fine subpatches x_00,x_01,x_10,x_11,
original fine embeddings are e_ij = W_f * x_ij + b_f. The region-average token is
  mean(e_ij) = b_f + (W_f*x_00 + W_f*x_01 + W_f*x_10 + W_f*x_11) / 4.
This is exactly equal to a Conv2d with the same W_f weights repeated over the
2x2 spatial locations (stride 28, kernel 28) and b_f unchanged. Therefore the
28x28 conv weight is the repeated fine weight (no scaling on weights); the 1/4
comes from the 2x2 spatial summation over the region. Equivalently:
  W_28 = repeat(W_14, (1,1,2,2)) / 4,  b_28 = b_14
  W_56 = repeat(W_14, (1,1,4,4)) / 16, b_56 = b_14
The implementation below uses this mathematically equivalent transform and
verifies exact equality against the manual fine-token average in tests.

Notes:
- We reuse original class_embedding and position_embedding parameters.
- For 28/56 grids, we interpolate the original positional embedding with the same
  _get_pos_embed() method used by InternViT embeddings (bicubic, antialias-like
  behavior from upstream implementation).
- This is a standalone embedding builder (not a monkey-patch of upstream model).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


SUPPORTED_PATCH_SIZES = (14, 28, 56)


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for drivesplit.vision.multiscale_embeddings")


def _get_patch_conv(embeddings: Any) -> Any:
    # InternVisionEmbeddings uses .patch_embedding (Conv2d). Keep a small fallback.
    for name in ("patch_embedding", "proj", "patch_embed", "projection"):
        if hasattr(embeddings, name):
            mod = getattr(embeddings, name)
            if hasattr(mod, "weight") and hasattr(mod, "kernel_size"):
                return mod
    raise TypeError("Could not locate patch embedding Conv2d on embeddings module.")


def _get_embed_dim(embeddings: Any) -> int:
    if hasattr(embeddings, "embed_dim"):
        return int(embeddings.embed_dim)
    conv = _get_patch_conv(embeddings)
    return int(conv.weight.shape[0])


def _get_source_patch_size(embeddings: Any) -> int:
    if hasattr(embeddings, "patch_size"):
        ps = embeddings.patch_size
        if isinstance(ps, (tuple, list)):
            if int(ps[0]) != int(ps[1]):
                raise ValueError(f"Non-square patch_size not supported: {ps}")
            return int(ps[0])
        return int(ps)
    conv = _get_patch_conv(embeddings)
    ks = conv.kernel_size
    if int(ks[0]) != int(ks[1]):
        raise ValueError(f"Non-square Conv2d kernel not supported: {ks}")
    return int(ks[0])


def _get_image_size(embeddings: Any) -> Optional[int]:
    if not hasattr(embeddings, "image_size"):
        return None
    image_size = embeddings.image_size
    if isinstance(image_size, (tuple, list)):
        if int(image_size[0]) != int(image_size[1]):
            raise ValueError(f"Non-square image_size not supported: {image_size}")
        return int(image_size[0])
    return int(image_size)


def _validate_source_embeddings(embeddings: Any) -> None:
    _require_torch()
    required_attrs = ("class_embedding", "position_embedding", "_get_pos_embed")
    missing = [a for a in required_attrs if not hasattr(embeddings, a)]
    if missing:
        raise TypeError(f"source_embeddings missing required InternViT attributes: {missing}")
    _ = _get_patch_conv(embeddings)  # validates Conv2d presence
    _ = _get_embed_dim(embeddings)
    _ = _get_source_patch_size(embeddings)


def _derive_conv(source_conv: Any, *, scale: int) -> Any:
    """Derive larger-patch Conv2d from a base patch Conv2d by repeat/scale.

    scale=1 -> exact copy; scale>1 -> larger patch (e.g. 2=>28x28 from 14, 4=>56x56 from 14).
    Generic positive integer scales are supported when geometry is valid.
    """
    _require_torch()
    scale = int(scale)
    if scale <= 0:
        raise ValueError(f"scale must be a positive integer, got {scale}")

    ks = tuple(int(x) for x in source_conv.kernel_size)
    st = tuple(int(x) for x in source_conv.stride)
    pad = tuple(int(x) for x in source_conv.padding)
    dil = tuple(int(x) for x in source_conv.dilation)
    groups = int(source_conv.groups)
    if ks[0] != ks[1] or st[0] != st[1]:
        raise ValueError(f"Only square kernel/stride supported, got kernel={ks}, stride={st}")
    source_patch_size = int(ks[0])
    if ks != (source_patch_size, source_patch_size):
        raise ValueError(
            f"source_conv kernel_size {ks} does not match source_patch_size {source_patch_size}"
        )
    if st != (source_patch_size, source_patch_size):
        raise ValueError(
            f"source_conv stride {st} must equal patch size {source_patch_size} for InternViT patch embedding"
        )
    if pad != (0, 0):
        # InternViT patch embedding is typically unpadded; keep explicit restriction.
        raise ValueError(f"Expected zero padding for patch embedding, got padding={pad}")
    if dil != (1, 1):
        raise ValueError(f"Expected dilation=(1,1), got {dil}")
    if groups != 1:
        raise ValueError(f"Expected groups=1, got {groups}")

    out_c, in_c, k_h, k_w = source_conv.weight.shape
    new_conv = nn.Conv2d(
        in_channels=in_c,
        out_channels=out_c,
        kernel_size=(k_h * scale, k_w * scale),
        stride=(st[0] * scale, st[1] * scale),
        padding=0,
        dilation=1,
        groups=1,
        bias=source_conv.bias is not None,
    )

    # Preserve device/dtype of original weights.
    new_conv = new_conv.to(device=source_conv.weight.device, dtype=source_conv.weight.dtype)

    with torch.no_grad():
        if scale == 1:
            new_weight = source_conv.weight.detach().clone()
        else:
            # Exact linear equivalence to averaging scale*scale fine patch embeddings:
            # repeat fine kernel over the larger patch and divide by number of fine patches.
            new_weight = source_conv.weight.detach().repeat(1, 1, scale, scale) / float(scale * scale)
        new_conv.weight.copy_(new_weight)
        if source_conv.bias is not None:
            new_conv.bias.copy_(source_conv.bias.detach())

    # Safety: ensure no grad history and exact parameter shapes.
    new_conv.weight.requires_grad_(source_conv.weight.requires_grad)
    if new_conv.bias is not None and source_conv.bias is not None:
        new_conv.bias.requires_grad_(source_conv.bias.requires_grad)
    return new_conv


# Backward-compatible alias used by existing code.
def resample_patch_embed_conv(
    source_conv: Any,
    *,
    target_patch_size: int,
    source_patch_size: int,
) -> Any:
    _require_torch()
    target_patch_size = int(target_patch_size)
    source_patch_size = int(source_patch_size)
    if source_patch_size <= 0 or target_patch_size % source_patch_size != 0:
        raise ValueError(
            f"target_patch_size={target_patch_size} must be a positive multiple of source_patch_size={source_patch_size}."
        )
    scale = target_patch_size // source_patch_size
    return _derive_conv(source_conv, scale=scale)


@dataclass
class MultiScaleEmbeddingOutput:
    """Output for one patch scale.

    Shapes (example 448x448, embed_dim=1024):
      patch_size=14 -> patch_embeds (B,1024,1024), embeddings (B,1025,1024), grid (32,32)
      patch_size=28 -> patch_embeds (B,256,1024),  embeddings (B,257,1024),  grid (16,16)
      patch_size=56 -> patch_embeds (B,64,1024),   embeddings (B,65,1024),   grid (8,8)
    """

    patch_embeds: Any
    embeddings: Any
    grid_hw: tuple[int, int]
    patch_size: int
    num_patches: int


class _ZeroInitLinear(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Linear residual projection initialized to exact zeros.

    APT dual-path residual: final projection is zero-initialized so the residual branch
    is exactly zero at initialization, preserving the pretrained resized-parent path.
    """

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True) -> None:
        _require_torch()
        super().__init__()  # type: ignore[misc]
        self.linear = nn.Linear(int(in_dim), int(out_dim), bias=bool(bias))
        nn.init.zeros_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: Any) -> Any:
        return self.linear(x)


class InternViTMultiScalePatchEmbedder(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Pretrained InternViT embedding builder for multiple patch scales.

    Modes (explicit, no silent fallback):
    - legacy_derived_conv (default): original derived/resampled-conv path for 28/56.
      Kept for compatibility/baselines and old checkpoints.
    - apt_dual_path: APT-faithful dual path (Decision A):
        E(P_i) = ZeroMLP(ConvDownsample^{(i)}({E_base(P_j) : P_j subset P_i}))
                 + E_base(Resize_p(P_i))
      where E_base is the pretrained base 14x14 patch embedding.

    APT implementation assumptions (documented, isolated):
    - Resized parent uses bilinear interpolation (align_corners=False) to resize the image so a
      patch_size parent becomes base 14x14 resolution before applying pretrained base patch conv.
    - Base-size children are 14x14 embeddings from the original image (pretrained base patch conv).
    - 28 aggregation: one 2x2 stride-2 Conv2d downsampling stage over 2x2 child grid.
    - 56 aggregation: two 2x2 stride-2 Conv2d downsampling stages over 4x4 child grid.
    - ZeroMLP is a zero-initialized Linear(D,D) applied after downsampling; this makes the full
      residual branch exactly zero at init (even though conv weights are standard-initialized).
    - Child ordering is row-major, consistent with existing flatten(2).transpose(1,2).
    """

    def __init__(
        self,
        source_embeddings: Any,
        *,
        supported_patch_sizes: tuple[int, ...] = SUPPORTED_PATCH_SIZES,
        embedding_mode: str = "legacy_derived_conv",
    ) -> None:
        _require_torch()
        super().__init__()  # type: ignore[misc]
        _validate_source_embeddings(source_embeddings)
        self.source_embeddings = source_embeddings
        self.supported_patch_sizes = tuple(int(p) for p in supported_patch_sizes)

        patch_conv = source_embeddings.patch_embedding
        source_patch_size = int(patch_conv.kernel_size[0])
        if source_patch_size not in self.supported_patch_sizes:
            # Keep source available even if caller uses a nonstandard list.
            self.supported_patch_sizes = tuple(sorted(set(self.supported_patch_sizes + (source_patch_size,))))
        self.source_patch_size = source_patch_size

        valid_modes = {"legacy_derived_conv", "apt_dual_path"}
        self.embedding_mode = str(embedding_mode)
        if self.embedding_mode not in valid_modes:
            raise ValueError(f"Unsupported embedding_mode={self.embedding_mode!r}. Expected one of {sorted(valid_modes)}")

        # Legacy derived patch convs for requested scales.
        # Do NOT register the original source conv twice (it already lives in source_embeddings).
        self.patch_embeddings = nn.ModuleDict()
        for patch_size in self.supported_patch_sizes:
            if patch_size == source_patch_size:
                continue
            self.patch_embeddings[str(patch_size)] = resample_patch_embed_conv(
                patch_conv,
                target_patch_size=patch_size,
                source_patch_size=source_patch_size,
            )

        # APT dual-path modules (additive). Not used by legacy mode.
        d = int(_get_embed_dim(source_embeddings))
        self.apt_downsample_28 = nn.Conv2d(d, d, kernel_size=2, stride=2, bias=True)
        self.apt_downsample_56_stage1 = nn.Conv2d(d, d, kernel_size=2, stride=2, bias=True)
        self.apt_downsample_56_stage2 = nn.Conv2d(d, d, kernel_size=2, stride=2, bias=True)
        self.apt_zero_mlp_28 = _ZeroInitLinear(d, d, bias=True)
        self.apt_zero_mlp_56 = _ZeroInitLinear(d, d, bias=True)

    @property
    def class_embedding(self) -> Any:
        return self.source_embeddings.class_embedding

    @property
    def position_embedding(self) -> Any:
        return self.source_embeddings.position_embedding

    @property
    def embed_dim(self) -> int:
        return int(self.source_embeddings.embed_dim)

    @property
    def patch_embedding(self) -> Any:
        # Backward-compatible alias.
        return self.source_embeddings.patch_embedding

    def _get_patch_conv(self, patch_size: int) -> Any:
        patch_size = int(patch_size)
        if patch_size == self.source_patch_size:
            return self.source_embeddings.patch_embedding
        key = str(patch_size)
        if key not in self.patch_embeddings:
            supported = sorted([self.source_patch_size] + [int(k) for k in self.patch_embeddings.keys()])
            raise ValueError(f"Unsupported patch_size={patch_size}. Supported: {supported}")
        return self.patch_embeddings[key]

    def _get_pos_embed(self, pos_embed: Any, h: int, w: int) -> Any:
        # Delegate to original implementation to preserve interpolation semantics.
        return self.source_embeddings._get_pos_embed(pos_embed, h, w)

    def _base_patch_embed_grid(self, pixel_values: Any) -> Any:
        """Pretrained base 14x14 patch embedding grid [B,D,H14,W14]."""
        conv = _get_patch_conv(self.source_embeddings)
        target_dtype = conv.weight.dtype
        x = pixel_values.to(device=conv.weight.device, dtype=target_dtype)
        return conv(x)

    def _resize_parent_to_base(self, pixel_values: Any, *, patch_size: int) -> Any:
        """Resize image so each `patch_size` parent becomes base 14x14 resolution.

        Assumption (documented, isolated): bilinear interpolation, align_corners=False.
        """
        ps = int(patch_size)
        if ps == self.source_patch_size:
            return pixel_values
        if ps % self.source_patch_size != 0:
            raise ValueError(f"patch_size {ps} must be divisible by base {self.source_patch_size}")
        scale = ps // self.source_patch_size
        h, w = int(pixel_values.shape[-2]), int(pixel_values.shape[-1])
        if h % scale != 0 or w % scale != 0:
            raise ValueError(f"Image size {(h, w)} must be divisible by scale {scale} for patch_size={ps}")
        new_hw = (h // scale, w // scale)
        return torch.nn.functional.interpolate(pixel_values, size=new_hw, mode="bilinear", align_corners=False)

    def _apt_dual_path_patch_embeds(self, pixel_values: Any, *, patch_size: int) -> tuple[Any, tuple[int, int]]:
        """APT dual-path pre-positional patch embeddings for one scale."""
        ps = int(patch_size)
        if ps == self.source_patch_size:
            grid = self._base_patch_embed_grid(pixel_values)
            b, d, h, w = grid.shape
            return grid.flatten(2).transpose(1, 2), (int(h), int(w))

        resized = self._resize_parent_to_base(pixel_values, patch_size=ps)
        parent_grid = self._base_patch_embed_grid(resized)  # [B,D,Hp,Wp]
        b, d, hp, wp = parent_grid.shape

        child_base_grid = self._base_patch_embed_grid(pixel_values)  # [B,D,H14,W14]
        _, _, h14, w14 = child_base_grid.shape
        scale = ps // self.source_patch_size
        if h14 != hp * scale or w14 != wp * scale:
            raise ValueError(
                f"Child/base grid {(h14, w14)} does not match parent grid {(hp, wp)} for scale={scale}."
            )

        if scale == 2:
            # 2x parent (e.g. 28 from 14): four base children (2x2) -> one downsampling stage.
            agg = self.apt_downsample_28(child_base_grid)
            zero_mlp = self.apt_zero_mlp_28
        elif scale == 4:
            # 4x parent (e.g. 56 from 14): sixteen base children (4x4) -> two downsampling stages.
            agg = self.apt_downsample_56_stage1(child_base_grid)
            agg = self.apt_downsample_56_stage2(agg)
            zero_mlp = self.apt_zero_mlp_56
        else:
            raise ValueError(
                f"APT dual-path currently supports relative scales 2 and 4 (1x uses base path), got scale={scale} for patch_size={ps}"
            )

        if tuple(agg.shape[-2:]) != (hp, wp):
            raise ValueError(
                f"APT aggregation output grid {tuple(agg.shape[-2:])} != parent grid {(hp, wp)} for patch_size={ps}"
            )

        parent_tokens = parent_grid.flatten(2).transpose(1, 2)  # [B,N,D]
        agg_tokens = agg.flatten(2).transpose(1, 2)              # [B,N,D]
        residual = zero_mlp(agg_tokens)                          # exactly zero at init
        out = parent_tokens + residual
        return out, (int(hp), int(wp))

    def forward_patch_embeds(self, pixel_values: Any, *, patch_size: int = 14, mode: Optional[str] = None) -> tuple[Any, tuple[int, int]]:
        """Return (patch_embeds, (H,W)) without CLS/pos."""
        _require_torch()
        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError(f"pixel_values must be a torch.Tensor, got {type(pixel_values).__name__}")
        if pixel_values.ndim != 4:
            raise ValueError(f"pixel_values must have shape (B,C,H,W), got {tuple(pixel_values.shape)}")
        use_mode = self.embedding_mode if mode is None else str(mode)
        if use_mode not in {"legacy_derived_conv", "apt_dual_path"}:
            raise ValueError(f"Unsupported embedding_mode={use_mode!r}")
        ps = int(patch_size)
        if use_mode == "apt_dual_path":
            out, hw = self._apt_dual_path_patch_embeds(pixel_values, patch_size=ps)
            target_dtype = _get_patch_conv(self.source_embeddings).weight.dtype
            return out.to(dtype=target_dtype), hw
        # Legacy path
        conv = self._get_patch_conv(ps)
        target_dtype = conv.weight.dtype
        x = pixel_values.to(device=conv.weight.device, dtype=target_dtype)
        patch_embeds = conv(x)  # (B,C,H',W')
        _, _, h, w = patch_embeds.shape
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # (B,N,C)
        return patch_embeds, (int(h), int(w))

    def forward_embeddings(self, pixel_values: Any, *, patch_size: int = 14, mode: Optional[str] = None) -> MultiScaleEmbeddingOutput:
        """Compute CLS+patch+pos embeddings for a requested patch size.

        For patch_size == source_patch_size (normally 14), this uses the original
        patch conv/class/pos modules directly (same components as original forward)
        to preserve dense behavior exactly while avoiding duplicate conv execution.
        """
        _require_torch()
        patch_size = int(patch_size)

        patch_embeds, (h, w) = self.forward_patch_embeds(pixel_values, patch_size=patch_size, mode=mode)
        batch_size = patch_embeds.shape[0]
        target_dtype = patch_embeds.dtype

        class_embeds = self.class_embedding.expand(batch_size, 1, -1).to(target_dtype)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        position_embedding = torch.cat(
            [
                self.position_embedding[:, :1, :],
                self._get_pos_embed(self.position_embedding[:, 1:, :], h, w),
            ],
            dim=1,
        )
        embeddings = embeddings + position_embedding.to(target_dtype)
        return MultiScaleEmbeddingOutput(
            patch_embeds=patch_embeds,
            embeddings=embeddings,
            grid_hw=(h, w),
            patch_size=patch_size,
            num_patches=int(patch_embeds.shape[1]),
        )

    def forward(self, pixel_values: Any, *, patch_size: int = 14) -> MultiScaleEmbeddingOutput:
        return self.forward_embeddings(pixel_values, patch_size=patch_size)


def build_multiscale_embedder_from_vision_model(vision_model: Any) -> InternViTMultiScalePatchEmbedder:
    """Convenience builder from an InternVisionModel-like object (`.embeddings`)."""
    _require_torch()
    if not hasattr(vision_model, "embeddings"):
        raise TypeError("vision_model must expose `.embeddings` (InternVisionModel-compatible).")
    return InternViTMultiScalePatchEmbedder(vision_model.embeddings)
