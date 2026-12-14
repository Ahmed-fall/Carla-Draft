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
This is exactly equal to a Conv2d with kernel size 28, stride 28, bias=b_f, and
weights W_c obtained by tiling W_f in a 2x2 spatial pattern and dividing by 4:
  W_c[:,:,r,c] = W_f[:,:,r%14,c%14] / 4.
Analogously for 56x56 (4x4 tiling, divide by 16).

This preserves pretrained weight semantics and is mathematically equivalent to
averaging the original fine patch-embed outputs over the covered subpatches.
It is NOT image downsampling and NOT a learned re-init.

Positional embeddings:
- Reuse original CLS positional embedding unchanged.
- For patch positions, reuse original `InternVisionEmbeddings._get_pos_embed`
  (bicubic interpolation from the original pos-embed grid) to the target HxW grid.
This matches upstream interpolation semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


SUPPORTED_PATCH_SIZES = (14, 28, 56)


def _require_torch() -> None:
    if torch is None or nn is None or F is None:
        raise RuntimeError(
            "PyTorch is required for drivesplit.vision.multiscale_embeddings. "
            "Install project ML dependencies to use this module."
        )


def _validate_source_embeddings(source_embeddings: Any) -> None:
    required = ("patch_embedding", "class_embedding", "position_embedding", "_get_pos_embed")
    missing = [name for name in required if not hasattr(source_embeddings, name)]
    if missing:
        raise TypeError(
            "source_embeddings must be an InternVisionEmbeddings-compatible module with "
            f"attributes {required}. Missing: {missing}"
        )
    if not isinstance(getattr(source_embeddings, "patch_embedding"), nn.Conv2d):
        raise TypeError("source_embeddings.patch_embedding must be an nn.Conv2d.")


def resample_patch_embed_conv(
    source_conv: Any,
    *,
    target_patch_size: int,
    source_patch_size: Optional[int] = None,
) -> Any:
    """Create a Conv2d for target_patch_size by exact area-averaging resampling.

    The returned Conv2d has no randomly initialized semantic weights: its weight/bias
    are copied/transformed from `source_conv`.

    For target_patch_size == source_patch_size, returns a deep-copied Conv2d with
    identical weights/bias.
    """
    _require_torch()
    if not isinstance(source_conv, nn.Conv2d):
        raise TypeError(f"source_conv must be nn.Conv2d, got {type(source_conv).__name__}")
    if source_patch_size is None:
        if source_conv.kernel_size[0] != source_conv.kernel_size[1]:
            raise ValueError(f"Only square source kernels are supported, got {source_conv.kernel_size}")
        source_patch_size = int(source_conv.kernel_size[0])
    if source_conv.kernel_size != (source_patch_size, source_patch_size):
        raise ValueError(
            f"source_conv kernel_size {tuple(source_conv.kernel_size)} does not match source_patch_size {source_patch_size}"
        )
    if source_conv.stride != (source_patch_size, source_patch_size):
        raise ValueError(
            f"source_conv stride {tuple(source_conv.stride)} must equal patch size {source_patch_size} for InternViT patch embedding"
        )
    if target_patch_size % source_patch_size != 0:
        raise ValueError(
            f"target_patch_size {target_patch_size} must be a multiple of source_patch_size {source_patch_size}"
        )

    scale = target_patch_size // source_patch_size
    out_channels, in_channels, kh, kw = source_conv.weight.shape
    if (kh, kw) != (source_patch_size, source_patch_size):
        raise ValueError("Unexpected source kernel shape.")

    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=target_patch_size,
        stride=target_patch_size,
        bias=source_conv.bias is not None,
        padding=0,
        dilation=source_conv.dilation,
        groups=source_conv.groups,
        padding_mode=source_conv.padding_mode,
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


class InternViTMultiScalePatchEmbedder(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Pretrained InternViT embedding builder for multiple patch scales.

    The 14x14 path delegates to the original `source_embeddings` module to preserve
    the validated dense behavior exactly. Coarse scales reuse the same pretrained
    class/position embeddings and a weight-resampled patch conv.
    """

    def __init__(self, source_embeddings: Any, *, supported_patch_sizes: tuple[int, ...] = SUPPORTED_PATCH_SIZES):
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

        # Build patch convs for requested scales.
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

    @property
    def class_embedding(self) -> Any:
        return self.source_embeddings.class_embedding

    @property
    def position_embedding(self) -> Any:
        return self.source_embeddings.position_embedding

    @property
    def embed_dim(self) -> int:
        return int(self.source_embeddings.embed_dim)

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

    def forward_patch_embeds(self, pixel_values: Any, *, patch_size: int = 14) -> tuple[Any, tuple[int, int]]:
        """Return (patch_embeds, (H,W)) without CLS/pos."""
        _require_torch()
        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError(f"pixel_values must be a torch.Tensor, got {type(pixel_values).__name__}")
        if pixel_values.ndim != 4:
            raise ValueError(f"pixel_values must have shape (B,C,H,W), got {tuple(pixel_values.shape)}")
        conv = self._get_patch_conv(patch_size)
        target_dtype = conv.weight.dtype
        x = pixel_values.to(device=conv.weight.device, dtype=target_dtype)
        patch_embeds = conv(x)  # (B,C,H',W')
        _, _, h, w = patch_embeds.shape
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # (B,N,C)
        return patch_embeds, (int(h), int(w))

    def forward_embeddings(self, pixel_values: Any, *, patch_size: int = 14) -> MultiScaleEmbeddingOutput:
        """Compute CLS+patch+pos embeddings for a requested patch size.

        For patch_size == source_patch_size (normally 14), this uses the original
        patch conv/class/pos modules directly (same components as original forward)
        to preserve dense behavior exactly while avoiding duplicate conv execution.
        """
        _require_torch()
        patch_size = int(patch_size)

        patch_embeds, (h, w) = self.forward_patch_embeds(pixel_values, patch_size=patch_size)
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
