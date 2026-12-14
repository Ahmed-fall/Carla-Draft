"""Dense InternViT reference path for SimLingo / InternVL2-1B (M2 Phase 1).

This module provides a small, testable wrapper around the *original* InternVL2
vision modules so M2 can verify dense feature extraction before any adaptive
multi-scale logic is introduced.

Ground-truth upstream behavior (SimLingo commit 743b243afd6cf5ff51b9fa1f8cac86f22d569684,
InternVL2-1B HF remote code `modeling_intern_vit.py` / `modeling_internvl_chat.py`):

- Input tile: (B, 3, 448, 448), patch_size=14 => 32x32=1024 spatial patches.
- Embeddings: Conv2d patch embed + CLS token + interpolated positional embedding.
- ViT encoder: original InternVisionModel/encoder layers, select_layer (default -1).
- Post-ViT: remove CLS, reshape to (B, H, W, C), pixel shuffle with
  downsample_ratio=0.5 => (B, 16, 16, 4096), flatten to (B, 256, 4096).
- Projector: original `mlp1` maps 4096 -> LLM hidden dim (896 for InternVL2-1B).

This reference intentionally does NOT implement adaptive selection, coarse scales,
packing, warm-start, or rho budgeting. It keeps the original dense path explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - exercised only in torch-less envs
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


def _require_torch() -> None:
    if torch is None or nn is None or F is None:
        raise RuntimeError(
            "PyTorch is required for drivesplit.vision.dense_internvit_reference. "
            "Install the project ML dependencies to use this module."
        )


@dataclass
class DenseReferenceOutput:
    """Structured outputs from the dense InternVL2 reference path.

    Shapes are documented for a single 448x448 tile batch (B tiles):
    - pixel_values: (B, 3, 448, 448)
    - patch_embeds: (B, 1024, 1024) before CLS/pos add (ViT hidden=1024)
    - embeddings: (B, 1025, 1024) CLS + patch embeddings + pos embeddings
    - vit_last_hidden_state: (B, 1025, 1024) selected ViT output (includes CLS)
    - vit_cls_token: (B, 1024)
    - spatial_tokens: (B, 1024, 1024) CLS removed
    - spatial_grid: (B, 32, 32, 1024)
    - pixel_shuffled: (B, 16, 16, 4096) for downsample_ratio=0.5
    - pixel_shuffled_tokens: (B, 256, 4096)
    - projected_tokens: (B, 256, llm_hidden) when mlp1 is available, else None
    """

    pixel_values: Any
    patch_embeds: Any
    embeddings: Any
    vit_last_hidden_state: Any
    vit_cls_token: Any
    spatial_tokens: Any
    spatial_grid: Any
    pixel_shuffled: Any
    pixel_shuffled_tokens: Any
    projected_tokens: Optional[Any]
    grid_hw: tuple[int, int]
    num_spatial_tokens: int
    num_visual_tokens_per_tile: int
    hidden_size: int
    projected_hidden_size: Optional[int]


class DenseInternViTReference(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Reference wrapper that reuses original InternVL2 vision modules.

    The wrapper does not create replacement transformer weights. It calls the
    original modules passed in by the caller:
    - `vision_model`: InternVisionModel (or compatible) with `.embeddings` and
      `.encoder`/forward behavior.
    - `mlp1`: optional projector module (InternVLChatModel.mlp1).

    Args:
        vision_model: Original InternVisionModel instance.
        mlp1: Optional original projector module.
        select_layer: Vision feature layer, matching InternVLChatModel.select_layer.
            -1 means final last_hidden_state.
        downsample_ratio: Pixel-shuffle ratio (SimLingo/InternVL2-1B uses 0.5).
        ps_version: Pixel-shuffle version string from InternVLChatModel (default 'v2').
    """

    def __init__(
        self,
        vision_model: Any,
        mlp1: Optional[Any] = None,
        *,
        select_layer: int = -1,
        downsample_ratio: float = 0.5,
        ps_version: str = "v2",
    ) -> None:
        _require_torch()
        super().__init__()  # type: ignore[misc]
        self.vision_model = vision_model
        self.mlp1 = mlp1
        self.select_layer = int(select_layer)
        self.downsample_ratio = float(downsample_ratio)
        self.ps_version = str(ps_version)

        if not hasattr(vision_model, "embeddings"):
            raise TypeError("vision_model must expose an `.embeddings` module (InternVisionModel-compatible).")
        if not hasattr(vision_model, "encoder"):
            raise TypeError("vision_model must expose an `.encoder` module (InternVisionModel-compatible).")

    @classmethod
    def from_internvl_chat_model(cls, chat_model: Any) -> "DenseInternViTReference":
        """Build a reference wrapper from an original InternVLChatModel instance."""
        _require_torch()
        for attr in ("vision_model", "mlp1", "select_layer", "downsample_ratio", "ps_version"):
            if not hasattr(chat_model, attr):
                raise TypeError(f"chat_model is missing required attribute {attr!r}.")
        return cls(
            vision_model=chat_model.vision_model,
            mlp1=chat_model.mlp1,
            select_layer=int(chat_model.select_layer),
            downsample_ratio=float(chat_model.downsample_ratio),
            ps_version=str(chat_model.ps_version),
        )

    @property
    def patch_embedding(self) -> Any:
        return self.vision_model.embeddings.patch_embedding

    @property
    def class_embedding(self) -> Any:
        return self.vision_model.embeddings.class_embedding

    @property
    def position_embedding(self) -> Any:
        return self.vision_model.embeddings.position_embedding

    def get_patch_embeddings_and_embeddings(self, pixel_values: Any) -> tuple[Any, Any]:
        """Public alias returning (patch_embeds, embeddings) with a single patch-embed pass."""
        return self.embed_patches_and_cls_pos(pixel_values)

    def embed_patches(self, pixel_values: Any) -> Any:
        """Original InternViT patch embedding (before CLS/pos), shape (B, N, C)."""
        _require_torch()
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
        return patch_embeds.flatten(2).transpose(1, 2)

    def embed_patches_and_cls_pos(self, pixel_values: Any) -> tuple[Any, Any]:
        """Return (patch_embeds, embeddings) using original InternViT modules once.

        This avoids duplicate patch-embedding execution while preserving upstream
        behavior by reusing original modules/parameters:
        - patch embedding: `vision_model.embeddings.patch_embedding`
        - CLS token: `vision_model.embeddings.class_embedding`
        - positional interpolation: `vision_model.embeddings._get_pos_embed` (original)
        - position embedding parameter: `vision_model.embeddings.position_embedding`

        The composition matches `InternVisionEmbeddings.forward` for the pixel_values
        path (no `pixel_embeds` input): patch embed -> flatten/transpose -> prepend CLS
        -> add interpolated positional embeddings (with CLS pos kept at index 0).
        """
        _require_torch()
        emb = self.vision_model.embeddings
        if not hasattr(emb, "_get_pos_embed"):
            raise TypeError(
                "vision_model.embeddings must provide _get_pos_embed(...) to preserve "
                "original InternViT positional interpolation behavior."
            )

        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))  # (B,C,H',W')
        batch_size, _, height, width = patch_embeds.shape
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # (B,N,C)

        class_embeds = emb.class_embedding.expand(batch_size, 1, -1).to(target_dtype)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)

        position_embedding = torch.cat(
            [
                emb.position_embedding[:, :1, :],
                emb._get_pos_embed(emb.position_embedding[:, 1:, :], height, width),
            ],
            dim=1,
        )
        embeddings = embeddings + position_embedding.to(target_dtype)
        return patch_embeds, embeddings

    def embed_with_cls_pos(self, pixel_values: Any) -> Any:
        """Original InternViT embeddings including CLS + positional embeddings."""
        _require_torch()
        _, embeddings = self.embed_patches_and_cls_pos(pixel_values)
        return embeddings

    def encode_embeddings(self, embeddings: Any) -> Any:
        """Run original InternViT encoder and return selected hidden state.

        Mirrors InternVLChatModel.extract_feature layer selection:
        - select_layer == -1: final last_hidden_state
        - otherwise: hidden_states[select_layer]
        """
        _require_torch()
        if self.select_layer == -1:
            outputs = self.vision_model(
                pixel_values=None,
                pixel_embeds=embeddings,
                output_hidden_states=False,
                return_dict=True,
            )
            return outputs.last_hidden_state

        outputs = self.vision_model(
            pixel_values=None,
            pixel_embeds=embeddings,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("vision_model did not return hidden_states; cannot select layer.")
        return hidden_states[self.select_layer]

    def pixel_shuffle(self, x: Any, scale_factor: Optional[float] = None) -> Any:
        """Pixel shuffle matching InternVLChatModel.pixel_shuffle behavior.

        Input is expected as (B, H, W, C) (spatial grid with channels last), the
        same shape used by InternVLChatModel.extract_feature before shuffling.
        """
        _require_torch()
        scale = self.downsample_ratio if scale_factor is None else float(scale_factor)
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale), int(c / scale))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(n, int(h * scale), int(w * scale), int(c / (scale * scale)))
        if self.ps_version == "v1":
            # Preserve upstream warning/behavior for completeness.
            import warnings

            warnings.warn(
                "In ps_version 'v1', the height and width have not been swapped back, "
                "which results in a transposed image.",
                stacklevel=2,
            )
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def project(self, pixel_shuffled_tokens: Any) -> Any:
        """Apply original mlp1 projector (if present)."""
        _require_torch()
        if self.mlp1 is None:
            raise RuntimeError("mlp1 projector is not available for this reference instance.")
        return self.mlp1(pixel_shuffled_tokens)

    def forward_tiles(self, pixel_values: Any, *, require_mlp1: bool = False) -> DenseReferenceOutput:
        """Run the dense reference path for preprocessed 448x448 tiles.

        Args:
            pixel_values: Preprocessed tiles in InternVL2 format, shape (B,3,H,W).
                The number of tiles is the batch/runtime dimension and is not fixed.
            require_mlp1: If True, raise when mlp1 is unavailable.
        """
        _require_torch()
        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError(f"pixel_values must be a torch.Tensor, got {type(pixel_values).__name__}.")
        if pixel_values.ndim != 4:
            raise ValueError(
                "pixel_values must have shape (B, 3, H, W) for preprocessed tiles; "
                f"got {tuple(pixel_values.shape)}."
            )

        # Compute patch embeddings once and reuse them to build CLS+pos embeddings.
        # This preserves original InternViT module behavior while avoiding a duplicate
        # patch_embedding forward pass.
        patch_embeds, embeddings = self.embed_patches_and_cls_pos(pixel_values)
        vit_last_hidden_state = self.encode_embeddings(embeddings)

        vit_cls_token = vit_last_hidden_state[:, 0, :]
        spatial_tokens = vit_last_hidden_state[:, 1:, :]
        n_spatial = int(spatial_tokens.shape[1])
        grid = int(n_spatial ** 0.5)
        if grid * grid != n_spatial:
            raise ValueError(
                f"Spatial token count {n_spatial} is not a square grid; cannot reshape for pixel shuffle."
            )
        spatial_grid = spatial_tokens.reshape(spatial_tokens.shape[0], grid, grid, spatial_tokens.shape[-1])
        pixel_shuffled = self.pixel_shuffle(spatial_grid)
        pixel_shuffled_tokens = pixel_shuffled.reshape(
            pixel_shuffled.shape[0], -1, pixel_shuffled.shape[-1]
        )

        projected_tokens: Optional[Any] = None
        projected_hidden_size: Optional[int] = None
        if self.mlp1 is not None:
            projected_tokens = self.project(pixel_shuffled_tokens)
            projected_hidden_size = int(projected_tokens.shape[-1])
        elif require_mlp1:
            raise RuntimeError("mlp1 projector is required but was not provided.")

        return DenseReferenceOutput(
            pixel_values=pixel_values,
            patch_embeds=patch_embeds,
            embeddings=embeddings,
            vit_last_hidden_state=vit_last_hidden_state,
            vit_cls_token=vit_cls_token,
            spatial_tokens=spatial_tokens,
            spatial_grid=spatial_grid,
            pixel_shuffled=pixel_shuffled,
            pixel_shuffled_tokens=pixel_shuffled_tokens,
            projected_tokens=projected_tokens,
            grid_hw=(grid, grid),
            num_spatial_tokens=n_spatial,
            num_visual_tokens_per_tile=int(pixel_shuffled_tokens.shape[1]),
            hidden_size=int(vit_last_hidden_state.shape[-1]),
            projected_hidden_size=projected_hidden_size,
        )

    def forward(self, pixel_values: Any, *, require_mlp1: bool = False) -> DenseReferenceOutput:
        """Alias for `forward_tiles`."""
        return self.forward_tiles(pixel_values, require_mlp1=require_mlp1)


def flatten_tiles(
    pixel_values: Any,
    *,
    expected_num_tiles: Optional[int] = None,
) -> tuple[Any, int, int]:
    """Normalize tile tensors to (B_tiles, C, H, W).

    Accepted shapes:
    - (B, C, H, W): already tile-flattened (or single-tile batch)
    - (B, NP, C, H, W): explicit tile dimension (SimLingo collate-like)
    - (B, T, NP, C, H, W): frame+tile dimensions (SimLingo collate before flatten)

    Returns: (tiles, batch_size, num_tiles)
    """
    _require_torch()
    if not isinstance(pixel_values, torch.Tensor):
        raise TypeError(f"pixel_values must be a torch.Tensor, got {type(pixel_values).__name__}.")

    if pixel_values.ndim == 4:
        bsz, n_tiles = int(pixel_values.shape[0]), 1
        tiles = pixel_values
    elif pixel_values.ndim == 5:
        bsz, n_tiles = int(pixel_values.shape[0]), int(pixel_values.shape[1])
        tiles = pixel_values.reshape(-1, *pixel_values.shape[2:])
    elif pixel_values.ndim == 6:
        bsz = int(pixel_values.shape[0])
        n_frames = int(pixel_values.shape[1])
        n_tiles = int(pixel_values.shape[2])
        # SimLingo currently asserts T == 1 in collate for InternVL2 path.
        if n_frames != 1:
            raise ValueError(
                f"Expected T == 1 for SimLingo InternVL2 tile flattening, got T={n_frames}."
            )
        tiles = pixel_values.reshape(-1, *pixel_values.shape[3:])
    else:
        raise ValueError(
            "pixel_values must be 4D/5D/6D tile tensor; "
            f"got shape {tuple(pixel_values.shape)}."
        )

    if expected_num_tiles is not None and n_tiles != int(expected_num_tiles):
        raise ValueError(f"Expected {expected_num_tiles} tiles, got {n_tiles}.")
    return tiles, bsz, n_tiles


def unflatten_tiles(tile_features: Any, batch_size: int, num_tiles: int) -> Any:
    """Reshape (B*NP, ...) back to (B, NP, ...)."""
    _require_torch()
    if not isinstance(tile_features, torch.Tensor):
        raise TypeError(f"tile_features must be a torch.Tensor, got {type(tile_features).__name__}.")
    expected = int(batch_size) * int(num_tiles)
    if tile_features.shape[0] != expected:
        raise ValueError(
            f"tile_features batch dimension {tile_features.shape[0]} does not match B*NP={expected}."
        )
    return tile_features.reshape(int(batch_size), int(num_tiles), *tile_features.shape[1:])
