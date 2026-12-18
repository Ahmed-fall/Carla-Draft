"""M2-owned SimLingo 6D camera/tile input adapter.

Purpose (S2): provide an explicit, testable adapter for SimLingo's verified 6D
visual tensor contract without changing third-party SimLingo code.

Verified upstream contract (read-only evidence):
- datamodule builds pixel_values as [BS, T, num_patches, C, H, W] (T asserted 1).
- custom_types declares camera_images as [B, T, N, C, H, W].
- internvl2 encoder unpacks BS,T,NP,C,H,W, asserts T==1, then reshapes to
  [BS*NP, C, H, W] for independent per-tile visual encoding before placeholder
  replacement.

This adapter preserves tile ordering/semantics by flattening tiles into the batch
dimension only (BS*NP). It does NOT horizontally concatenate independent tiles.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


SIMLINGO_6D_LAYOUT = "BS_T_NP_C_H_W"


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for drivesplit.vision.simlingo_input_adapter")


@dataclass(frozen=True)
class SimLingo6DAdapterMetadata:
    """Metadata needed to restore per-tile outputs back to SimLingo layout."""

    layout: str
    orig_shape: Tuple[int, int, int, int, int, int]
    batch_size: int
    time_steps: int
    num_tiles: int
    channels: int
    height: int
    width: int

    @property
    def flat_batch_size(self) -> int:
        return self.batch_size * self.time_steps * self.num_tiles

    def as_dict(self) -> Dict[str, Any]:
        return {
            "layout": self.layout,
            "orig_shape": list(self.orig_shape),
            "batch_size": self.batch_size,
            "time_steps": self.time_steps,
            "num_tiles": self.num_tiles,
            "channels": self.channels,
            "height": self.height,
            "width": self.width,
            "flat_batch_size": self.flat_batch_size,
        }


def _validate_6d_shape(
    pixel_values: Any,
    *,
    expected_t: Optional[int] = 1,
    allow_t_gt_1: bool = False,
) -> SimLingo6DAdapterMetadata:
    _require_torch()
    if not isinstance(pixel_values, torch.Tensor):
        raise TypeError(f"pixel_values must be a torch.Tensor, got {type(pixel_values).__name__}")
    if pixel_values.ndim != 6:
        raise ValueError(
            "SimLingo 6D adapter expects pixel_values with rank 6 "
            f"[BS,T,NP,C,H,W]; got shape {tuple(pixel_values.shape)} (ndim={pixel_values.ndim})"
        )

    bs, t, npatches, c, h, w = (int(x) for x in pixel_values.shape)
    if bs <= 0 or t <= 0 or npatches <= 0 or c <= 0 or h <= 0 or w <= 0:
        raise ValueError(
            "All SimLingo 6D dimensions must be positive; "
            f"got shape {tuple(pixel_values.shape)}"
        )

    if expected_t is not None and t != int(expected_t):
        if not (allow_t_gt_1 and t > 0):
            raise ValueError(
                f"Unsupported temporal dimension T={t}; expected T={int(expected_t)} "
                "for current SimLingo path. Set allow_t_gt_1=True only for explicitly "
                "validated temporal support."
            )
        # allow_t_gt_1 explicitly requested: keep going but still require positive T.
        if t != int(expected_t):
            # Explicitly allowed non-default T; no silent remap.
            pass

    if expected_t is None and not allow_t_gt_1 and t != 1:
        # Defensive: callers that omit expected_t still must not silently accept T>1.
        raise ValueError(
            f"Unsupported temporal dimension T={t}; current SimLingo path requires T==1."
        )

    return SimLingo6DAdapterMetadata(
        layout=SIMLINGO_6D_LAYOUT,
        orig_shape=(bs, t, npatches, c, h, w),
        batch_size=bs,
        time_steps=t,
        num_tiles=npatches,
        channels=c,
        height=h,
        width=w,
    )


def adapt_simlingo_6d_to_tile_batch(
    pixel_values: Any,
    *,
    expected_t: Optional[int] = 1,
    allow_t_gt_1: bool = False,
) -> Tuple[Any, SimLingo6DAdapterMetadata]:
    """Adapt SimLingo 6D camera tiles to an independent per-tile batch.

    Input:  [BS, T, NP, C, H, W]
    Output: [BS*T*NP, C, H, W] (default T==1 => [BS*NP, C, H, W])

    Ordering is preserved as BS-major, then T, then NP (row-major flattening of the
    leading three dimensions), matching the semantics of SimLingo's existing
    `view(BS,NP,C,H,W)` then `reshape(BS*NP,C,H,W)` after T==1 assertion.
    No tile concatenation is performed.
    """
    meta = _validate_6d_shape(pixel_values, expected_t=expected_t, allow_t_gt_1=allow_t_gt_1)

    # Preserve BS/T/NP ordering; only flatten independent tile instances into batch.
    tiles = pixel_values.reshape(
        meta.batch_size * meta.time_steps * meta.num_tiles,
        meta.channels,
        meta.height,
        meta.width,
    )
    return tiles, meta


def restore_tile_batch_to_simlingo(
    tile_features: Any,
    meta: SimLingo6DAdapterMetadata,
    *,
    merge_time_and_tiles: bool = False,
) -> Any:
    """Restore per-tile outputs to SimLingo batch/tile layout.

    Args:
        tile_features: tensor whose leading dimension is BS*T*NP.
        meta: metadata from `adapt_simlingo_6d_to_tile_batch`.
        merge_time_and_tiles: if True, returns [BS, T*NP, ...]; if False returns
            [BS, T, NP, ...]. Default False preserves explicit dimensions.

    Returns:
        Tensor with restored leading dimensions and unchanged trailing feature dims.
    """
    _require_torch()
    if not isinstance(tile_features, torch.Tensor):
        raise TypeError(f"tile_features must be a torch.Tensor, got {type(tile_features).__name__}")
    if not isinstance(meta, SimLingo6DAdapterMetadata):
        raise TypeError(f"meta must be SimLingo6DAdapterMetadata, got {type(meta).__name__}")
    if tile_features.ndim < 1:
        raise ValueError("tile_features must have at least 1 dimension")

    expected = meta.flat_batch_size
    if int(tile_features.shape[0]) != expected:
        raise ValueError(
            "Cannot restore tile features: leading dimension does not match BS*T*NP. "
            f"Expected {expected} from meta {meta.as_dict()}, got shape {tuple(tile_features.shape)}"
        )

    tail = tuple(int(x) for x in tile_features.shape[1:])
    restored = tile_features.reshape((meta.batch_size, meta.time_steps, meta.num_tiles) + tail)
    if merge_time_and_tiles:
        return restored.reshape((meta.batch_size, meta.time_steps * meta.num_tiles) + tail)
    return restored


def validate_simlingo_6d_contract(
    pixel_values: Any,
    *,
    expected_t: Optional[int] = 1,
    allow_t_gt_1: bool = False,
) -> Dict[str, Any]:
    """Validate and return a small contract summary (no reshaping side effects)."""
    meta = _validate_6d_shape(pixel_values, expected_t=expected_t, allow_t_gt_1=allow_t_gt_1)
    return meta.as_dict()
