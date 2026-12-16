#!/usr/bin/env python3
"""Kaggle/GPU validation for M2 Batch 1 multi-scale InternViT embeddings.

Validates `InternViTMultiScalePatchEmbedder` against the REAL pretrained
OpenGVLab/InternVL2-1B original embeddings/modules.

What this validates (Batch 1 only):
- 14x14 patch+CLS+pos embedding equivalence vs original InternVisionEmbeddings
- 14x14 equivalence vs DenseInternViTReference embeddings
- 28x28 / 56x56 weight-resampled conv equivalence to averaging original 14x14
  patch-embed outputs over 2x2 / 4x4 fine-patch regions (exact linear derivation)
- CLS token + positional embedding shape/alignment for all scales
- batch>1 and multiple runtime tile counts
- dtype/device preservation
- no NaN/Inf

No random-weight fallback. No synthetic model fallback.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from transformers import AutoConfig, AutoModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesplit.vision.dense_internvit_reference import DenseInternViTReference, flatten_tiles  # noqa: E402
from drivesplit.vision.multiscale_embeddings import (  # noqa: E402
    InternViTMultiScalePatchEmbedder,
    resample_patch_embed_conv,
)

SIMLINGO_UPSTREAM_COMMIT = "743b243afd6cf5ff51b9fa1f8cac86f22d569684"
DEFAULT_MODEL_ID = "OpenGVLab/InternVL2-1B"


@dataclass
class Check:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    device: str
    max_abs_err: float
    max_rel_err: float
    atol: float
    rtol: float
    passed: bool


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16, "float32": torch.float32, "fp32": torch.float32}
    if name.lower() not in mapping:
        raise ValueError(f"Unsupported DTYPE={name}")
    return mapping[name.lower()]


def _default_dtype(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype in (torch.float16, torch.bfloat16):
        return 2e-2, 2e-2
    return 1e-5, 1e-5


def _max_abs_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    if tuple(a.shape) != tuple(b.shape):
        raise AssertionError(f"Shape mismatch {tuple(a.shape)} != {tuple(b.shape)}")
    diff = (a.detach().float() - b.detach().float()).abs()
    max_abs = float(diff.max().item())
    max_rel = float((diff / b.detach().float().abs().max().clamp_min(1e-12)).max().item())
    return max_abs, max_rel


def _record(name: str, actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float) -> Check:
    if actual.dtype != expected.dtype:
        raise AssertionError(f"{name}: dtype mismatch {actual.dtype} != {expected.dtype}")
    if str(actual.device) != str(expected.device):
        raise AssertionError(f"{name}: device mismatch {actual.device} != {expected.device}")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError(f"{name}: NaN/Inf detected")
    max_abs, max_rel = _max_abs_rel(actual, expected)
    passed = (max_abs <= atol) or (max_rel <= rtol)
    print(f"[{name}] shape={tuple(actual.shape)} dtype={actual.dtype} device={actual.device} max_abs={max_abs:.6e} max_rel={max_rel:.6e} pass={passed}")
    if not passed:
        raise AssertionError(name)
    return Check(name, tuple(actual.shape), str(actual.dtype), str(actual.device), max_abs, max_rel, atol, rtol, passed)


def _avg_fine_patch_embeds(pixel_values: torch.Tensor, fine_conv: torch.nn.Conv2d, fine_patch: int, coarse_patch: int) -> torch.Tensor:
    out = fine_conv(pixel_values.to(dtype=fine_conv.weight.dtype))
    b, d, gh, gw = out.shape
    scale = coarse_patch // fine_patch
    out = out.view(b, d, gh // scale, scale, gw // scale, scale).mean(dim=(3, 5))
    return out.flatten(2).transpose(1, 2)


def _manual_pos_full(source_embeddings: Any, h: int, w: int, dtype: torch.dtype) -> torch.Tensor:
    """Return full [CLS + spatial] positional embedding, shape (1, 1+H*W, C)."""
    pos = torch.cat([
        source_embeddings.position_embedding[:, :1, :],
        source_embeddings._get_pos_embed(source_embeddings.position_embedding[:, 1:, :], h, w),
    ], dim=1)
    return pos.to(dtype)


def main() -> int:
    model_id = os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
    device = torch.device(os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    dtype = _dtype_from_name(os.environ["DTYPE"]) if "DTYPE" in os.environ else _default_dtype(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    print(f"repo={REPO_ROOT}")
    print(f"model={model_id} device={device} dtype={dtype}")
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_id, config=cfg, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)
    for attr in ("vision_model", "extract_feature"):
        if not hasattr(model, attr):
            raise TypeError(f"Unexpected model type: missing {attr}")
    if not hasattr(model.vision_model, "embeddings"):
        raise TypeError("vision_model missing embeddings")

    src = model.vision_model.embeddings
    ref = DenseInternViTReference.from_internvl_chat_model(model)
    ms = InternViTMultiScalePatchEmbedder(src, supported_patch_sizes=(14, 28, 56))
    ms.to(device=device)

    provenance = {
        "simlingo_upstream_commit": SIMLINGO_UPSTREAM_COMMIT,
        "model_id": model_id,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "timm": __import__("timm").__version__,
        "einops": __import__("einops").__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "device": str(device),
        "dtype": str(dtype),
        "model_dtype": str(next(model.parameters()).dtype),
        "vision_hidden_size": model.config.vision_config.hidden_size,
        "vision_patch_size": model.config.vision_config.patch_size,
        "vision_image_size": model.config.vision_config.image_size,
    }
    print("=== PROVENANCE ===")
    print(json.dumps(provenance, indent=2, sort_keys=True))

    atol, rtol = _tol(dtype)
    g = torch.Generator(device="cpu").manual_seed(0)
    cases = {
        "one_tile_B1": torch.randn((1, 3, 448, 448), generator=g, dtype=torch.float32).to(device=device, dtype=dtype),
        "two_tiles_flat_B2": torch.randn((2, 3, 448, 448), generator=g, dtype=torch.float32).to(device=device, dtype=dtype),
        "batch2_one_tile_5d": torch.randn((2, 1, 3, 448, 448), generator=g, dtype=torch.float32).to(device=device, dtype=dtype),
        "batch2_two_tiles_5d": torch.randn((2, 2, 3, 448, 448), generator=g, dtype=torch.float32).to(device=device, dtype=dtype),
    }

    results = []
    for case_name, pixel_values in cases.items():
        tiles, bsz, ntiles = flatten_tiles(pixel_values)
        print(f"\n=== CASE {case_name} input={tuple(pixel_values.shape)} tiles={tuple(tiles.shape)} bsz={bsz} ntiles={ntiles} ===")
        checks = []

        # 14x14 equivalence vs original embeddings and dense reference.
        out14 = ms.forward_embeddings(tiles, patch_size=14)
        orig14 = src(tiles)
        ref_out = ref.forward_tiles(tiles, require_mlp1=True)
        checks.append(asdict(_record("p14_embeddings_vs_original", out14.embeddings, orig14, atol, rtol)))
        checks.append(asdict(_record("p14_embeddings_vs_dense_reference", out14.embeddings, ref_out.embeddings, atol, rtol)))
        checks.append(asdict(_record("p14_patch_embeds_vs_dense_reference", out14.patch_embeds, ref_out.patch_embeds, atol, rtol)))
        assert out14.grid_hw == (32, 32)
        assert out14.embeddings.shape[1:] == (1025, 1024)

        # Weight-transform equivalence (28/56) vs average of fine patch embed outputs.
        fine_conv = src.patch_embedding
        coarse_manual = _avg_fine_patch_embeds(tiles, fine_conv, fine_patch=14, coarse_patch=28)
        super_manual = _avg_fine_patch_embeds(tiles, fine_conv, fine_patch=14, coarse_patch=56)
        out28 = ms.forward_embeddings(tiles, patch_size=28)
        out56 = ms.forward_embeddings(tiles, patch_size=56)
        checks.append(asdict(_record("p28_patch_embeds_vs_avg_fine", out28.patch_embeds, coarse_manual, atol, rtol)))
        checks.append(asdict(_record("p56_patch_embeds_vs_avg_fine", out56.patch_embeds, super_manual, atol, rtol)))
        assert out28.grid_hw == (16, 16) and out28.embeddings.shape[1:] == (257, 1024)
        assert out56.grid_hw == (8, 8) and out56.embeddings.shape[1:] == (65, 1024)

        # CLS + pos alignment for all scales.
        # CLS check: first token = CLS embedding + CLS positional embedding.
        cls_plus_pos = src.class_embedding.expand(tiles.shape[0], 1, -1).to(out14.embeddings.dtype) + src.position_embedding[:, :1, :].to(out14.embeddings.dtype)
        for name, out, gh, gw in [("p14", out14, 32, 32), ("p28", out28, 16, 16), ("p56", out56, 8, 8)]:
            checks.append(asdict(_record(f"{name}_cls_pos", out.embeddings[:, :1, :], cls_plus_pos, atol, rtol)))
            # Spatial-only positional grid (exclude CLS pos at index 0).
            pos_full = _manual_pos_full(src, gh, gw, out.embeddings.dtype)  # (1, 1+H*W, C)
            pos_spatial = pos_full[:, 1:, :]  # (1, H*W, C)
            # Positional embeddings are shared across batch; expand expected to match actual batch.
            pos_spatial = pos_spatial.expand(out.embeddings.shape[0], -1, -1)
            checks.append(asdict(_record(f"{name}_spatial_pos_alignment", out.embeddings[:, 1:, :] - out.patch_embeds, pos_spatial, atol, rtol)))

        results.append({"case": case_name, "input_shape": list(pixel_values.shape), "tiles_shape": list(tiles.shape), "checks": checks})

    # Missing-source failure behavior (local, no model download)
    try:
        InternViTMultiScalePatchEmbedder(object())
        raise AssertionError("Expected TypeError for invalid source_embeddings")
    except TypeError:
        print("[missing_source_check] PASS")

    print("\n=== SUMMARY ===")
    print(json.dumps({"all_passed": True, "num_cases": len(results)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
