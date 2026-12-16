#!/usr/bin/env python3
"""Colab/GPU validation for M2 DenseInternViTReference (Phase 1 only).

This script is intentionally SEPARATE from lightweight pytest tests because it
requires downloading/loading the real pretrained InternVL2-1B model.

It validates the M2 dense reference wrapper against the ORIGINAL InternVL2
implementation:
- original `InternVLChatModel.extract_feature(...)` (official reference)
- explicit upstream stage decomposition using the same original modules

NO random-weight fallback. NO synthetic/test-double model fallback.
If pretrained model/code cannot be loaded, the script fails loudly.

Upstream contract reference:
- SimLingo commit: 743b243afd6cf5ff51b9fa1f8cac86f22d569684
- HF model: OpenGVLab/InternVL2-1B (trust_remote_code=True)

Prerequisites (Colab / GPU machine):
  pip install -U transformers timm einops accelerate safetensors huggingface_hub

Expected repo layout:
  /content/Carla-Draft/   (or another repo root containing this script)
    drivesplit/vision/dense_internvit_reference.py
    scripts/validate_m2_dense_internvit_reference_colab.py

Run (from repo root):
  python scripts/validate_m2_dense_internvit_reference_colab.py

Optional env vars:
  MODEL_ID=OpenGVLab/InternVL2-1B
  DTYPE=bfloat16|float16|float32   (default: bfloat16 on CUDA else float32)
  DEVICE=cuda|cpu                  (default: cuda if available else cpu)
"""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import torch
from transformers import AutoConfig, AutoModel

# Ensure repo root is importable when run as `python scripts/...py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesplit.vision.dense_internvit_reference import (  # noqa: E402
    DenseInternViTReference,
    flatten_tiles,
)


SIMLINGO_UPSTREAM_COMMIT = "743b243afd6cf5ff51b9fa1f8cac86f22d569684"
DEFAULT_MODEL_ID = "OpenGVLab/InternVL2-1B"


@dataclass
class CaseResult:
    name: str
    input_shape: Tuple[int, ...]
    tiles_shape: Tuple[int, ...]
    batch_size: int
    num_tiles: int
    dtype: str
    device: str
    checks: Dict[str, Dict[str, Any]]


def _dtype_from_name(name: str) -> torch.dtype:
    name = name.lower().strip()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported DTYPE={name!r}. Use one of: {sorted(mapping)}")
    return mapping[name]


def _default_dtype(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def _tol_for_dtype(dtype: torch.dtype) -> tuple[float, float]:
    # These are validation tolerances for numerical comparison, not training tolerances.
    # bf16/fp16 have lower mantissa precision; fp32 should be much tighter.
    if dtype in (torch.float16, torch.bfloat16):
        return 2e-2, 2e-2
    if dtype == torch.float32:
        return 1e-5, 1e-5
    return 1e-4, 1e-4


def _max_abs_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    if a.shape != b.shape:
        raise AssertionError(f"Shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    diff = (a.detach().float() - b.detach().float()).abs()
    max_abs = float(diff.max().item())
    denom = b.detach().float().abs().max().clamp_min(1e-12)
    max_rel = float((diff / denom).max().item())
    return max_abs, max_rel


def _check_tensor(name: str, actual: torch.Tensor, expected: torch.Tensor, *, atol: float, rtol: float) -> Dict[str, Any]:
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        raise TypeError(f"{name}: expected torch.Tensor comparison, got {type(actual)} vs {type(expected)}")
    if tuple(actual.shape) != tuple(expected.shape):
        raise AssertionError(f"{name}: shape mismatch {tuple(actual.shape)} != {tuple(expected.shape)}")
    if actual.dtype != expected.dtype:
        # Dtype mismatch is a real integration issue; report loudly.
        raise AssertionError(f"{name}: dtype mismatch {actual.dtype} != {expected.dtype}")
    if str(actual.device) != str(expected.device):
        raise AssertionError(f"{name}: device mismatch {actual.device} != {expected.device}")
    if not torch.isfinite(actual).all():
        raise AssertionError(f"{name}: actual contains NaN/Inf")
    if not torch.isfinite(expected).all():
        raise AssertionError(f"{name}: expected contains NaN/Inf")

    max_abs, max_rel = _max_abs_rel(actual, expected)
    passed = (max_abs <= atol) or (max_rel <= rtol)
    result = {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "device": str(actual.device),
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "atol": atol,
        "rtol": rtol,
        "pass": passed,
    }
    print(
        f"[{name}] shape={tuple(actual.shape)} dtype={actual.dtype} device={actual.device} "
        f"max_abs={max_abs:.6e} max_rel={max_rel:.6e} pass={passed}"
    )
    if not passed:
        raise AssertionError(
            f"{name} mismatch: max_abs={max_abs:.6e} (atol={atol}) max_rel={max_rel:.6e} (rtol={rtol})"
        )
    return result


def _upstream_stage_reference(chat_model: Any, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Independent stage decomposition using ORIGINAL InternVL2 modules.

    This mirrors `InternVLChatModel.extract_feature` but keeps intermediates.
    It uses the original model's own modules/attributes (no random substitutes).
    """
    # Official select_layer behavior (same as extract_feature)
    if chat_model.select_layer == -1:
        vit_out = chat_model.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=False,
            return_dict=True,
        ).last_hidden_state
    else:
        vit_out = chat_model.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states[chat_model.select_layer]

    spatial = vit_out[:, 1:, :]
    h = w = int(spatial.shape[1] ** 0.5)
    spatial_grid = spatial.reshape(spatial.shape[0], h, w, -1)
    pixel_shuffled = chat_model.pixel_shuffle(spatial_grid, scale_factor=chat_model.downsample_ratio)
    pixel_shuffled_tokens = pixel_shuffled.reshape(pixel_shuffled.shape[0], -1, pixel_shuffled.shape[-1])
    projected = chat_model.mlp1(pixel_shuffled_tokens)
    return {
        "vit_last_hidden_state": vit_out,
        "spatial_tokens": spatial,
        "spatial_grid": spatial_grid,
        "pixel_shuffled": pixel_shuffled,
        "pixel_shuffled_tokens": pixel_shuffled_tokens,
        "projected_tokens": projected,
    }


def _make_cases(*, batch_dtype: torch.dtype, device: torch.device) -> Dict[str, torch.Tensor]:
    # Preprocessed InternVL2 tile tensors (B,C,H,W) / (B,NP,C,H,W). No raw image preprocessing.
    g = torch.Generator(device="cpu")
    g.manual_seed(0)
    def rand(shape: Tuple[int, ...]) -> torch.Tensor:
        return torch.randn(*shape, generator=g, device="cpu", dtype=torch.float32).to(device=device, dtype=batch_dtype)

    return {
        "one_tile_B1": rand((1, 3, 448, 448)),
        "two_tiles_B1_as_flattened_tiles": rand((2, 3, 448, 448)),  # two runtime tiles
        "batch2_one_tile_each_5d": rand((2, 1, 3, 448, 448)),
        "batch2_two_tiles_5d": rand((2, 2, 3, 448, 448)),
        "batch1_three_tiles_5d_runtime_variation": rand((1, 3, 3, 448, 448)),
    }


def _load_original_model(model_id: str, dtype: torch.dtype, device: torch.device) -> Any:
    # This must use real pretrained weights. No random init / no fallback.
    print(f"Loading config: {model_id}")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    print(f"Loading pretrained model: {model_id} (dtype={dtype}, device={device})")
    model = AutoModel.from_pretrained(
        model_id,
        config=config,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(device)
    # Basic sanity checks to ensure this is the expected InternVL chat model.
    for attr in ("extract_feature", "vision_model", "mlp1", "select_layer", "downsample_ratio", "ps_version"):
        if not hasattr(model, attr):
            raise TypeError(f"Loaded model missing required attribute {attr!r}; got {type(model)}")
    return model


def _print_provenance(model_id: str, model: Any, device: torch.device) -> None:
    cfg = model.config
    vision_cfg = getattr(cfg, "vision_config", None)
    llm_cfg = getattr(cfg, "llm_config", None)
    info = {
        "simlingo_upstream_commit": SIMLINGO_UPSTREAM_COMMIT,
        "model_id": model_id,
        "device": str(device),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "timm_version": __import__("timm").__version__,
        "einops_version": __import__("einops").__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "model_dtype": str(next(model.parameters()).dtype),
        "model_select_layer": getattr(model, "select_layer", None),
        "model_downsample_ratio": getattr(model, "downsample_ratio", None),
        "model_ps_version": getattr(model, "ps_version", None),
        "model_num_image_token": getattr(model, "num_image_token", None),
        "vision_image_size": getattr(vision_cfg, "image_size", None),
        "vision_patch_size": getattr(vision_cfg, "patch_size", None),
        "vision_hidden_size": getattr(vision_cfg, "hidden_size", None),
        "llm_hidden_size": getattr(llm_cfg, "hidden_size", None),
    }
    print("=== PROVENANCE ===")
    print(json.dumps(info, indent=2, sort_keys=True))


@torch.no_grad()
def run_case(name: str, pixel_values: torch.Tensor, model: Any, ref: DenseInternViTReference) -> CaseResult:
    tiles, bsz, n_tiles = flatten_tiles(pixel_values)
    atol, rtol = _tol_for_dtype(tiles.dtype)
    print(f"\n=== CASE: {name} ===")
    print(f"input_shape={tuple(pixel_values.shape)} tiles_shape={tuple(tiles.shape)} bsz={bsz} n_tiles={n_tiles}")

    # Reference outputs (wrapper) - reuses original modules.
    out = ref.forward_tiles(tiles, require_mlp1=True)

    # Independent/original references.
    official_projected = model.extract_feature(tiles)
    stages = _upstream_stage_reference(model, tiles)

    # Embedding-level references using original embeddings module directly.
    emb_direct = model.vision_model.embeddings(tiles)
    patch_direct = model.vision_model.embeddings.patch_embedding(tiles.to(dtype=model.vision_model.embeddings.patch_embedding.weight.dtype))
    patch_direct = patch_direct.flatten(2).transpose(1, 2)

    checks: Dict[str, Dict[str, Any]] = {}
    checks["patch_embeddings"] = _check_tensor("patch_embeddings", out.patch_embeds, patch_direct, atol=atol, rtol=rtol)
    checks["embeddings_cls_pos"] = _check_tensor("embeddings_cls_pos", out.embeddings, emb_direct, atol=atol, rtol=rtol)
    checks["vit_last_hidden_state"] = _check_tensor("vit_last_hidden_state", out.vit_last_hidden_state, stages["vit_last_hidden_state"], atol=atol, rtol=rtol)
    checks["spatial_tokens"] = _check_tensor("spatial_tokens", out.spatial_tokens, stages["spatial_tokens"], atol=atol, rtol=rtol)
    checks["spatial_grid"] = _check_tensor("spatial_grid", out.spatial_grid, stages["spatial_grid"], atol=atol, rtol=rtol)
    checks["pixel_shuffled"] = _check_tensor("pixel_shuffled", out.pixel_shuffled, stages["pixel_shuffled"], atol=atol, rtol=rtol)
    checks["pixel_shuffled_tokens"] = _check_tensor("pixel_shuffled_tokens", out.pixel_shuffled_tokens, stages["pixel_shuffled_tokens"], atol=atol, rtol=rtol)
    checks["projected_tokens_vs_upstream_stages"] = _check_tensor(
        "projected_tokens_vs_upstream_stages", out.projected_tokens, stages["projected_tokens"], atol=atol, rtol=rtol
    )
    checks["projected_tokens_vs_official_extract_feature"] = _check_tensor(
        "projected_tokens_vs_official_extract_feature", out.projected_tokens, official_projected, atol=atol, rtol=rtol
    )

    # Shape sanity checks (InternVL2-1B contract; fail loudly if unexpected).
    assert out.embeddings.shape[1:] == (1025, 1024), out.embeddings.shape
    assert out.spatial_tokens.shape[1:] == (1024, 1024), out.spatial_tokens.shape
    assert out.pixel_shuffled_tokens.shape[1:] == (256, 4096), out.pixel_shuffled_tokens.shape
    assert out.projected_tokens.shape[1] == 256, out.projected_tokens.shape
    assert out.projected_tokens.shape[2] == model.config.llm_config.hidden_size, out.projected_tokens.shape

    return CaseResult(
        name=name,
        input_shape=tuple(pixel_values.shape),
        tiles_shape=tuple(tiles.shape),
        batch_size=bsz,
        num_tiles=n_tiles,
        dtype=str(tiles.dtype),
        device=str(tiles.device),
        checks=checks,
    )


def main() -> int:
    model_id = os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
    device_name = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    dtype_name = os.environ.get("DTYPE")
    dtype = _dtype_from_name(dtype_name) if dtype_name else _default_dtype(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda requested but CUDA is not available.")

    print(f"Repo root: {REPO_ROOT}")
    print(f"Model: {model_id}")
    print(f"Device: {device} | dtype: {dtype}")

    model = _load_original_model(model_id=model_id, dtype=dtype, device=device)
    _print_provenance(model_id=model_id, model=model, device=device)

    ref = DenseInternViTReference.from_internvl_chat_model(model)
    # Ensure wrapper truly reuses original modules (no copied weights).
    assert ref.vision_model is model.vision_model
    assert ref.mlp1 is model.mlp1

    cases = _make_cases(batch_dtype=dtype, device=device)
    results = []
    for name, pixel_values in cases.items():
        results.append(asdict(run_case(name, pixel_values, model, ref)))

    print("\n=== SUMMARY ===")
    print(json.dumps({"all_passed": True, "num_cases": len(results), "cases": [r["name"] for r in results]}, indent=2))
    print("M2 dense reference validation PASSED against original InternVL2 pretrained model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
