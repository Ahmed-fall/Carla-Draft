"""Kaggle GPU validation for M2 sparse encoder building blocks (no FlashAttention claims).

Validates (using real pretrained InternVL2-1B, reusing one loaded model):
- Dense encoder equivalence: per-sample original vision_model fallback vs direct model output.
- Sparse positional embedding construction from original pretrained pos/cls embeddings.
- Sparse per-sample encoder forward on mixed-scale selected tokens.
- Output shapes/metadata alignment, packed boundaries, and no cross-sample leakage.

Does NOT claim FlashAttention support. Uses per-sample fallback only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesplit.vision.multiscale_embeddings import InternViTMultiScalePatchEmbedder  # noqa: E402
from drivesplit.vision.sparse_encoder import (  # noqa: E402
    build_sparse_positional_embeddings,
    can_use_dense_pixel_shuffle,
    project_sparse_tokens_guarded,
    run_internvit_encoder_persample,
)

MODEL_ID = os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B")


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def main() -> int:
    print(f"torch.__version__={torch.__version__}")
    print(f"torch.cuda.is_available()={torch.cuda.is_available()}")
    print(f"torch.cuda.device_count()={torch.cuda.device_count()}")
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        print(f"torch.cuda.get_device_name(0)={torch.cuda.get_device_name(0)}")

    requested = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA_UNAVAILABLE=1")
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False; do not label as GPU validation")

    device = torch.device(requested)
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16 if device.type == "cuda" else torch.float32
    print(f"model={MODEL_ID} device={device} dtype={dtype}")

    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, config=cfg, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)
    vm = model.vision_model
    src = vm.embeddings
    embedder = InternViTMultiScalePatchEmbedder(src, supported_patch_sizes=(14, 28, 56)).to(device)

    results = {}

    # 1) Dense encoder equivalence (reuse same loaded model).
    # Build dense 14 embeddings via original embeddings module, then compare:
    # - direct vision_model(pixel_embeds=emb) vs per-sample fallback helper.
    pixel_values = torch.randn(2, 3, 448, 448, device=device, dtype=dtype)
    with torch.no_grad():
        emb = src(pixel_values.to(dtype=src.patch_embedding.weight.dtype))
        direct = vm(pixel_values=None, pixel_embeds=emb, output_hidden_states=False, return_dict=True).last_hidden_state
        cls_list, spatial_list = run_internvit_encoder_persample(vm, [emb[0:1], emb[1:2]], select_layer=int(getattr(model, "select_layer", -1)))
        # cls_list items: [1,D], spatial_list items: [1,N,D]
        assert all(c.ndim == 2 and c.shape[0] == 1 for c in cls_list)
        assert all(s.ndim == 3 and s.shape[0] == 1 for s in spatial_list)
        fallback = torch.cat([torch.cat([c.unsqueeze(1), s], dim=1) for c, s in zip(cls_list, spatial_list)], dim=0)
    max_abs = _max_abs(direct, fallback)
    print({"dense_encoder_equivalence_max_abs": max_abs, "shape": list(direct.shape)})
    results["dense_encoder_equivalence_max_abs"] = max_abs
    assert fallback.shape == direct.shape
    assert torch.isfinite(direct).all() and torch.isfinite(fallback).all()
    assert max_abs <= (1e-3 if dtype == torch.float32 else 2e-2)

    # 2) Sparse positional embedding construction + sparse forward.
    with torch.no_grad():
        out14 = embedder.forward_embeddings(pixel_values[:1], patch_size=14)
        out28 = embedder.forward_embeddings(pixel_values[:1], patch_size=28)
        out56 = embedder.forward_embeddings(pixel_values[:1], patch_size=56)
    # Build one mixed-scale selection manually (small): one 56 + some 28 + some 14.
    # Use real per-scale patch_embeds and real pos embeddings from original modules.
    # Token coords are fine-grid (32x32 for 448/14).
    selected_patch = torch.cat([
        out56.patch_embeds[:, 0:1, :],          # 56 at (0,0)
        out28.patch_embeds[:, 2:3, :],          # 28 at fine row 0,col 4 (grid 1,0) in 16x16? use safe aligned index
        out14.patch_embeds[:, 10:11, :],        # 14 at (0,10)
    ], dim=1)
    selected_ps = torch.tensor([[56, 28, 14]], device=device)
    selected_row = torch.tensor([[0, 0, 0]], device=device)
    selected_col = torch.tensor([[0, 4, 10]], device=device)  # aligned
    # Build pos embeds by scale from original source embeddings (pretrained).
    cls_pos = src.position_embedding[:, :1, :].to(device=device, dtype=selected_patch.dtype)
    pos_by_ps = {}
    for ps, out in [(14, out14), (28, out28), (56, out56)]:
        gh, gw = out.grid_hw
        patch_pos = src._get_pos_embed(src.position_embedding[:, 1:, :], gh, gw)
        pos_by_ps[ps] = torch.cat([src.position_embedding[:, :1, :], patch_pos], dim=1).to(device=device, dtype=selected_patch.dtype)
    sparse_emb = build_sparse_positional_embeddings(
        selected_patch_embeds=selected_patch,
        selected_patch_size=selected_ps,
        selected_row=selected_row,
        selected_col=selected_col,
        pos_embed_by_patch_size=pos_by_ps,
        cls_pos_embed=cls_pos,
        grid_hw_by_patch_size={14: out14.grid_hw, 28: out28.grid_hw, 56: out56.grid_hw},
    )
    assert sparse_emb.shape == (1, 4, out14.embeddings.shape[-1])
    with torch.no_grad():
        cls_list, spatial_list = run_internvit_encoder_persample(vm, [sparse_emb], select_layer=int(getattr(model, "select_layer", -1)))
    hs = spatial_list[0]
    print({"sparse_forward_shape": list(hs.shape), "finite": bool(torch.isfinite(hs).all())})
    results["sparse_forward_shape"] = list(hs.shape)
    assert hs.shape == (1, 3, out14.embeddings.shape[-1])
    assert torch.isfinite(hs).all()

    # 3) Packed boundaries / no cross-sample leakage (per-sample fallback property).
    # Run two different samples independently and as per-sample list; results must match.
    with torch.no_grad():
        emb_a = src(pixel_values[:1].to(dtype=src.patch_embedding.weight.dtype))
        emb_b = src(pixel_values[1:2].to(dtype=src.patch_embedding.weight.dtype))
        out_a = vm(pixel_values=None, pixel_embeds=emb_a, output_hidden_states=False, return_dict=True).last_hidden_state
        out_b = vm(pixel_values=None, pixel_embeds=emb_b, output_hidden_states=False, return_dict=True).last_hidden_state
        cls_list2, spatial_list2 = run_internvit_encoder_persample(vm, [emb_a, emb_b], select_layer=int(getattr(model, "select_layer", -1)))
        # cls: [1,D], spatial: [1,N,D]
        assert cls_list2[0].ndim == 2 and spatial_list2[0].ndim == 3
        fa = torch.cat([cls_list2[0].unsqueeze(1), spatial_list2[0]], dim=1)
        fb = torch.cat([cls_list2[1].unsqueeze(1), spatial_list2[1]], dim=1)
    assert fa.shape == out_a.shape
    assert fb.shape == out_b.shape
    leak_a = _max_abs(out_a, fa)
    leak_b = _max_abs(out_b, fb)
    print({"boundary_a_max_abs": leak_a, "boundary_b_max_abs": leak_b})
    results["boundary_a_max_abs"] = leak_a
    results["boundary_b_max_abs"] = leak_b
    assert leak_a <= (1e-3 if dtype == torch.float32 else 2e-2)
    assert leak_b <= (1e-3 if dtype == torch.float32 else 2e-2)

    # 4) Dense projection guard.
    can_dense = can_use_dense_pixel_shuffle(
        token_patch_size=torch.full((1024,), 14, device=device),
        token_row=torch.arange(32, device=device).repeat_interleave(32),
        token_col=torch.arange(32, device=device).repeat(32),
        grid_hw=(32, 32),
    )
    print({"dense_projection_guard_full_grid": can_dense})
    results["dense_projection_guard_full_grid"] = can_dense
    assert can_dense is True

    print("RESULTS_JSON=" + json.dumps(results))
    print("M2_SPARSE_ENCODER_KAGGLE_VALIDATION=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
