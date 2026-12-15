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


def _cuda_mem_snapshot() -> dict:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def main() -> int:
    print(f"torch.__version__={torch.__version__}")
    print(f"torch.cuda.is_available()={torch.cuda.is_available()}")
    print(f"torch.cuda.device_count()={torch.cuda.device_count()}")
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        print(f"torch.cuda.get_device_name(0)={torch.cuda.get_device_name(0)}")
    print("NOTE=If cudart_stub.cc warns 'Could not find cuda drivers', preserve that warning; PyTorch tensor/device assertions and cuda.synchronize() below are the decisive execution evidence.")

    requested = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA_UNAVAILABLE=1")
        print("VALIDATION_FAILED")
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False; do not label as GPU validation")

    device = torch.device(requested)
    cuda_requested = device.type == "cuda"
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16 if device.type == "cuda" else torch.float32
    print(f"model={MODEL_ID} device={device} dtype={dtype} cuda_requested={cuda_requested}")

    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, config=cfg, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)
    vm = model.vision_model
    src = vm.embeddings
    embedder = InternViTMultiScalePatchEmbedder(src, supported_patch_sizes=(14, 28, 56)).to(device)

    # After model loading: prove vision-model parameter device (not just requested device).
    vm_param = next(vm.parameters())
    print(f"vision_model_param_device={vm_param.device}")
    print(f"vision_model_param_dtype={vm_param.dtype}")
    if cuda_requested:
        assert torch.cuda.is_available(), "CUDA requested but torch.cuda.is_available() is False"
        assert vm_param.is_cuda, f"Expected vision_model parameter on CUDA, got {vm_param.device}"
        # Also ensure no accidental CPU parameter on the vision model.
        bad = [(n, p.device) for n, p in vm.named_parameters() if not p.is_cuda]
        assert not bad, f"Found non-CUDA vision_model parameters: {bad[:5]}"
        torch.cuda.synchronize(device)

    results = {
        "cuda_requested": cuda_requested,
        "torch_cuda_available": torch.cuda.is_available(),
        "vision_model_param_device": str(vm_param.device),
        "vision_model_param_dtype": str(vm_param.dtype),
    }

    # 1) Dense encoder equivalence (reuse same loaded model).
    # Build dense 14 embeddings via original embeddings module, then compare:
    # - direct vision_model(pixel_embeds=emb) vs per-sample fallback helper.
    pixel_values = torch.randn(2, 3, 448, 448, device=device, dtype=dtype)
    with torch.no_grad():
        emb = src(pixel_values.to(dtype=src.patch_embedding.weight.dtype))
        # Before dense forward: prove inputs are on CUDA when CUDA requested.
        print(f"dense_input_pixel_values_device={pixel_values.device} dtype={pixel_values.dtype}")
        print(f"dense_input_embeddings_device={emb.device} dtype={emb.dtype} shape={tuple(emb.shape)}")
        if cuda_requested:
            assert pixel_values.is_cuda, f"pixel_values must be CUDA when DEVICE=cuda, got {pixel_values.device}"
            assert emb.is_cuda, f"embeddings must be CUDA when DEVICE=cuda, got {emb.device}"
            torch.cuda.reset_peak_memory_stats(device)
            mem_before_dense = _cuda_mem_snapshot()
        direct = vm(pixel_values=None, pixel_embeds=emb, output_hidden_states=False, return_dict=True).last_hidden_state
        cls_list, spatial_list = run_internvit_encoder_persample(vm, [emb[0:1], emb[1:2]], select_layer=int(getattr(model, "select_layer", -1)))
        # cls_list items: [1,D], spatial_list items: [1,N,D]
        assert all(c.ndim == 2 and c.shape[0] == 1 for c in cls_list)
        assert all(s.ndim == 3 and s.shape[0] == 1 for s in spatial_list)
        fallback = torch.cat([torch.cat([c.unsqueeze(1), s], dim=1) for c, s in zip(cls_list, spatial_list)], dim=0)
        if cuda_requested:
            torch.cuda.synchronize(device)
            mem_after_dense = _cuda_mem_snapshot()
            print(f"dense_forward_mem_before={mem_before_dense}")
            print(f"dense_forward_mem_after={mem_after_dense}")
            # After dense forward: prove outputs are CUDA tensors produced by executed forward.
            assert direct.is_cuda, f"direct output must be CUDA, got {direct.device}"
            assert fallback.is_cuda, f"fallback output must be CUDA, got {fallback.device}"
            assert all(c.is_cuda for c in cls_list), "dense fallback cls outputs must be CUDA"
            assert all(s.is_cuda for s in spatial_list), "dense fallback spatial outputs must be CUDA"
            results["dense_forward_mem_before"] = mem_before_dense
            results["dense_forward_mem_after"] = mem_after_dense
    max_abs = _max_abs(direct, fallback)
    print({"dense_encoder_equivalence_max_abs": max_abs, "shape": list(direct.shape), "direct_device": str(direct.device), "fallback_device": str(fallback.device)})
    results["dense_encoder_equivalence_max_abs"] = max_abs
    results["dense_direct_device"] = str(direct.device)
    results["dense_fallback_device"] = str(fallback.device)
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
    # Before sparse forward: prove sparse inputs and pos/selected embeddings are CUDA when requested.
    print(f"sparse_selected_patch_device={selected_patch.device} sparse_emb_device={sparse_emb.device}")
    print(f"sparse_cls_pos_device={cls_pos.device} pos14_device={pos_by_ps[14].device} pos28_device={pos_by_ps[28].device} pos56_device={pos_by_ps[56].device}")
    if cuda_requested:
        assert selected_patch.is_cuda, f"selected_patch must be CUDA, got {selected_patch.device}"
        assert sparse_emb.is_cuda, f"sparse_emb must be CUDA, got {sparse_emb.device}"
        assert cls_pos.is_cuda and all(v.is_cuda for v in pos_by_ps.values()), "positional embeddings must be CUDA"
        torch.cuda.reset_peak_memory_stats(device)
        mem_before_sparse = _cuda_mem_snapshot()
    with torch.no_grad():
        cls_list, spatial_list = run_internvit_encoder_persample(vm, [sparse_emb], select_layer=int(getattr(model, "select_layer", -1)))
    hs = spatial_list[0]
    if cuda_requested:
        torch.cuda.synchronize(device)
        mem_after_sparse = _cuda_mem_snapshot()
        print(f"sparse_forward_mem_before={mem_before_sparse}")
        print(f"sparse_forward_mem_after={mem_after_sparse}")
        # After sparse forward: prove outputs are CUDA tensors produced by executed forward.
        assert cls_list[0].is_cuda, f"sparse cls output must be CUDA, got {cls_list[0].device}"
        assert hs.is_cuda, f"sparse spatial output must be CUDA, got {hs.device}"
        results["sparse_forward_mem_before"] = mem_before_sparse
        results["sparse_forward_mem_after"] = mem_after_sparse
    print({"sparse_forward_shape": list(hs.shape), "finite": bool(torch.isfinite(hs).all()), "cls_device": str(cls_list[0].device), "spatial_device": str(hs.device)})
    results["sparse_forward_shape"] = list(hs.shape)
    results["sparse_cls_device"] = str(cls_list[0].device)
    results["sparse_spatial_device"] = str(hs.device)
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

    # Final status must distinguish real CUDA execution evidence from CPU-only validation.
    if cuda_requested:
        # Re-check decisive evidence before claiming CUDA execution.
        assert vm_param.is_cuda
        assert direct.is_cuda and fallback.is_cuda
        assert hs.is_cuda and cls_list[0].is_cuda
        results["cuda_execution_verified"] = True
        print("CUDA_EXECUTION_VERIFIED")
        print("RESULTS_JSON=" + json.dumps(results))
        print("M2_SPARSE_ENCODER_KAGGLE_VALIDATION=PASS")
        return 0

    results["cuda_execution_verified"] = False
    print("CPU_VALIDATION_ONLY")
    print("RESULTS_JSON=" + json.dumps(results))
    print("M2_SPARSE_ENCODER_KAGGLE_VALIDATION=PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print("VALIDATION_FAILED")
        raise
