"""Kaggle GPU validation for M2 sparse encoder + sparse projection adapter (real InternVL2-1B).

Validates the actual MultiScaleSplitVision forward path with:
- patchifier.use_pretrained_sparse_encoder = true
- patchifier.use_sparse_projection_adapter = true

Runs rho=1.0 and rho=0.70 in one execution. This is M2 vision-path validation only
(no SimLingo integration claim, no training validation).

Requirements (Kaggle / local GPU env):
- torch, transformers, and project dependencies available
- access to OpenGVLab/InternVL2-1B (or MODEL_ID override) via HuggingFace cache/network
  configured in the environment (do NOT hardcode tokens)

Environment variables:
- MODEL_ID (default: OpenGVLab/InternVL2-1B)
- DEVICE   (default: cuda if available else cpu)
- WARMUP_ITERS (default: 2)
- MEASURE_ITERS (default: 5)
- OUTPUT_JSON (optional): if set, saves complete final results JSON to this path

Input note:
- Uses SYNTHETIC RANDOM smoke-test inputs (torch.randn), NOT real driving images.
- Shape is 4D BCHW [B,3,448,448], matching the proven InternVL2/M2 embedder contract
  used by scripts/validate_m2_sparse_encoder_kaggle.py and accepted by
  MultiScaleSplitVision._prepare_image() (ndim==4 passthrough).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

try:
    import torch
except Exception as e:  # pragma: no cover
    raise SystemExit(f"Missing dependency 'torch': {e}")

try:
    from transformers import AutoConfig, AutoModel
except Exception as e:  # pragma: no cover
    raise SystemExit(f"Missing dependency 'transformers': {e}")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesplit.vision.multiscale_embeddings import InternViTMultiScalePatchEmbedder  # noqa: E402
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision  # noqa: E402


MODEL_ID = os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B")


def _cuda_mem_snapshot() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _assert_finite(name: str, t: torch.Tensor) -> None:
    if not torch.isfinite(t).all():
        bad = (~torch.isfinite(t)).sum().item()
        raise AssertionError(f"{name} contains non-finite values: count={bad}")


def _run_case(
    *,
    m2: MultiScaleSplitVision,
    images: torch.Tensor,
    rho: float,
    device: torch.device,
    warmup_iters: int,
    measure_iters: int,
    hook_state: Dict[str, Any],
) -> Dict[str, Any]:
    if warmup_iters < 0 or measure_iters < 1:
        raise ValueError("warmup_iters must be >=0 and measure_iters must be >=1")

    ego = torch.zeros(images.shape[0], 2, device=device, dtype=torch.float32)
    tps = torch.zeros(images.shape[0], 2, 2, device=device, dtype=torch.float32)

    # Warmup (not measured) - count adapter invocations separately.
    hook_state["calls"] = 0
    hook_state["records"] = []
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = m2(images, ego, tps, rho=rho)
    _sync_if_cuda(device)
    warmup_calls = int(hook_state["calls"])
    warmup_records = list(hook_state["records"])

    # Measured iterations.
    hook_state["calls"] = 0
    hook_state["records"] = []
    times_ms: List[float] = []
    last = None
    with torch.no_grad():
        for _ in range(measure_iters):
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            last = m2(images, ego, tps, rho=rho)
            _sync_if_cuda(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    assert last is not None
    measured_calls = int(hook_state["calls"])
    measured_records = list(hook_state["records"])
    out = last
    tokens = out.tokens
    area_k = out.area_k
    aux = out.aux_timing
    projected = aux.get("projected_tokens")
    cls = aux.get("cls_tokens")

    # Basic shape/contract checks
    if tokens.ndim != 3:
        raise AssertionError(f"expected stacked tokens [B,N,D], got {tuple(tokens.shape)}")
    if projected is None or not isinstance(projected, torch.Tensor):
        raise AssertionError("projected_tokens missing from aux_timing; adapter was not invoked/exposed")
    if projected.ndim != 3:
        raise AssertionError(f"expected projected_tokens [B,N,896], got {tuple(projected.shape)}")
    if cls is None or not isinstance(cls, torch.Tensor):
        raise AssertionError("cls_tokens missing from aux_timing")
    if cls.ndim != 2:
        raise AssertionError(f"expected cls_tokens [B,D], got {tuple(cls.shape)}")

    b, n, d = tokens.shape
    bp, np_, dp = projected.shape
    if bp != b or np_ != n:
        raise AssertionError(f"projected token shape mismatch: tokens={tuple(tokens.shape)} projected={tuple(projected.shape)}")
    if d != 1024:
        raise AssertionError(f"expected pre-projection dim 1024, got {d}")
    if dp != 896:
        raise AssertionError(f"expected projected dim 896, got {dp}")
    if cls.shape[0] != b or cls.shape[1] != d:
        raise AssertionError(f"cls_tokens shape mismatch: {tuple(cls.shape)} vs tokens {tuple(tokens.shape)}")

    # CLS must remain separate (not projected as spatial token)
    if projected.shape[1] != tokens.shape[1]:
        raise AssertionError("projected spatial token count differs from token count (CLS/spatial mismatch)")

    # Metadata alignment
    for k in ["token_patch_size", "token_row", "token_col", "token_height", "token_width"]:
        v = aux.get(k)
        if v is None or not isinstance(v, torch.Tensor):
            raise AssertionError(f"missing metadata tensor {k}")
        if tuple(v.shape) != tuple(area_k.shape):
            raise AssertionError(f"metadata {k} shape {tuple(v.shape)} != area_k {tuple(area_k.shape)}")
        if v.device != area_k.device:
            raise AssertionError(f"metadata {k} device {v.device} != area_k device {area_k.device}")
    if tuple(area_k.shape) != (b, n):
        raise AssertionError(f"area_k shape {tuple(area_k.shape)} != tokens batch/token {(b, n)}")

    # Finite checks
    _assert_finite("tokens", tokens)
    _assert_finite("projected_tokens", projected)
    _assert_finite("cls_tokens", cls)
    _assert_finite("area_k", area_k.float())

    # Device checks
    if device.type == "cuda":
        if not tokens.is_cuda or not projected.is_cuda or not cls.is_cuda or not area_k.is_cuda:
            raise AssertionError("expected CUDA tensors for tokens/projected/cls/area_k when running on CUDA")
        _sync_if_cuda(device)

    # Adapter invocation proof: hook counts + projection mode + numerical equality.
    mode = aux.get("projection_mode")
    if mode != "sparse_projection_adapter":
        raise AssertionError(f"expected projection_mode='sparse_projection_adapter', got {mode!r}")
    adapter = getattr(m2, "sparse_projection_adapter", None)
    if adapter is None:
        raise AssertionError("MultiScaleSplitVision.sparse_projection_adapter is missing")
    adapter_param = next(adapter.parameters())
    if device.type == "cuda" and not adapter_param.is_cuda:
        raise AssertionError(f"adapter parameter not on CUDA: {adapter_param.device}")
    if adapter_param.dtype != tokens.dtype:
        raise AssertionError(
            f"adapter dtype/device compatibility mismatch: adapter_param_dtype={adapter_param.dtype} "
            f"but spatial token dtype={tokens.dtype} (would indicate hidden integration mismatch)"
        )
    # Hook proof: adapter was called during warmup and measured forwards.
    if warmup_iters > 0 and warmup_calls != warmup_iters:
        raise AssertionError(f"expected adapter warmup calls={warmup_iters}, got {warmup_calls}")
    if measured_calls != measure_iters:
        raise AssertionError(f"expected adapter measured calls={measure_iters}, got {measured_calls}")
    # Adapter must receive only spatial tokens [B,N,1024], not CLS [B,1+N,1024].
    for rec in (warmup_records + measured_records):
        in_shape = rec["input_shape"]
        if len(in_shape) != 3:
            raise AssertionError(f"adapter input must be rank-3 [B,N,D], got {in_shape}")
        if in_shape[0] != b or in_shape[1] != n or in_shape[2] != d:
            raise AssertionError(
                f"adapter input shape {in_shape} != spatial tokens shape {(b, n, d)}; "
                f"CLS may have been included or wrong tensor passed"
            )
        if rec["input_dtype"] != str(tokens.dtype):
            raise AssertionError(f"adapter input dtype {rec['input_dtype']} != tokens dtype {tokens.dtype}")

    with torch.no_grad():
        expected = adapter(tokens)
    max_abs = float((projected - expected).abs().max().item())
    if max_abs > 1e-4:
        raise AssertionError(f"projected_tokens do not match adapter(tokens) (max_abs={max_abs})")

    num_tokens_per_sample = aux.get("num_tokens_per_sample")
    if not isinstance(num_tokens_per_sample, list) or len(num_tokens_per_sample) != b:
        raise AssertionError("num_tokens_per_sample missing/invalid")

    return {
        "rho_requested": float(rho),
        "rho_target_aux": float(aux.get("target_rho")) if aux.get("target_rho") is not None else None,
        "effective_rho": float(aux.get("effective_rho")) if aux.get("effective_rho") is not None else None,
        "num_tokens": int(n),
        "num_tokens_per_sample": [int(x) for x in num_tokens_per_sample],
        "tokens_shape": list(tokens.shape),
        "projected_tokens_shape": list(projected.shape),
        "cls_tokens_shape": list(cls.shape),
        "area_k_shape": list(area_k.shape),
        "projection_mode": mode,
        "encoder_fallback": aux.get("encoder_fallback"),
        "flash_attention": bool(aux.get("flash_attention", False)),
        "tokens_device": str(tokens.device),
        "projected_tokens_device": str(projected.device),
        "cls_tokens_device": str(cls.device),
        "adapter_param_device": str(adapter_param.device),
        "adapter_param_dtype": str(adapter_param.dtype),
        "adapter_matches_projected_max_abs": max_abs,
        "adapter_invocations_warmup": warmup_calls,
        "adapter_invocations_measured": measured_calls,
        "adapter_input_shapes_warmup": [r["input_shape"] for r in warmup_records],
        "adapter_input_shapes_measured": [r["input_shape"] for r in measured_records],
        "adapter_input_dtype_observed": measured_records[-1]["input_dtype"] if measured_records else None,
        "adapter_received_spatial_tokens_only": True,
        "warmup_iters": int(warmup_iters),
        "measure_iters": int(measure_iters),
        "forward_ms_mean": float(sum(times_ms) / len(times_ms)),
        "forward_ms_min": float(min(times_ms)),
        "forward_ms_max": float(max(times_ms)),
        "forward_ms_all": [float(x) for x in times_ms],
        "finite": True,
    }


def main() -> int:
    print(f"torch.__version__={torch.__version__}")
    print(f"torch.cuda.is_available()={torch.cuda.is_available()}")
    print(f"torch.cuda.device_count()={torch.cuda.device_count()}")
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        print(f"torch.cuda.get_device_name(0)={torch.cuda.get_device_name(0)}")

    requested = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA_UNAVAILABLE=1")
        print("VALIDATION_FAILED")
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    device = torch.device(requested)
    cuda_requested = device.type == "cuda"
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16 if device.type == "cuda" else torch.float32
    warmup_iters = int(os.environ.get("WARMUP_ITERS", "2"))
    measure_iters = int(os.environ.get("MEASURE_ITERS", "5"))
    output_json = os.environ.get("OUTPUT_JSON", "").strip()
    print(f"model={MODEL_ID} device={device} dtype={dtype} warmup_iters={warmup_iters} measure_iters={measure_iters}")
    print(f"output_json={output_json or '<none>'}")

    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_ID,
        config=cfg,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).eval().to(device)
    vm = model.vision_model
    src = vm.embeddings
    embedder = InternViTMultiScalePatchEmbedder(src, supported_patch_sizes=(14, 28, 56)).to(device)

    # Explicit M2 config: both flags enabled. No config.yaml modification.
    m2_cfg = {
        "vision": {"embed_dim": int(getattr(src, "embed_dim", 1024)), "base_num_tokens": 256},
        "patchifier": {
            "use_pretrained_sparse_encoder": True,
            "use_sparse_projection_adapter": True,
            "sparse_projection_adapter_in_dim": int(getattr(src, "embed_dim", 1024)),
            "sparse_projection_adapter_out_dim": 896,
            "pack_variable_length": False,
            "select_layer": int(getattr(model, "select_layer", -1)),
        },
    }
    m2 = MultiScaleSplitVision(
        cfg=m2_cfg,
        embedder=embedder,
        vision_model=vm,
        mlp1=None,
    ).to(device).eval()

    # Prove actual config/objects
    if not bool(getattr(m2, "use_pretrained_sparse_encoder", False)):
        raise AssertionError("use_pretrained_sparse_encoder is not enabled on M2 module")
    if not bool(getattr(m2, "use_sparse_projection_adapter", False)):
        raise AssertionError("use_sparse_projection_adapter is not enabled on M2 module")
    if getattr(m2, "sparse_projection_adapter", None) is None:
        raise AssertionError("sparse_projection_adapter was not initialized")

    vm_param = next(vm.parameters())
    adapter_param = next(m2.sparse_projection_adapter.parameters())
    print(f"vision_model_param_device={vm_param.device} vision_model_param_dtype={vm_param.dtype}")
    print(f"adapter_param_device_before_dtype_check={adapter_param.device} adapter_param_dtype_before={adapter_param.dtype}")

    # Explicit dtype/device compatibility check. Do NOT silently cast model outputs.
    # The sparse encoder outputs hidden states in the vision model dtype (e.g. bf16/fp16).
    # The adapter is a small M2-owned module; align adapter dtype explicitly if needed.
    adapter_dtype_aligned = False
    if adapter_param.dtype != vm_param.dtype:
        print(
            f"ADAPTER_DTYPE_ALIGNMENT=explicit "
            f"(adapter {adapter_param.dtype} -> model {vm_param.dtype}; no model-output casting)"
        )
        m2.sparse_projection_adapter = m2.sparse_projection_adapter.to(device=device, dtype=vm_param.dtype)
        adapter_dtype_aligned = True
    else:
        # Still ensure adapter is on the same device as model.
        m2.sparse_projection_adapter = m2.sparse_projection_adapter.to(device=device)
        print("ADAPTER_DTYPE_ALIGNMENT=not_needed")
    adapter_param = next(m2.sparse_projection_adapter.parameters())
    print(f"adapter_param_device={adapter_param.device} adapter_param_dtype={adapter_param.dtype} adapter_dtype_aligned={adapter_dtype_aligned}")

    if cuda_requested:
        assert vm_param.is_cuda
        assert adapter_param.is_cuda
        assert adapter_param.dtype == vm_param.dtype, (
            f"adapter dtype {adapter_param.dtype} != vision model dtype {vm_param.dtype}"
        )
        torch.cuda.synchronize(device)

    # Forward hook / invocation counter on the actual adapter instance.
    hook_state: Dict[str, Any] = {"calls": 0, "records": []}

    def _adapter_hook(module: Any, inp: tuple[Any, ...], out: Any) -> None:
        hook_state["calls"] += 1
        x_in = inp[0] if inp else None
        rec: Dict[str, Any] = {"call_index": int(hook_state["calls"])}
        if isinstance(x_in, torch.Tensor):
            rec["input_shape"] = list(x_in.shape)
            rec["input_dtype"] = str(x_in.dtype)
            rec["input_device"] = str(x_in.device)
        else:
            rec["input_shape"] = None
            rec["input_dtype"] = None
            rec["input_device"] = None
        if isinstance(out, torch.Tensor):
            rec["output_shape"] = list(out.shape)
            rec["output_dtype"] = str(out.dtype)
            rec["output_device"] = str(out.device)
        hook_state["records"].append(rec)

    hook_handle = m2.sparse_projection_adapter.register_forward_hook(_adapter_hook)

    # Real-ish M2 input (no checkpoint/data download): synthetic random smoke-test tensor.
    # Shape: 4D BCHW [B,3,448,448], the exact contract accepted by _prepare_image() (ndim==4)
    # and used by the existing real-model sparse-encoder validation script/embedder path.
    images = torch.randn(2, 3, 448, 448, device=device, dtype=dtype)
    print(
        "INPUT_SYNTHETIC_RANDOM_SMOKE_TEST=1 "
        f"input_shape={list(images.shape)} input_ndim={images.ndim} input_layout=BCHW "
        f"input_dtype={images.dtype} input_device={images.device}"
    )
    if images.ndim != 4 or images.shape[1:] != (3, 448, 448):
        raise AssertionError(f"expected synthetic 4D BCHW input [B,3,448,448], got {tuple(images.shape)}")

    results: Dict[str, Any] = {
        "model_id": MODEL_ID,
        "device": str(device),
        "dtype": str(dtype),
        "cuda_requested": cuda_requested,
        "torch_cuda_available": torch.cuda.is_available(),
        "vision_model_param_device": str(vm_param.device),
        "vision_model_param_dtype": str(vm_param.dtype),
        "adapter_param_device": str(adapter_param.device),
        "adapter_param_dtype": str(adapter_param.dtype),
        "adapter_dtype_aligned_explicitly": bool(adapter_dtype_aligned),
        "input_is_synthetic_random_smoke_test": True,
        "input_shape": list(images.shape),
        "input_ndim": int(images.ndim),
        "input_layout": "BCHW",
        "flags": {
            "use_pretrained_sparse_encoder": bool(m2.use_pretrained_sparse_encoder),
            "use_sparse_projection_adapter": bool(m2.use_sparse_projection_adapter),
            "pack_variable_length": bool(m2.pack_varlen),
        },
        "before_mem": _cuda_mem_snapshot(),
    }

    try:
        case_results = {}
        for rho in (1.0, 0.70):
            case_results[str(rho)] = _run_case(
                m2=m2,
                images=images,
                rho=rho,
                device=device,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                hook_state=hook_state,
            )
            print(f"CASE_RHO_{rho}=" + json.dumps(case_results[str(rho)]))

        # Cross-case checks
        r1 = case_results["1.0"]
        r07 = case_results["0.7"] if "0.7" in case_results else case_results["0.70"]
        if r1["tokens_shape"][-1] != 1024 or r07["tokens_shape"][-1] != 1024:
            raise AssertionError("pre-projection dim must be 1024 for both rho cases")
        if r1["projected_tokens_shape"][-1] != 896 or r07["projected_tokens_shape"][-1] != 896:
            raise AssertionError("projected dim must be 896 for both rho cases")
        if r1["num_tokens"] <= r07["num_tokens"]:
            raise AssertionError(f"expected rho=1.0 to select more tokens than rho=0.70, got {r1['num_tokens']} vs {r07['num_tokens']}")

        results["cases"] = case_results
        results["after_mem"] = _cuda_mem_snapshot()
        results["pass"] = True
    finally:
        hook_handle.remove()

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        if not out_path.exists():
            raise AssertionError(f"OUTPUT_JSON was set but file was not created: {out_path}")
        print(f"SAVED_RESULTS_JSON={out_path}")
        print(f"OUTPUT_JSON_EXISTS={out_path.exists()} size_bytes={out_path.stat().st_size}")

    print("RESULTS_JSON=" + json.dumps(results))
    print("M2_SPARSE_PROJECTION_ADAPTER_KAGGLE_VALIDATION=PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print("VALIDATION_FAILED")
        raise
