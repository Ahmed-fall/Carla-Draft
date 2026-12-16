"""Kaggle benchmark for existing M2 vision paths (real InternVL2-1B).

Benchmarks (synthetic random inputs by default; NOT real driving data):
A) rho=1.0 forward benchmark: DenseInternViTReference (original dense path) vs
   MultiScaleSplitVision (M2) at rho=1.0.
B) Variable-length packing benchmark: M2 packed vs unpacked at rho=0.70 and rho=1.0.

This script reuses existing M2/reference components. It does NOT modify M2 modules,
does NOT train, does NOT integrate SimLingo, and does NOT claim FlashAttention
acceleration (no FlashAttention consumer is integrated).

Environment variables:
- MODEL_ID (default: OpenGVLab/InternVL2-1B)
- DEVICE (default: cuda if available else cpu)
- DTYPE (auto|bf16|fp16|fp32; default: auto)
- SEED (default: 42)
- BATCH_SIZE (default: 2)
- NUM_TILES (default: 1)  # number of 448x448 tiles stacked as 5D [B,T,3,H,W] when >1
- WARMUP_ITERS (default: 5)
- MEASURE_ITERS (default: 20)
- USE_PRETRAINED_SPARSE_ENCODER (default: 1)
- USE_SPARSE_PROJECTION_ADAPTER (default: 0)
- OUTPUT_JSON (default: /kaggle/working/m2_benchmark_results.json)

PASS means the benchmark ran and internal shape/metadata/timing checks succeeded.
It does NOT mean M2 research requirements or real-data evaluation are complete.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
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

from drivesplit.vision.dense_internvit_reference import DenseInternViTReference  # noqa: E402
from drivesplit.vision.multiscale_embeddings import InternViTMultiScalePatchEmbedder  # noqa: E402
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision  # noqa: E402


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in {"0", "false", "no", "off", ""}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _stats(ms: List[float]) -> Dict[str, float]:
    if not ms:
        raise ValueError("no timing samples")
    s = sorted(ms)
    mean = float(statistics.fmean(s))
    median = float(statistics.median(s))
    return {
        "mean_ms": mean,
        "median_ms": median,
        "min_ms": float(s[0]),
        "max_ms": float(s[-1]),
        "std_ms": float(statistics.pstdev(s)) if len(s) > 1 else 0.0,
    }


def _dtype_from_env(name: str, device: torch.device) -> torch.dtype:
    v = os.environ.get(name, "auto").strip().lower()
    if v in ("auto", ""):
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if device.type == "cuda":
            return torch.float16
        return torch.float32
    mapping = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16, "fp32": torch.float32, "float32": torch.float32}
    if v not in mapping:
        raise ValueError(f"Unsupported {name}={v!r}")
    return mapping[v]


def _git_commit() -> str | None:
    try:
        import subprocess
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip() or None
    except Exception:
        return None
    return None


def _make_inputs(*, batch_size: int, num_tiles: int, device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
    # Synthetic random smoke/performance inputs (NOT real driving images).
    if num_tiles > 1:
        images = torch.randn(batch_size, num_tiles, 3, 448, 448, device=device, dtype=dtype)
        input_layout = "BTHWC_as_B_T_C_H_W"
    else:
        images = torch.randn(batch_size, 3, 448, 448, device=device, dtype=dtype)
        input_layout = "BCHW"
    ego = torch.zeros(batch_size, 2, device=device, dtype=torch.float32)
    tps = torch.zeros(batch_size, 2, 2, device=device, dtype=torch.float32)
    return {"images": images, "ego_state": ego, "target_points": tps, "input_layout": input_layout, "input_shape": list(images.shape)}


def _benchmark_fn(*, fn, warmup_iters: int, measure_iters: int, device: torch.device) -> Dict[str, Any]:
    if warmup_iters < 0 or measure_iters < 1:
        raise ValueError("warmup_iters must be >=0 and measure_iters must be >=1")
    with torch.inference_mode():
        for _ in range(warmup_iters):
            _ = fn()
    _sync(device)
    times: List[float] = []
    last = None
    with torch.inference_mode():
        for _ in range(measure_iters):
            _sync(device)
            t0 = time.perf_counter()
            last = fn()
            _sync(device)
            times.append((time.perf_counter() - t0) * 1000.0)
    return {"times_ms": times, "stats": _stats(times), "last": last}


def _check_m2_output(out: Any, *, expect_packed: bool, batch_size: int) -> Dict[str, Any]:
    tokens = out.tokens
    area_k = out.area_k
    aux = out.aux_timing
    checks: Dict[str, Any] = {"ok": True}
    if not isinstance(tokens, torch.Tensor) or not isinstance(area_k, torch.Tensor):
        raise AssertionError("M2 output tokens/area_k must be torch.Tensor")
    if not torch.isfinite(tokens).all():
        raise AssertionError("M2 tokens contain non-finite values")
    if area_k.numel() == 0 and tokens.numel() != 0:
        raise AssertionError("area_k empty but tokens non-empty")
    if expect_packed:
        if tokens.ndim != 2:
            raise AssertionError(f"packed tokens must be [sumN,D], got {tuple(tokens.shape)}")
        if area_k.ndim != 1:
            raise AssertionError(f"packed area_k must be [sumN], got {tuple(area_k.shape)}")
        cu = aux.get("cu_seqlens")
        max_seqlen = aux.get("max_seqlen")
        sample_lengths = aux.get("sample_lengths")
        if cu is None or max_seqlen is None or sample_lengths is None:
            raise AssertionError("packed output missing cu_seqlens/max_seqlen/sample_lengths")
        if not isinstance(cu, torch.Tensor):
            cu = torch.as_tensor(cu)
        if cu.dtype != torch.int32:
            raise AssertionError(f"cu_seqlens must be int32, got {cu.dtype}")
        if int(cu[0].item()) != 0 or int(cu[-1].item()) != int(tokens.shape[0]):
            raise AssertionError("cu_seqlens boundaries do not match token count")
        if len(sample_lengths) != batch_size:
            raise AssertionError(f"sample_lengths len {len(sample_lengths)} != batch_size {batch_size}")
        if [int(x) for x in sample_lengths] != [int(cu[i+1]-cu[i]) for i in range(len(sample_lengths))]:
            raise AssertionError("sample_lengths do not match cu_seqlens diffs")
        if int(max_seqlen) != (max(int(x) for x in sample_lengths) if sample_lengths else 0):
            raise AssertionError("max_seqlen mismatch")
        checks.update({
            "packed": True,
            "cu_seqlens": [int(x) for x in cu.tolist()],
            "max_seqlen": int(max_seqlen),
            "sample_lengths": [int(x) for x in sample_lengths],
            "total_tokens": int(tokens.shape[0]),
        })
    else:
        if tokens.ndim != 3:
            raise AssertionError(f"unpacked tokens must be [B,N,D], got {tuple(tokens.shape)}")
        if area_k.ndim != 2:
            raise AssertionError(f"unpacked area_k must be [B,N], got {tuple(area_k.shape)}")
        if tokens.shape[0] != batch_size:
            raise AssertionError("batch mismatch in unpacked tokens")
        checks.update({
            "packed": False,
            "cu_seqlens": None,
            "max_seqlen": None,
            "sample_lengths": [int(tokens.shape[1])] * int(tokens.shape[0]),
            "total_tokens": int(tokens.shape[0] * tokens.shape[1]),
        })
    checks["tokens_shape"] = list(tokens.shape)
    checks["area_k_shape"] = list(area_k.shape)
    checks["num_tokens_aux"] = aux.get("num_tokens")
    checks["effective_rho"] = aux.get("effective_rho")
    checks["projection_mode"] = aux.get("projection_mode")
    return checks


def main() -> int:
    model_id = os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B")
    requested_device = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device(requested_device)
    dtype = _dtype_from_env("DTYPE", device)
    seed = _env_int("SEED", 42)
    batch_size = _env_int("BATCH_SIZE", 2)
    num_tiles = _env_int("NUM_TILES", 1)
    warmup_iters = _env_int("WARMUP_ITERS", 5)
    measure_iters = _env_int("MEASURE_ITERS", 20)
    use_pretrained_sparse_encoder = _env_bool("USE_PRETRAINED_SPARSE_ENCODER", True)
    use_sparse_projection_adapter = _env_bool("USE_SPARSE_PROJECTION_ADAPTER", False)
    output_json = os.environ.get("OUTPUT_JSON", "/kaggle/working/m2_benchmark_results.json")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(f"model_id={model_id}")
    print(f"device={device} dtype={dtype} seed={seed} batch_size={batch_size} num_tiles={num_tiles}")
    print(f"warmup_iters={warmup_iters} measure_iters={measure_iters}")
    print(f"use_pretrained_sparse_encoder={use_pretrained_sparse_encoder} use_sparse_projection_adapter={use_sparse_projection_adapter}")
    print("INPUT_SOURCE=synthetic_random_smoke_performance (NOT real driving data)")

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_id,
        config=cfg,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).eval().to(device)
    vm = model.vision_model
    src = vm.embeddings
    embedder = InternViTMultiScalePatchEmbedder(src, supported_patch_sizes=(14, 28, 56)).to(device)

    dense = DenseInternViTReference(
        vision_model=vm,
        mlp1=getattr(model, "mlp1", None),
        select_layer=int(getattr(model, "select_layer", -1)),
        downsample_ratio=float(getattr(model, "downsample_ratio", 0.5)),
        ps_version=str(getattr(model, "ps_version", "v2")),
    ).to(device).eval()

    base_m2_cfg = {
        "vision": {"embed_dim": int(getattr(src, "embed_dim", 1024)), "base_num_tokens": 256},
        "patchifier": {
            "use_pretrained_sparse_encoder": bool(use_pretrained_sparse_encoder),
            "use_sparse_projection_adapter": bool(use_sparse_projection_adapter),
            "sparse_projection_adapter_in_dim": int(getattr(src, "embed_dim", 1024)),
            "sparse_projection_adapter_out_dim": 896,
            "pack_variable_length": False,
            "select_layer": int(getattr(model, "select_layer", -1)),
        },
    }

    m2_unpacked = MultiScaleSplitVision(
        cfg=base_m2_cfg,
        embedder=embedder,
        vision_model=vm,
        mlp1=getattr(model, "mlp1", None),
    ).to(device).eval()

    packed_cfg = json.loads(json.dumps(base_m2_cfg))
    packed_cfg["patchifier"]["pack_variable_length"] = True
    m2_packed = MultiScaleSplitVision(
        cfg=packed_cfg,
        embedder=embedder,
        vision_model=vm,
        mlp1=getattr(model, "mlp1", None),
    ).to(device).eval()
    # Keep packed/unpacked comparison fair: identical weights/state except packing flag.
    m2_packed.load_state_dict(m2_unpacked.state_dict(), strict=True)

    # If adapter enabled, align dtype explicitly (same issue as validation script).
    for m in (m2_unpacked, m2_packed):
        ad = getattr(m, "sparse_projection_adapter", None)
        if ad is not None:
            p = next(ad.parameters())
            vm_p = next(vm.parameters())
            if p.dtype != vm_p.dtype or p.device != vm_p.device:
                m.sparse_projection_adapter = ad.to(device=vm_p.device, dtype=vm_p.dtype)

    inputs = _make_inputs(batch_size=batch_size, num_tiles=num_tiles, device=device, dtype=dtype)
    images = inputs["images"]
    ego = inputs["ego_state"]
    tps = inputs["target_points"]

    # Dense reference expects flattened tiles [B,C,H,W]. M2 accepts 4D/5D.
    dense_input = images
    if dense_input.ndim == 5:
        b, t, c, h, w = dense_input.shape
        dense_input = dense_input.reshape(b * t, c, h, w)
    elif dense_input.ndim != 4:
        raise AssertionError(f"unexpected input shape {tuple(dense_input.shape)}")

    results: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "model_id": model_id,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" and torch.cuda.device_count() > 0 else None,
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "dtype": str(dtype),
        "seed": seed,
        "input_source": "synthetic_random_smoke_performance",
        "input_note": "Synthetic random tensors only; NOT real driving data; NOT real-data evaluation.",
        "benchmark_config": {
            "batch_size": batch_size,
            "num_tiles": num_tiles,
            "input_layout": inputs["input_layout"],
            "input_shape": inputs["input_shape"],
            "warmup_iters": warmup_iters,
            "measure_iters": measure_iters,
            "use_pretrained_sparse_encoder": use_pretrained_sparse_encoder,
            "use_sparse_projection_adapter": use_sparse_projection_adapter,
        },
        "warnings": [],
        "checks": {},
        "benchmarks": {},
    }

    if device.type != "cuda":
        results["warnings"].append("CUDA unavailable or not selected; timings are not GPU benchmark results.")
    if not use_pretrained_sparse_encoder:
        results["warnings"].append("M2 sparse encoder disabled; benchmark measures fallback M2 path, not pretrained sparse ViT encoder path.")
    if num_tiles > 1:
        results["warnings"].append("num_tiles>1: dense reference receives flattened tiles [B*T,C,H,W], while M2 _prepare_image() permutes 5D tiles into a wide image layout; comparison is not spatially identical.")

    # A) Dense reference vs M2 rho=1.0
    dense_run = _benchmark_fn(
        fn=lambda: dense(dense_input, require_mlp1=False),
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        device=device,
    )
    m2_rho1_run = _benchmark_fn(
        fn=lambda: m2_unpacked(images, ego, tps, rho=1.0),
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        device=device,
    )
    dense_out = dense_run["last"]
    m2_rho1_out = m2_rho1_run["last"]
    # basic checks
    if dense_out.vit_last_hidden_state is None or not torch.isfinite(dense_out.vit_last_hidden_state).all():
        raise AssertionError("dense reference output invalid/non-finite")
    m2_rho1_checks = _check_m2_output(m2_rho1_out, expect_packed=False, batch_size=batch_size)

    dense_mean = dense_run["stats"]["mean_ms"]
    m2_mean = m2_rho1_run["stats"]["mean_ms"]
    overhead_pct = ((m2_mean - dense_mean) / dense_mean * 100.0) if dense_mean > 0 else math.nan

    results["benchmarks"]["rho1_dense_vs_m2"] = {
        "dense_reference": {
            "path": "DenseInternViTReference.forward_tiles(require_mlp1=False)",
            "latency_ms": dense_run["stats"],
            "output": {
                "vit_last_hidden_state_shape": list(dense_out.vit_last_hidden_state.shape),
                "spatial_tokens_shape": list(dense_out.spatial_tokens.shape),
                "projected_tokens_shape": list(dense_out.projected_tokens.shape) if dense_out.projected_tokens is not None else None,
                "num_spatial_tokens": int(dense_out.num_spatial_tokens),
                "num_visual_tokens_per_tile": int(dense_out.num_visual_tokens_per_tile),
            },
        },
        "m2_rho_1_0": {
            "path": "MultiScaleSplitVision.forward(rho=1.0, pack_variable_length=False)",
            "latency_ms": m2_rho1_run["stats"],
            "output": m2_rho1_checks,
        },
        "overhead": {
            "m2_minus_dense_ms": float(m2_mean - dense_mean),
            "m2_over_dense_ratio": float(m2_mean / dense_mean) if dense_mean > 0 else None,
            "m2_overhead_pct": float(overhead_pct),
            "note": "Positive overhead means M2 is slower than dense reference in this benchmark.",
        },
        "comparison_limitations": [
            "Dense reference runs original InternViT dense path (1024 spatial patch tokens + encoder + pixel-shuffle [+mlp1 if present]) on flattened tiles.",
            "M2 rho=1.0 runs 3-scale embedding extraction + decision-head scoring + quadtree selection (keeps base 28-grid at rho=1.0) + optional sparse per-sample encoder + optional adapter; it does not reproduce the original dense pixel-shuffle+mlp1 path.",
            "Token counts/semantics differ (dense reference 1024 ViT spatial tokens; M2 rho=1.0 typically 256 selected coarse-28 tokens).",
            "This is a forward-path latency comparison, not end-to-end SimLingo latency and not real driving-data quality evaluation.",
        ],
    }

    # B) Packed vs unpacked for rho=0.70 and 1.0
    packing_cases = {}
    for rho in (0.70, 1.0):
        unpacked = _benchmark_fn(
            fn=lambda rho=rho: m2_unpacked(images, ego, tps, rho=rho),
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            device=device,
        )
        packed = _benchmark_fn(
            fn=lambda rho=rho: m2_packed(images, ego, tps, rho=rho),
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            device=device,
        )
        u_out = unpacked["last"]
        p_out = packed["last"]
        u_checks = _check_m2_output(u_out, expect_packed=False, batch_size=batch_size)
        p_checks = _check_m2_output(p_out, expect_packed=True, batch_size=batch_size)

        # metadata consistency
        if p_checks["sample_lengths"] != u_checks["sample_lengths"]:
            # allow only if semantically equal; otherwise fail
            raise AssertionError(f"packed/unpacked sample lengths differ at rho={rho}: {p_checks['sample_lengths']} vs {u_checks['sample_lengths']}")
        if p_checks["total_tokens"] != u_checks["total_tokens"]:
            raise AssertionError(f"packed/unpacked total tokens differ at rho={rho}")

        total_tokens = int(p_checks["total_tokens"])
        u_mean = unpacked["stats"]["mean_ms"]
        p_mean = packed["stats"]["mean_ms"]
        # Throughput reported as tokens/sec through this M2 path (not LLM/end-to-end throughput).
        packing_cases[str(rho)] = {
            "rho": float(rho),
            "unpacked": {"latency_ms": unpacked["stats"], "output": u_checks},
            "packed": {"latency_ms": packed["stats"], "output": p_checks},
            "delta": {
                "packed_minus_unpacked_ms": float(p_mean - u_mean),
                "packed_over_unpacked_ratio": float(p_mean / u_mean) if u_mean > 0 else None,
                "packed_speedup_pct_vs_unpacked": float(((u_mean - p_mean) / u_mean) * 100.0) if u_mean > 0 else None,
            },
            "throughput_tokens_per_sec": {
                "unpacked_mean": float(total_tokens / (u_mean / 1000.0)) if u_mean > 0 else None,
                "packed_mean": float(total_tokens / (p_mean / 1000.0)) if p_mean > 0 else None,
                "definition": "total_output_tokens_per_forward / mean_forward_latency_seconds (M2 path only; not LLM/E2E throughput)",
            },
            "token_counts": {
                "total_tokens": total_tokens,
                "sample_lengths": p_checks["sample_lengths"],
                "mean_tokens_per_sample": float(statistics.fmean(p_checks["sample_lengths"])) if p_checks["sample_lengths"] else 0.0,
            },
            "packing_metadata": {
                "cu_seqlens": p_checks["cu_seqlens"],
                "max_seqlen": p_checks["max_seqlen"],
                "packed_tokens_shape": p_checks["tokens_shape"],
            },
        }

    results["benchmarks"]["packed_vs_unpacked"] = {
        "cases": packing_cases,
        "notes": [
            "Packing benchmark measures existing M2 packing/transport representation only.",
            "No FlashAttention varlen consumer is integrated; this does NOT claim FlashAttention acceleration.",
            "Throughput is M2-path token throughput, not LLM throughput and not end-to-end CARLA/SimLingo FPS.",
        ],
    }

    results["checks"]["dense_output_finite"] = True
    results["checks"]["m2_rho1_output_finite"] = True
    results["checks"]["packed_metadata_valid"] = True
    results["checks"]["token_counts_consistent"] = True
    results["checks"]["cuda_synchronized_timing"] = True
    results["checks"]["synthetic_inputs_only"] = True
    results["pass"] = True

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if not out_path.exists():
        raise AssertionError(f"output JSON was not created: {out_path}")

    print(f"RESULT_JSON={out_path}")
    print("BENCHMARK_PASS")
    print(json.dumps({"pass": True, "dense_mean_ms": results["benchmarks"]["rho1_dense_vs_m2"]["dense_reference"]["latency_ms"]["mean_ms"], "m2_rho1_mean_ms": results["benchmarks"]["rho1_dense_vs_m2"]["m2_rho_1_0"]["latency_ms"]["mean_ms"]}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print("BENCHMARK_FAIL")
        raise
