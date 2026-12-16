#!/usr/bin/env python3
"""Functional smoke test for flash_attn_varlen_func.

This is an independent GPU/kernel compatibility test.
It does NOT train DriveSPLIT, load datasets, load checkpoints, or import
DriveSPLIT modules.

The test:
1) Builds packed variable-length Q/K/V tensors for sequences [5, 3, 7].
2) Runs flash_attn_varlen_func on the packed batch.
3) Runs flash_attn_func independently per sequence as a reference.
4) Compares outputs numerically with torch.testing.assert_close.
"""

from __future__ import annotations

import platform
import sys
import time
import traceback
from typing import List


MIN_COMPUTE_CAPABILITY = (8, 0)
SEQ_LENS = [5, 3, 7]
NUM_HEADS = 4
HEAD_DIM = 32
DTYPE = None  # set after torch import
SEED = 0


def _print(label: str, value: object) -> None:
    print(f"{label}: {value}")


def _fail(message: str) -> int:
    print("\nRESULT: FAIL")
    print(f"Reason: {message}")
    return 1


def _cuda_sync() -> None:
    import torch

    torch.cuda.synchronize()


def main() -> int:
    try:
        import torch
    except Exception as e:
        return _fail(f"PyTorch is not importable: {e!r}. Run setup.sh first.")

    global DTYPE
    DTYPE = torch.float16

    print("=== FlashAttention Varlen Smoke Test ===")
    _print("Python version", platform.python_version())
    _print("Platform", platform.platform())
    _print("PyTorch version", torch.__version__)
    _print("PyTorch CUDA runtime version", torch.version.cuda)

    if not torch.cuda.is_available():
        return _fail(
            "CUDA is not available to PyTorch. This test requires an NVIDIA GPU exposed to Linux/WSL2. "
            "T4/older unsupported GPUs will also fail this prerequisite if CUDA is unavailable."
        )

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    _print("GPU name", gpu_name)
    _print("GPU compute capability", f"{major}.{minor}")
    _print("GPU total memory (GB)", f"{total_mem_gb:.2f}")

    if (major, minor) < MIN_COMPUTE_CAPABILITY:
        return _fail(
            f"GPU compute capability {major}.{minor} ({gpu_name}) is below the required >= 8.0. "
            "FlashAttention-2 is not supported on T4 (7.5) or older architectures."
        )

    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func
    except Exception as e:
        traceback.print_exc()
        return _fail(
            "Could not import flash_attn / flash_attn_varlen_func / flash_attn_func. "
            f"Import error: {e!r}. Install the exact pinned wheel from README.md/setup.sh."
        )

    flash_version = None
    try:
        import flash_attn  # type: ignore

        flash_version = getattr(flash_attn, "__version__", None)
    except Exception:
        flash_version = None
    if flash_version is None:
        try:
            import importlib.metadata as importlib_metadata

            flash_version = importlib_metadata.version("flash-attn")
        except Exception:
            flash_version = "unknown"
    _print("FlashAttention version", flash_version)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    seq_lens: List[int] = list(SEQ_LENS)
    total_tokens = int(sum(seq_lens))
    max_seqlen = int(max(seq_lens))

    # Build packed Q/K/V: [total_tokens, num_heads, head_dim], fp16, CUDA.
    q_packed = torch.randn((total_tokens, NUM_HEADS, HEAD_DIM), device=device, dtype=DTYPE)
    k_packed = torch.randn((total_tokens, NUM_HEADS, HEAD_DIM), device=device, dtype=DTYPE)
    v_packed = torch.randn((total_tokens, NUM_HEADS, HEAD_DIM), device=device, dtype=DTYPE)

    # cu_seqlens: [batch + 1], int32, CUDA, starts at 0 and ends at total_tokens.
    cu_seqlens = torch.tensor([0] + list(torch.tensor(seq_lens).cumsum(0).tolist()), device=device, dtype=torch.int32)

    _print("Sequence lengths", seq_lens)
    _print("Total token count", total_tokens)
    _print("Num heads", NUM_HEADS)
    _print("Head dim", HEAD_DIM)
    _print("Dtype", DTYPE)
    _print("Q/K/V packed shape", tuple(q_packed.shape))
    _print("cu_seqlens", cu_seqlens.detach().cpu().tolist())
    _print("max_seqlen", max_seqlen)

    # Basic precondition checks.
    if cu_seqlens.dtype != torch.int32:
        return _fail(f"cu_seqlens dtype must be int32, got {cu_seqlens.dtype}")
    if cu_seqlens.device.type != "cuda":
        return _fail(f"cu_seqlens must be on CUDA, got {cu_seqlens.device}")
    if int(cu_seqlens[0].item()) != 0 or int(cu_seqlens[-1].item()) != total_tokens:
        return _fail(f"cu_seqlens must start at 0 and end at total_tokens={total_tokens}, got {cu_seqlens.tolist()}")

    try:
        # Warmup (not timed) to avoid first-call overhead in timing.
        _cuda_sync()
        _ = flash_attn_varlen_func(
            q_packed,
            k_packed,
            v_packed,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0,
            causal=False,
        )
        _cuda_sync()

        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        out_varlen = flash_attn_varlen_func(
            q_packed,
            k_packed,
            v_packed,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0,
            causal=False,
        )
        _cuda_sync()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        peak_mem_bytes = int(torch.cuda.max_memory_allocated(device))
    except Exception as e:
        traceback.print_exc()
        return _fail(f"flash_attn_varlen_func call failed: {e!r}")

    _print("Varlen output shape", tuple(out_varlen.shape))
    _print("Execution time (ms)", f"{elapsed_ms:.3f}")
    _print("Peak allocated GPU memory (bytes)", peak_mem_bytes)
    _print("Peak allocated GPU memory (MB)", f"{peak_mem_bytes / (1024 ** 2):.2f}")

    expected_shape = (total_tokens, NUM_HEADS, HEAD_DIM)
    if tuple(out_varlen.shape) != expected_shape:
        return _fail(f"Unexpected output shape: expected {expected_shape}, got {tuple(out_varlen.shape)}")
    if not torch.isfinite(out_varlen).all():
        return _fail("Output contains NaN or Inf values.")
    if out_varlen.dtype != DTYPE:
        return _fail(f"Unexpected output dtype: expected {DTYPE}, got {out_varlen.dtype}")
    if out_varlen.device.type != "cuda":
        return _fail(f"Output must be on CUDA, got {out_varlen.device}")

    # Independent per-sequence reference using flash_attn_func.
    try:
        references = []
        for i, seq_len in enumerate(seq_lens):
            start_idx = int(cu_seqlens[i].item())
            end_idx = int(cu_seqlens[i + 1].item())
            # flash_attn_func expects [batch, seqlen, nheads, headdim]
            q_i = q_packed[start_idx:end_idx].unsqueeze(0)
            k_i = k_packed[start_idx:end_idx].unsqueeze(0)
            v_i = v_packed[start_idx:end_idx].unsqueeze(0)
            ref_i = flash_attn_func(q_i, k_i, v_i, dropout_p=0.0, causal=False)
            references.append(ref_i.squeeze(0))
        ref_packed = torch.cat(references, dim=0)
    except Exception as e:
        traceback.print_exc()
        return _fail(f"Reference flash_attn_func comparison failed to run: {e!r}")

    _print("Reference packed shape", tuple(ref_packed.shape))
    if tuple(ref_packed.shape) != expected_shape:
        return _fail(f"Unexpected reference shape: expected {expected_shape}, got {tuple(ref_packed.shape)}")
    if not torch.isfinite(ref_packed).all():
        return _fail("Reference output contains NaN or Inf values.")

    try:
        torch.testing.assert_close(out_varlen, ref_packed, atol=3e-2, rtol=3e-2)
    except Exception as e:
        # Report max diff for debugging.
        diff = (out_varlen.float() - ref_packed.float()).abs()
        _print("Max abs diff", float(diff.max().item()))
        _print("Mean abs diff", float(diff.mean().item()))
        traceback.print_exc()
        return _fail(f"Numerical comparison failed (atol=3e-2, rtol=3e-2): {e!r}")

    diff = (out_varlen.float() - ref_packed.float()).abs()
    _print("Max abs diff", float(diff.max().item()))
    _print("Mean abs diff", float(diff.mean().item()))
    _print("Numerical comparison (atol=3e-2, rtol=3e-2)", "PASS")

    print("\nRESULT: PASS")
    print("flash_attn_varlen_func produced correct, finite outputs matching per-sequence flash_attn_func references.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
