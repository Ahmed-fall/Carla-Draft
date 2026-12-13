"""Member 6: Exact CUDA-Event Stage Profiler (T_ViT, T_prefill, T_decode, VRAM, KV-cache)."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Dict, Iterator, List


def estimate_kv_cache_mb(
    num_tokens: int,
    *,
    num_layers: int = 24,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    bytes_per_elem: int = 2,
    batch_size: int = 1,
) -> float:
    """Analytical KV-cache footprint (MB) for Qwen2-0.5B (GQA: 24 layers, 2 KV heads, d=64, fp16/bf16)."""
    # 2 tensors per layer (K and V)
    total_bytes = batch_size * 2 * num_layers * num_kv_heads * head_dim * num_tokens * bytes_per_elem
    return total_bytes / (1024.0 * 1024.0)


class StageLatencyProfiler:
    """Separates per-stage wall-clock latency via CUDA events (with CPU fallback)."""

    def __init__(self, use_cuda: bool = True) -> None:
        self._cuda_available = False
        self._torch = None
        if use_cuda:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    self._cuda_available = True
                    self._torch = torch
            except ImportError:
                pass
        self.records: Dict[str, List[float]] = {}

    def reset(self) -> None:
        self.records.clear()
        if self._cuda_available and self._torch is not None:
            self._torch.cuda.reset_peak_memory_stats()

    @contextmanager
    def measure(self, stage_name: str) -> Iterator[None]:
        if self._cuda_available and self._torch is not None:
            start = self._torch.cuda.Event(enable_timing=True)
            end = self._torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self._torch.cuda.synchronize()
            elapsed_ms = float(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            yield
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.records.setdefault(stage_name, []).append(elapsed_ms)

    def summarize(self) -> Dict[str, float]:
        """Return p50, p95, mean ms per stage plus peak VRAM (GB)."""
        summary: Dict[str, float] = {}
        for stage, vals in self.records.items():
            s = sorted(vals)
            n = len(s)
            p50 = s[min(n - 1, int(round(0.50 * (n - 1))))]
            p95 = s[min(n - 1, int(round(0.95 * (n - 1))))]
            summary[f"{stage}_mean_ms"] = sum(s) / n
            summary[f"{stage}_p50_ms"] = p50
            summary[f"{stage}_p95_ms"] = p95

        if self._cuda_available and self._torch is not None:
            peak_bytes = self._torch.cuda.max_memory_allocated()
            summary["peak_vram_gb"] = float(peak_bytes) / (1024.0 ** 3)
        else:
            summary["peak_vram_gb"] = 0.0
        return summary
