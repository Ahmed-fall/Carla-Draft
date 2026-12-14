"""Deterministic execution for the causal audit (handoff Section 6).

SimLingo's agent enables TF32 and cudnn.benchmark globally (F7). The audit needs
repeatable numerics so that re-injection differences come from the input, not from
kernel selection. `deterministic_mode` switches every relevant flag, seeds all RNGs,
and restores the previous state on exit.
"""

from __future__ import annotations

import os
import random
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch

_DTYPES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(name: str) -> torch.dtype:
    """Map a config string (`fp32` / `bf16`) to a torch dtype."""
    try:
        return _DTYPES[str(name).lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported audit dtype '{name}'. Use one of {sorted(_DTYPES)}.") from exc


def seed_all(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def deterministic_mode(seed: int) -> Iterator[None]:
    """Disable TF32 and cudnn autotuning, force deterministic algorithms, seed all RNGs.

    Restores the previous flags on exit, including when the body raises.
    CUBLAS_WORKSPACE_CONFIG must be set before the first cuBLAS call of the process;
    it is set here only if absent (run_audit also sets it at start-up).
    """
    previous = {
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "benchmark": torch.backends.cudnn.benchmark,
        "cudnn_det": torch.backends.cudnn.deterministic,
        "det_algos": torch.are_deterministic_algorithms_enabled(),
        "det_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
    }
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        seed_all(seed)
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous["matmul_tf32"]
        torch.backends.cudnn.allow_tf32 = previous["cudnn_tf32"]
        torch.backends.cudnn.benchmark = previous["benchmark"]
        torch.backends.cudnn.deterministic = previous["cudnn_det"]
        torch.use_deterministic_algorithms(previous["det_algos"], warn_only=previous["det_warn_only"])
