"""Tests for drivesplit.causal.determinism (handoff Section 6)."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drivesplit.causal.determinism import deterministic_mode, resolve_dtype  # noqa: E402


def _flags():
    return (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
        torch.are_deterministic_algorithms_enabled(),
    )


def test_sets_deterministic_flags_inside_context() -> None:
    with deterministic_mode(seed=42):
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.deterministic is True
        assert torch.are_deterministic_algorithms_enabled() is True
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8")


def test_restores_previous_flags_on_exit() -> None:
    # SimLingo's agent sets the fast (non-deterministic) flags globally (F7).
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    before = _flags()
    with deterministic_mode(seed=42):
        pass
    assert _flags() == before


def test_restores_flags_even_on_exception() -> None:
    before = _flags()
    with pytest.raises(RuntimeError):
        with deterministic_mode(seed=42):
            raise RuntimeError("boom")
    assert _flags() == before


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_seeds_all_rngs(seed: int) -> None:
    with deterministic_mode(seed=seed):
        a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    with deterministic_mode(seed=seed):
        b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert a == b


def test_different_seeds_give_different_draws() -> None:
    with deterministic_mode(seed=42):
        a = float(torch.rand(1))
    with deterministic_mode(seed=43):
        b = float(torch.rand(1))
    assert a != b


def test_two_identical_cpu_forwards_are_bitwise_equal() -> None:
    with deterministic_mode(seed=42):
        net = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 8))
        x = torch.randn(4, 16)
        y1 = net(x)
        y2 = net(x)
    assert torch.equal(y1, y2)


@pytest.mark.parametrize(
    "name,expected",
    [("fp32", "float32"), ("float32", "float32"), ("bf16", "bfloat16"), ("bfloat16", "bfloat16")],
)
def test_resolve_dtype(name: str, expected: str) -> None:
    assert resolve_dtype(name) == getattr(torch, expected)


def test_resolve_dtype_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        resolve_dtype("fp8")


@pytest.mark.gpu
def test_two_identical_gpu_forwards_are_bitwise_equal() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    with deterministic_mode(seed=42):
        net = torch.nn.Sequential(torch.nn.Linear(256, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 64)).cuda()
        x = torch.randn(32, 256, device="cuda")
        y1 = net(x)
        y2 = net(x)
    assert torch.equal(y1, y2)
