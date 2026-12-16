#!/usr/bin/env python3
"""Read-only preflight checks for the FlashAttention varlen smoke test.

This script does NOT install packages, modify files, download data, or run
training. It only reports environment readiness and exits non-zero with an
actionable explanation when prerequisites are missing.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import sys
from typing import Optional


MIN_COMPUTE_CAPABILITY = (8, 0)
REQUIRED_PYTHON = (3, 13)
REQUIRED_TORCH = "2.6.0"
REQUIRED_NUMPY = "2.2.4"
FLASH_ATTN_WHEEL_NAME = "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp313-cp313-linux_x86_64.whl"
FLASH_ATTN_WHEEL_URL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
    + FLASH_ATTN_WHEEL_NAME
)


def _print(label: str, value: object) -> None:
    print(f"{label}: {value}")


def _fail(messages: list[str]) -> int:
    print("\nPREFLIGHT: FAIL")
    for msg in messages:
        print(f"- {msg}")
    return 1


def _get_dist_version(dist_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist_name)
    except Exception:
        return None


def _get_flash_attn_version() -> Optional[str]:
    for dist_name in ("flash-attn", "flash_attn"):
        version = _get_dist_version(dist_name)
        if version:
            return version
    try:
        module = importlib.import_module("flash_attn")
    except Exception:
        return None
    value = getattr(module, "__version__", None)
    return str(value) if value else None


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    py_version = platform.python_version()
    py_ok = sys.version_info[:2] == REQUIRED_PYTHON
    _print("Python version", py_version)
    _print("Platform", platform.platform())
    _print("Machine", platform.machine())
    _print("Expected Python", f"{REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}.x")
    _print("Expected PyTorch", REQUIRED_TORCH)
    _print("Expected NumPy", REQUIRED_NUMPY)
    _print("Expected FlashAttention wheel", FLASH_ATTN_WHEEL_NAME)

    if not py_ok:
        errors.append(
            f"Python {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}.x is required for the pinned wheel; found {py_version}. "
            "Create the .venv with Python 3.13 (see README.md)."
        )

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        errors.append(
            f"Expected Linux x86_64 for the pinned FlashAttention wheel; found {platform.system()} {platform.machine()}."
        )

    # Torch / CUDA / GPU checks
    torch = None
    torch_version = None
    try:
        torch = importlib.import_module("torch")
        torch_version = str(torch.__version__)
        _print("PyTorch installed", True)
        _print("PyTorch version", torch_version)
    except Exception as e:
        _print("PyTorch installed", False)
        _print("PyTorch import error", repr(e))
        errors.append(
            "PyTorch is not importable. Run setup.sh in this directory to create .venv and install pinned dependencies."
        )

    if torch is not None:
        if torch_version != REQUIRED_TORCH:
            errors.append(
                f"PyTorch version mismatch: expected {REQUIRED_TORCH}, found {torch_version}. "
                "Use the package setup.sh to install the pinned environment."
            )

        cuda_available = bool(torch.cuda.is_available())
        _print("CUDA available (torch.cuda.is_available)", cuda_available)
        _print("PyTorch CUDA runtime version", torch.version.cuda)

        if not cuda_available:
            errors.append(
                "CUDA is not available to PyTorch. Ensure an NVIDIA GPU is present, NVIDIA drivers are installed, "
                "and you are running inside a Linux/WSL2 environment that exposes the GPU."
            )
        else:
            device_count = torch.cuda.device_count()
            _print("CUDA device count", device_count)
            if device_count < 1:
                errors.append("torch.cuda.is_available() is True but no CUDA device was found.")
            else:
                gpu_name = torch.cuda.get_device_name(0)
                major, minor = torch.cuda.get_device_capability(0)
                total_mem_bytes = torch.cuda.get_device_properties(0).total_memory
                total_mem_gb = total_mem_bytes / (1024 ** 3)
                cc_ok = (major, minor) >= MIN_COMPUTE_CAPABILITY

                _print("GPU name", gpu_name)
                _print("GPU compute capability", f"{major}.{minor}")
                _print("GPU total memory (GB)", f"{total_mem_gb:.2f}")
                _print("Compute capability >= 8.0", cc_ok)

                if not cc_ok:
                    errors.append(
                        f"GPU compute capability {major}.{minor} ({gpu_name}) is not supported by this FlashAttention-2 wheel/test. "
                        "A GPU with compute capability >= 8.0 is required (examples: L4, L40S, A100, H100, RTX 30/40 series). "
                        "T4 (7.5) and older GPUs are not supported."
                    )

    # NumPy check (informational but useful)
    numpy_version = _get_dist_version("numpy")
    if numpy_version is None:
        try:
            numpy_mod = importlib.import_module("numpy")
            numpy_version = str(getattr(numpy_mod, "__version__", "unknown"))
        except Exception:
            numpy_version = None
    _print("NumPy installed", numpy_version is not None)
    _print("NumPy version", numpy_version)
    if numpy_version is None:
        errors.append("NumPy is not importable. Run setup.sh to install pinned dependencies.")
    elif numpy_version != REQUIRED_NUMPY:
        errors.append(
            f"NumPy version mismatch: expected {REQUIRED_NUMPY}, found {numpy_version}. "
            "Use the package setup.sh to install the pinned environment."
        )

    # FlashAttention check
    flash_version = _get_flash_attn_version()
    flash_import_ok = False
    flash_import_error = None
    flash_attn_varlen_func = None
    flash_attn_func = None
    try:
        flash_mod = importlib.import_module("flash_attn")
        flash_attn_varlen_func = getattr(flash_mod, "flash_attn_varlen_func", None)
        flash_attn_func = getattr(flash_mod, "flash_attn_func", None)
        flash_import_ok = flash_attn_varlen_func is not None and flash_attn_func is not None
        if not flash_import_ok:
            flash_import_error = "flash_attn imported but required functions were not found"
    except Exception as e:
        flash_import_error = repr(e)

    _print("FlashAttention importable", flash_import_ok)
    _print("FlashAttention version (if discoverable)", flash_version)
    _print("flash_attn_varlen_func available", flash_attn_varlen_func is not None)
    _print("flash_attn_func available", flash_attn_func is not None)
    if flash_import_error is not None and not flash_import_ok:
        _print("FlashAttention import error", flash_import_error)

    if not flash_import_ok:
        errors.append(
            "FlashAttention (flash_attn_varlen_func / flash_attn_func) is not importable. "
            f"Install the exact wheel: {FLASH_ATTN_WHEEL_URL}"
        )
    elif flash_version and flash_version != "2.7.4.post1":
        warnings.append(
            f"FlashAttention version {flash_version} differs from expected 2.7.4.post1. "
            "Use the pinned wheel for the known-compatible environment."
        )

    if warnings:
        print("\nPREFLIGHT WARNINGS:")
        for msg in warnings:
            print(f"- {msg}")

    if errors:
        print("\nActionable next step:")
        print("- On a compatible Linux x86_64 NVIDIA machine (compute capability >= 8.0), run: bash setup.sh")
        print("- Then run: bash run_test.sh")
        return _fail(errors)

    print("\nPREFLIGHT: PASS")
    print("Environment looks ready. Run: bash run_test.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
