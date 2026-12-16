# FlashAttention `flash_attn_varlen_func` GPU Smoke Test

## Purpose

This is a **small, independent GPU/kernel compatibility test** for one question:

> Can `flash_attn_varlen_func` import and run correctly on this machine/GPU?

It is **not** a DriveSPLIT training run. It does **not** load DriveSPLIT modules, datasets, checkpoints, CARLA, SimLingo, or project config.

## Prerequisites

- Linux x86_64 (native Linux, or **Windows via WSL2 Ubuntu**)
- NVIDIA GPU with **compute capability >= 8.0** (FlashAttention-2 / SM80+)
- Working NVIDIA driver visible in the environment (`nvidia-smi` should work)
- Python **3.13** available as `python3.13`
- Internet access to download pinned packages and the FlashAttention wheel

**Supported examples (>= 8.0):** L4, L40S, A100, H100, RTX 30/40-series (and other SM80+ GPUs).

**Not supported:** NVIDIA T4 (SM75, compute capability 7.5) and older GPUs. The scripts stop with a clear error instead of attempting an unsupported run.

**Windows users:** run this inside WSL2 Ubuntu (not native Windows PowerShell), with an NVIDIA WSL2-capable driver and `nvidia-smi` working inside WSL2.

## Setup (one command)

Choose the command that matches where you are:

```bash
# Option A: run from the repository root
cd tools/flashattn_varlen_smoke_test && bash setup.sh
```

```bash
# Option B: run from inside tools/flashattn_varlen_smoke_test/
bash setup.sh
```

`setup.sh` creates an isolated `.venv/` in this directory, installs pinned `torch==2.6.0` and `numpy==2.2.4`, checks CUDA/GPU compatibility (>= 8.0), then installs the exact FlashAttention wheel:

`https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp313-cp313-linux_x86_64.whl`

It does **not** use `sudo`, does **not** modify system Python, and does **not** install CUDA system packages.

## Run (one command)

Run this from inside `tools/flashattn_varlen_smoke_test/` (the same directory used for setup):

```bash
bash run_test.sh
```

`run_test.sh` runs `preflight.py` first and stops immediately if preflight fails. If preflight passes, it runs `test_varlen_attention.py` using `.venv/bin/python`.

## What the test checks

- Builds packed FP16 CUDA tensors for variable sequence lengths `[5, 3, 7]` (4 heads, head dim 32).
- Builds correct int32 `cu_seqlens` on GPU.
- Runs `flash_attn_varlen_func` (packed variable-length API).
- Runs `flash_attn_func` independently per sequence as a reference.
- Compares outputs with `torch.testing.assert_close(atol=3e-2, rtol=3e-2)`.
- Reports GPU/version/shape/timing/peak-memory details.

## Expected PASS (example)

```text
[run] Running preflight checks
...
PREFLIGHT: PASS
[run] Preflight passed. Running FlashAttention varlen smoke test
=== FlashAttention Varlen Smoke Test ===
GPU name: <your GPU>
GPU compute capability: 8.x
...
Numerical comparison (atol=3e-2, rtol=3e-2): PASS

RESULT: PASS
flash_attn_varlen_func produced correct, finite outputs matching per-sequence flash_attn_func references.
```

Actual GPU name/timing/memory values will vary by machine.

## Common errors

- **`Python 3.13.x is required...`** — The pinned wheel is for CPython 3.13 (`cp313`). Install Python 3.13 or set `PYTHON_BIN=/path/to/python3.13` before setup.
- **`Expected Linux x86_64...`** — Use native Linux x86_64 or WSL2 Ubuntu.
- **`CUDA is not available to PyTorch`** — Check NVIDIA driver, `nvidia-smi`, and WSL2 GPU passthrough.
- **`compute capability ... below required >= 8.0` / T4** — GPU is unsupported for this FlashAttention-2 wheel (T4 is SM75).
- **FlashAttention import/install failure** — Confirm Linux x86_64 + Python 3.13 + pinned `torch==2.6.0`; do not substitute a different wheel without team approval.
- **Numerical comparison failed** — Kernel ran but output mismatched the reference; send the full log.

## Send back to the team

Please send:
1. Full terminal output of `bash run_test.sh` (or the failure output).
2. GPU/machine info (GPU name, driver/CUDA shown, Linux/WSL2).
3. Final line: `RESULT: PASS` or `RESULT: FAIL` (include traceback if failed).
