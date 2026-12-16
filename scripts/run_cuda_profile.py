#!/usr/bin/env python3
"""Member 6 Phase 0 Gate: CUDA-Event Vision Stage Profiler & CSV Logger.

Measures `T_patch`, `T_ViT` (total vision forward), peak VRAM (GB), and
analytical Qwen2-0.5B KV-cache MB across registered vision methods and token
budgets `rho`. Enqueue on the workstation via `scripts/workstation_queue.py`
for authoritative GPU timing, or run with `--synthetic --iters 5` locally as a
smoke test.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from drivesplit.config import load_config
from drivesplit.interfaces import NavInput
from drivesplit.profiling.cuda_profiler import StageLatencyProfiler, estimate_kv_cache_mb
from drivesplit.profiling.dataloader import build_offline_dataloader
from drivesplit.registry import build_vision_module
from drivesplit.utils.experiment_logger import log_experiment_run
from drivesplit.utils.seeding import seed_everything


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Profile DriveSPLIT vision latency & VRAM (Member 6).")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--method", type=str, default="vanilla")
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic frames (local smoke test)")
    parser.add_argument("--log-csv", action="store_true", help="Append run to results/experiment_log.csv")
    parser.add_argument("--phase", type=str, default="phase0")
    parser.add_argument("--device", type=str, default=None, help="cuda | cpu (auto-detected by default)")
    args = parser.parse_args()

    seed_everything(args.seed)
    cfg = load_config(
        args.config,
        overrides=[f"vision.method={args.method}", f"vision.rho={args.rho}", "profiling.batch_size=1"],
    )
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    module = build_vision_module(cfg).to(device).eval()
    loader = build_offline_dataloader(cfg, synthetic=args.synthetic, num_synthetic=max(4, args.iters))
    batch = next(iter(loader))

    images = batch["images"].to(device)
    ego_state = batch["ego_state"].to(device)
    # Contract v2: a NavInput. The offline loader has no command column yet (FU-5), so the command
    # stays VOID unless the batch provides one.
    nav = NavInput.build(batch["target_points"], batch.get("command"), route_as="target_point").to(device)

    with torch.no_grad():
        for _ in range(args.warmup):
            _ = module(images, ego_state, nav, rho=args.rho)

    profiler = StageLatencyProfiler(use_cuda=(device.type == "cuda"))
    profiler.reset()
    last_aux = {}
    with torch.no_grad():
        for _ in range(args.iters):
            with profiler.measure("vision"):
                _, _, last_aux = module(images, ego_state, nav, rho=args.rho)

    stats = profiler.summarize()
    num_tokens = int(last_aux.get("num_tokens", cfg["vision"]["base_num_tokens"]))
    kv_mb = estimate_kv_cache_mb(num_tokens)

    print(
        f"[profile] method={args.method} rho={args.rho:.2f} device={device} | "
        f"p50={stats['vision_p50_ms']:.2f} ms, p95={stats['vision_p95_ms']:.2f} ms | "
        f"tokens={num_tokens} (eff_rho={last_aux.get('effective_rho', 0.0):.3f}) | "
        f"peak_vram={stats['peak_vram_gb']:.3f} GB | kv_cache={kv_mb:.3f} MB"
    )

    if args.log_csv:
        run_id = f"profile_{args.method}_rho{args.rho:.2f}_s{args.seed}"
        log_experiment_run(
            run_id=run_id,
            member="M6",
            phase=args.phase,
            method=args.method,
            seed=args.seed,
            rho=args.rho,
            eval_mode="profile",
            split="synthetic" if args.synthetic else "offline_10k",
            ms_per_frame=stats["vision_p50_ms"],
            t_vit_ms=stats["vision_p50_ms"],
            peak_vram_gb=stats["peak_vram_gb"],
            kv_cache_mb=kv_mb,
            notes=f"device={device};iters={args.iters};p95={stats['vision_p95_ms']:.2f}ms",
        )
        print(f"[profile] Logged {run_id} to results/experiment_log.csv")


if __name__ == "__main__":
    main()
