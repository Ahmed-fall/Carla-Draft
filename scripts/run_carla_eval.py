#!/usr/bin/env python3
"""Member 1: Workstation Closed-Loop CARLA + Bench2Drive Evaluation Runner.

Orchestrates reproducible Dev10 and Stratified 44-route evaluations across
fixed seeds (42, 43, 44) in both `standard` and `latency_injected` modes,
parses DS / SR / RC / IS / Comfortness / ms_per_frame, and logs every run to
`results/experiment_log.csv` (Integration Rule 4).

Supports `--launch-carla` so queued workstation jobs start CARLA 0.9.15
offscreen and cleanly terminate it on exit to free GPU VRAM for the next job
in `scripts/workstation_queue.py`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

from drivesplit.carla.metrics import (
    aggregate_multi_seed_results,
    compute_comfort_metrics,
    parse_bench2drive_results,
)
from drivesplit.config import load_config
from drivesplit.utils.experiment_logger import log_experiment_run


def build_leaderboard_command(
    *,
    bench2drive_root: Path,
    routes_xml: Path,
    agent_file: Path,
    config_path: Path,
    checkpoint_json: Path,
    host: str,
    port: int,
    tm_port: int,
    seed: int,
) -> List[str]:
    evaluator = bench2drive_root / "leaderboard" / "leaderboard" / "leaderboard_evaluator.py"
    return [
        sys.executable,
        str(evaluator),
        f"--routes={routes_xml}",
        "--repetitions=1",
        "--track=SENSORS",
        f"--checkpoint={checkpoint_json}",
        f"--agent={agent_file}",
        f"--agent-config={config_path}",
        f"--host={host}",
        f"--port={port}",
        f"--traffic-manager-port={tm_port}",
        f"--traffic-manager-seed={seed}",
        "--timeout=300",
    ]


def resolve_carla_pythonpaths(carla_root: Path) -> List[str]:
    """Return CARLA PythonAPI paths including any matching `.egg` archive in `dist/`."""
    paths = [str(carla_root / "PythonAPI" / "carla")]
    dist_dir = carla_root / "PythonAPI" / "carla" / "dist"
    eggs = sorted(glob.glob(str(dist_dir / "carla-*.egg")))
    paths.extend(eggs)
    paths.append(str(dist_dir))
    return paths


def aggregate_telemetry_dir(telemetry_dir: Path, dt_s: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    """Aggregate mean `ms_per_frame` and RMS longitudinal jerk across per-route telemetry JSONs."""
    files = sorted(telemetry_dir.glob("route_*_telemetry.json"))
    if not files:
        return None, None

    infer_times: List[float] = []
    route_jerks: List[float] = []
    for fpath in files:
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        steps = data.get("steps", [])
        speeds: List[float] = []
        for s in steps:
            t_ms = s.get("t_infer_ms")
            if isinstance(t_ms, (int, float)) and t_ms > 0:
                infer_times.append(float(t_ms))
            spd = s.get("ego_speed_mps")
            if isinstance(spd, (int, float)):
                speeds.append(float(spd))
        if len(speeds) >= 3:
            route_jerks.append(compute_comfort_metrics(speeds, dt_s=dt_s).rms_jerk_mps3)

    mean_ms = (sum(infer_times) / len(infer_times)) if infer_times else None
    mean_jerk = (sum(route_jerks) / len(route_jerks)) if route_jerks else None
    return mean_ms, mean_jerk


def _wait_for_port(host: str, port: int, timeout_s: float = 90.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2.0):
                return
        except OSError:
            time.sleep(2.0)
    raise TimeoutError(f"CARLA server on {host}:{port} did not become ready within {timeout_s:.0f}s.")


def _launch_carla_server(carla_root: Path, host: str, port: int, gpu_id: int) -> subprocess.Popen:
    carla_sh = carla_root / "CarlaUE4.sh"
    if not carla_sh.exists():
        raise FileNotFoundError(f"CarlaUE4.sh not found at {carla_sh}. Set CARLA_ROOT on the workstation.")
    cmd = [
        str(carla_sh),
        "-RenderOffScreen",
        "-nosound",
        f"-carla-rpc-port={port}",
        f"-graphicsadapter={gpu_id}",
    ]
    print(f"[carla-eval] Launching CARLA server: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    _wait_for_port(host, port)
    time.sleep(3.0)
    return proc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop CARLA + Bench2Drive evaluations (Member 1).")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--split", choices=("dev10", "stratified44"), default=None)
    parser.add_argument("--eval-mode", choices=("standard", "latency_injected"), default=None)
    parser.add_argument("--method", type=str, default=None, help="Override vision.method")
    parser.add_argument("--rho", type=float, default=None, help="Override vision.rho")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seeds (e.g. 42 43 44)")
    parser.add_argument("--synthetic-delay-ms", type=float, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--phase", type=str, default=None)
    parser.add_argument("--override", action="append", default=[], help="Extra key=value config overrides")
    parser.add_argument("--launch-carla", action="store_true", help="Auto-start & teardown CarlaUE4.sh (workstation)")
    parser.add_argument("--gpu", type=int, default=0, help="GPU adapter index when using --launch-carla")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without launching CARLA")
    args = parser.parse_args()

    overrides = list(args.override)
    if args.split:
        overrides.append(f"carla.split={args.split}")
    if args.eval_mode:
        overrides.append(f"carla.eval_mode={args.eval_mode}")
        overrides.append(f"carla.latency_wrapper.enabled={'true' if args.eval_mode == 'latency_injected' else 'false'}")
    if args.method:
        overrides.append(f"vision.method={args.method}")
    if args.rho is not None:
        overrides.append(f"vision.rho={args.rho}")
    if args.synthetic_delay_ms is not None:
        overrides.append(f"carla.latency_wrapper.synthetic_delay_ms={args.synthetic_delay_ms}")

    cfg = load_config(args.config, overrides=overrides)
    split = str(cfg["carla"]["split"])
    eval_mode = str(cfg["carla"]["eval_mode"])
    method = str(cfg["vision"]["method"])
    rho = float(cfg["vision"]["rho"])
    seeds = args.seeds if args.seeds else [int(s) for s in cfg["experiment"]["seeds"]]
    phase = args.phase or str(cfg["experiment"].get("phase", "phase0"))
    base_run_id = args.run_id or f"{method}_rho{rho:.2f}_{split}_{eval_mode}"

    repo_root = Path(__file__).resolve().parent.parent
    bench2drive_root = Path(cfg["paths"]["bench2drive_root"]).resolve()
    carla_root = Path(cfg["paths"]["carla_root"]).resolve()
    routes_xml = (repo_root / cfg["paths"]["route_splits_dir"] / f"{split}.xml").resolve()
    agent_file = (repo_root / "drivesplit" / "carla" / "simlingo_agent_adapter.py").resolve()
    out_dir = (repo_root / cfg["experiment"]["output_dir"] / base_run_id).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    host = str(cfg["carla"]["host"])
    port = int(cfg["carla"]["port"])
    tm_port = int(cfg["carla"]["traffic_manager_port"])
    dt_s = float(cfg["carla"].get("fixed_delta_seconds", 0.05))

    carla_proc: Optional[subprocess.Popen] = None
    try:
        if args.launch_carla and not args.dry_run:
            carla_proc = _launch_carla_server(carla_root, host=host, port=port, gpu_id=args.gpu)

        summaries = []
        for seed in seeds:
            run_id = f"{base_run_id}_s{seed}"
            ckpt_json = out_dir / f"{run_id}_results.json"
            telemetry_dir = out_dir / f"{run_id}_telemetry"

            seed_overrides = list(overrides) + [f"experiment.default_seed={seed}"]
            cmd = build_leaderboard_command(
                bench2drive_root=bench2drive_root,
                routes_xml=routes_xml,
                agent_file=agent_file,
                config_path=args.config.resolve(),
                checkpoint_json=ckpt_json,
                host=host,
                port=port,
                tm_port=tm_port,
                seed=seed,
            )

            env = os.environ.copy()
            python_paths = [
                str(repo_root),
                str(bench2drive_root / "leaderboard"),
                str(bench2drive_root / "scenario_runner"),
                *resolve_carla_pythonpaths(carla_root),
            ]
            if env.get("PYTHONPATH"):
                python_paths.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = ":".join(python_paths)
            env["CARLA_ROOT"] = str(carla_root)
            env["LEADERBOARD_ROOT"] = str(bench2drive_root / "leaderboard")
            env["SCENARIO_RUNNER_ROOT"] = str(bench2drive_root / "scenario_runner")
            env["DRIVESPLIT_OVERRIDES"] = ",".join(seed_overrides)
            env["DRIVESPLIT_TELEMETRY_DIR"] = str(telemetry_dir)

            print(f"[carla-eval] Seed {seed}: {' '.join(cmd)}")
            if args.dry_run:
                continue

            if not routes_xml.exists():
                raise FileNotFoundError(
                    f"Route split XML not found: {routes_xml}. Run scripts/prepare_route_splits.py first."
                )

            subprocess.run(cmd, env=env, check=True)
            summary = parse_bench2drive_results(ckpt_json)
            summaries.append(summary)
            mean_ms, mean_jerk = aggregate_telemetry_dir(telemetry_dir, dt_s=dt_s)

            log_experiment_run(
                run_id=run_id,
                member="M1",
                phase=phase,
                method=method,
                seed=seed,
                rho=rho,
                eval_mode=eval_mode,
                split=split,
                ds=summary.ds,
                sr=summary.sr,
                rc=summary.rc,
                is_score=summary.is_score,
                comfort_jerk=mean_jerk,
                ms_per_frame=mean_ms,
                notes=f"routes={summary.num_routes}",
                csv_path=repo_root / cfg["experiment"]["log_csv"],
            )
            print(
                f"[carla-eval] Logged {run_id}: "
                f"DS={summary.ds:.2f}, SR={summary.sr:.2f}%, RC={summary.rc:.2f}%, "
                f"IS={summary.is_score:.3f}, ms/frame={mean_ms if mean_ms is not None else -1:.2f}"
            )

        if summaries:
            agg = aggregate_multi_seed_results(summaries)
            print(
                f"[carla-eval] Multi-seed ({len(summaries)} seeds): "
                f"DS={agg['ds_mean']:.2f}±{agg['ds_std']:.2f}, "
                f"SR={agg['sr_mean']:.2f}±{agg['sr_std']:.2f}%, "
                f"RC={agg['rc_mean']:.2f}±{agg['rc_std']:.2f}%"
            )
    finally:
        if carla_proc is not None:
            print("[carla-eval] Shutting down CARLA server to release GPU VRAM...")
            carla_proc.terminate()
            try:
                carla_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                carla_proc.kill()


if __name__ == "__main__":
    main()
