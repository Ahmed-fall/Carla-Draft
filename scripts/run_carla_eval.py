#!/usr/bin/env python3
"""Member 1: Closed-Loop CARLA + Bench2Drive Evaluation Runner.

Orchestrates reproducible Dev10 and Stratified 44-route evaluations across
fixed seeds (42, 43, 44) in both `standard` and `latency_injected` modes,
parses DS / SR / RC / IS / Comfortness, and logs every run to
`results/experiment_log.csv` (Integration Rule 3).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List

from drivesplit.carla.metrics import aggregate_multi_seed_results, parse_bench2drive_results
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

    summaries = []
    for seed in seeds:
        run_id = f"{base_run_id}_s{seed}"
        ckpt_json = out_dir / f"{run_id}_results.json"
        telemetry_json = out_dir / f"{run_id}_telemetry.json"

        seed_overrides = list(overrides) + [f"experiment.default_seed={seed}"]
        cmd = build_leaderboard_command(
            bench2drive_root=bench2drive_root,
            routes_xml=routes_xml,
            agent_file=agent_file,
            config_path=args.config.resolve(),
            checkpoint_json=ckpt_json,
            host=str(cfg["carla"]["host"]),
            port=int(cfg["carla"]["port"]),
            tm_port=int(cfg["carla"]["traffic_manager_port"]),
            seed=seed,
        )

        env = os.environ.copy()
        python_paths = [
            str(repo_root),
            str(bench2drive_root / "leaderboard"),
            str(bench2drive_root / "scenario_runner"),
            str(carla_root / "PythonAPI" / "carla"),
            str(carla_root / "PythonAPI" / "carla" / "dist"),
        ]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(python_paths)
        env["DRIVESPLIT_OVERRIDES"] = ",".join(seed_overrides)
        env["DRIVESPLIT_TELEMETRY_OUT"] = str(telemetry_json)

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
            notes=f"routes={summary.num_routes}",
            csv_path=repo_root / cfg["experiment"]["log_csv"],
        )
        print(
            f"[carla-eval] Logged {run_id}: "
            f"DS={summary.ds:.2f}, SR={summary.sr:.2f}%, RC={summary.rc:.2f}%, IS={summary.is_score:.3f}"
        )

    if summaries:
        agg = aggregate_multi_seed_results(summaries)
        print(
            f"[carla-eval] Multi-seed ({len(summaries)} seeds): "
            f"DS={agg['ds_mean']:.2f}±{agg['ds_std']:.2f}, "
            f"SR={agg['sr_mean']:.2f}±{agg['sr_std']:.2f}%, "
            f"RC={agg['rc_mean']:.2f}±{agg['rc_std']:.2f}%"
        )


if __name__ == "__main__":
    main()
