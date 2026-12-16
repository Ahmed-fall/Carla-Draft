#!/usr/bin/env python3
"""Workstation Sequential GPU Queue CLI (Integration Rule 2).

Use on the shared 24 GB+ GPU workstation so long PPO training runs, CUDA
profiling sweeps, and multi-seed CARLA rollouts run strictly one at a time
without crashing VRAM.

Examples:
    # Submit a Member 1 CARLA evaluation job
    python3 scripts/workstation_queue.py submit --member M1 --type carla_eval \\
        -- python3 scripts/run_carla_eval.py --split dev10 --method vanilla --rho 1.0 --seeds 42

    # Inspect queue status
    python3 scripts/workstation_queue.py list

    # Run all queued jobs sequentially on GPU 0 (run inside tmux/screen on workstation)
    python3 scripts/workstation_queue.py drain --gpu 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from drivesplit.utils.gpu_queue import WorkstationGPUQueue


def main() -> None:
    parser = argparse.ArgumentParser(description="DriveSPLIT Workstation Sequential GPU Queue.")
    parser.add_argument("--queue-dir", type=Path, default=Path(".gpu_queue"))
    sub = parser.add_subparsers(dest="action", required=True)

    p_sub = sub.add_parser("submit", help="Enqueue a command for sequential workstation execution.")
    p_sub.add_argument("--member", required=True, choices=("M1", "M2", "M3", "M4", "M5", "M6"))
    p_sub.add_argument(
        "--type",
        dest="job_type",
        default="other",
        choices=("train_ppo", "train_warmstart", "carla_eval", "junction_suite", "profile", "causal_audit", "other"),
    )
    p_sub.add_argument("--notes", default="")
    p_sub.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with --)")

    p_list = sub.add_parser("list", help="List queued/running/finished jobs.")
    p_list.add_argument("--status", default=None)

    p_next = sub.add_parser("run-next", help="Run the oldest queued job under exclusive GPU lock.")
    p_next.add_argument("--gpu", type=int, default=0)

    p_drain = sub.add_parser("drain", help="Run all queued jobs sequentially until empty.")
    p_drain.add_argument("--gpu", type=int, default=0)

    p_cancel = sub.add_parser("cancel", help="Cancel a queued job by ID.")
    p_cancel.add_argument("job_id")

    args = parser.parse_args()
    q = WorkstationGPUQueue(args.queue_dir)

    if args.action == "submit":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("Provide a command after `--`, e.g. `-- python3 scripts/run_carla_eval.py ...`")
        job = q.submit(member=args.member, job_type=args.job_type, command=cmd, notes=args.notes)
        print(f"[queue] Submitted {job.job_id} ({job.member}/{job.job_type}): {' '.join(job.command)}")
        print(f"[queue] Log file: {job.log_file}")

    elif args.action == "list":
        jobs = q.list_jobs(status=args.status)
        if not jobs:
            print("[queue] No jobs found.")
            return
        print(f"{'JOB_ID':32s} {'MEM':4s} {'TYPE':15s} {'STATUS':10s} {'EXIT':5s} COMMAND")
        for j in jobs:
            rc = "" if j.exit_code is None else str(j.exit_code)
            print(f"{j.job_id:32s} {j.member:4s} {j.job_type:15s} {j.status:10s} {rc:5s} {' '.join(j.command)}")

    elif args.action == "run-next":
        job = q.run_next(gpu_id=args.gpu)
        if job is None:
            print("[queue] Queue is empty.")
        else:
            print(f"[queue] Finished {job.job_id} -> {job.status} (exit={job.exit_code}, log={job.log_file})")

    elif args.action == "drain":
        done = q.drain(gpu_id=args.gpu)
        print(f"[queue] Drained {len(done)} job(s).")
        for j in done:
            print(f"  - {j.job_id}: {j.status} (exit={j.exit_code}, log={j.log_file})")

    elif args.action == "cancel":
        ok = q.cancel(args.job_id)
        print(f"[queue] Cancel {args.job_id}: {'OK' if ok else 'not found or not queued'}")


if __name__ == "__main__":
    main()
