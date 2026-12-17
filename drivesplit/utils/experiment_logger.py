"""Shared CSV experiment logger (Integration Rule 4).

Every GPU / CARLA run logs run_id, git_commit, seed, rho, ADE/FDE or DS/SR/PSR,
CSI/CIS/CFR/D50, and ms/frame into `results/experiment_log.csv` before results
are discussed at check-ins.
"""

from __future__ import annotations

import csv
try:
    import fcntl
except ImportError:  # Windows: M5's msvcrt stand-in (drivesplit/causal/winlock.py)
    from drivesplit.causal.winlock import install

    install()
    import fcntl
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from drivesplit.utils.git_info import get_git_commit, is_git_dirty

LEGACY_EXPERIMENT_LOG_COLUMNS: List[str] = [
    "run_id",
    "timestamp_utc",
    "git_commit",
    "git_dirty",
    "member",
    "phase",
    "method",
    "seed",
    "rho",
    "eval_mode",
    "split",
    "ade",
    "fde",
    "csi",
    "cis",
    "cfr",
    "ds",
    "sr",
    "rc",
    "is_score",
    "psr",
    "d50_m",
    "d_feas_m",
    "commitment_gap_m",
    "comfort_jerk",
    "stopping_dist_m",
    "ms_per_frame",
    "t_vit_ms",
    "t_prefill_ms",
    "t_decode_ms",
    "peak_vram_gb",
    "kv_cache_mb",
    "budget_error",
    "d_cmd",
    "cmd_attn_mass",
    "shortcut_ratio",
    "injection_ade",
    "notes",
]

PROFILING_COLUMNS = [
    "number_of_frames",
    "gpu_name",
    "precision",
    "attention_backend",
    "batch_size",
    "p50_latency_ms",
    "p95_latency_ms",
    "total_gpu_latency_ms",
    "latency_std_ms",
    "fps",
    "vision_percent",
    "peak_allocated_vram_mb",
    "peak_reserved_vram_mb",
    "action_llm_latency_ms",
    "patchifier_latency_ms",
    "load_latency_ms",
    "h2d_latency_ms",
    "input_tokens",
    "output_tokens",
    "vision_tokens",
    "reference_waypoint_ade_m",
    "reference_waypoint_fde_m",
    "simlingo_commit",
    "checkpoint",
    "dataset_version",
    "status",
]
EXPERIMENT_LOG_COLUMNS = LEGACY_EXPERIMENT_LOG_COLUMNS + PROFILING_COLUMNS

DEFAULT_LOG_CSV = Path(__file__).resolve().parent.parent.parent / "results" / "experiment_log.csv"


def _fmt(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float):
        return f"{val:.6g}"
    return str(val)


def log_experiment_run(
    *,
    run_id: str,
    member: str,
    phase: str,
    method: str,
    seed: int,
    rho: float,
    eval_mode: str = "offline",
    split: str = "",
    ade: Optional[float] = None,
    fde: Optional[float] = None,
    csi: Optional[float] = None,
    cis: Optional[float] = None,
    cfr: Optional[float] = None,
    ds: Optional[float] = None,
    sr: Optional[float] = None,
    rc: Optional[float] = None,
    is_score: Optional[float] = None,
    psr: Optional[float] = None,
    d50_m: Optional[float] = None,
    d_feas_m: Optional[float] = None,
    commitment_gap_m: Optional[float] = None,
    comfort_jerk: Optional[float] = None,
    stopping_dist_m: Optional[float] = None,
    ms_per_frame: Optional[float] = None,
    t_vit_ms: Optional[float] = None,
    t_prefill_ms: Optional[float] = None,
    t_decode_ms: Optional[float] = None,
    peak_vram_gb: Optional[float] = None,
    kv_cache_mb: Optional[float] = None,
    budget_error: Optional[float] = None,
    d_cmd: Optional[float] = None,
    cmd_attn_mass: Optional[float] = None,
    shortcut_ratio: Optional[float] = None,
    injection_ade: Optional[float] = None,
    notes: str = "",
    csv_path: Optional[Union[str, Path]] = None,
    git_commit: Optional[str] = None,
    git_dirty: Optional[bool] = None,
    profiling_metrics: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Append one run row to the shared CSV log with advisory file locking."""
    target = Path(csv_path) if csv_path is not None else DEFAULT_LOG_CSV
    target.parent.mkdir(parents=True, exist_ok=True)

    if commitment_gap_m is None and d50_m is not None and d_feas_m is not None:
        commitment_gap_m = float(d50_m) - float(d_feas_m)

    row: Dict[str, str] = {
        "run_id": _fmt(run_id),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit if git_commit is not None else get_git_commit(),
        "git_dirty": str(bool(is_git_dirty() if git_dirty is None else git_dirty)).lower(),
        "member": _fmt(member),
        "phase": _fmt(phase),
        "method": _fmt(method),
        "seed": _fmt(seed),
        "rho": _fmt(float(rho)),
        "eval_mode": _fmt(eval_mode),
        "split": _fmt(split),
        "ade": _fmt(ade),
        "fde": _fmt(fde),
        "csi": _fmt(csi),
        "cis": _fmt(cis),
        "cfr": _fmt(cfr),
        "ds": _fmt(ds),
        "sr": _fmt(sr),
        "rc": _fmt(rc),
        "is_score": _fmt(is_score),
        "psr": _fmt(psr),
        "d50_m": _fmt(d50_m),
        "d_feas_m": _fmt(d_feas_m),
        "commitment_gap_m": _fmt(commitment_gap_m),
        "comfort_jerk": _fmt(comfort_jerk),
        "stopping_dist_m": _fmt(stopping_dist_m),
        "ms_per_frame": _fmt(ms_per_frame),
        "t_vit_ms": _fmt(t_vit_ms),
        "t_prefill_ms": _fmt(t_prefill_ms),
        "t_decode_ms": _fmt(t_decode_ms),
        "peak_vram_gb": _fmt(peak_vram_gb),
        "kv_cache_mb": _fmt(kv_cache_mb),
        "budget_error": _fmt(budget_error),
        "d_cmd": _fmt(d_cmd),
        "cmd_attn_mass": _fmt(cmd_attn_mass),
        "shortcut_ratio": _fmt(shortcut_ratio),
        "injection_ade": _fmt(injection_ade),
        "notes": _fmt(notes),
    }

    profiling_metrics = profiling_metrics or {}
    unknown = profiling_metrics.keys() - set(PROFILING_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown profiling columns: {sorted(unknown)}")
    row.update({field: _fmt(value) for field, value in profiling_metrics.items()})

    with target.open("a+", encoding="utf-8", newline="") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            is_empty = len(fh.read(1)) == 0
            columns = EXPERIMENT_LOG_COLUMNS
            if not is_empty:
                # Appending to a file written with another column set would silently misalign rows.
                fh.seek(0)
                header = next(csv.reader(fh), [])
                if header == LEGACY_EXPERIMENT_LOG_COLUMNS and not profiling_metrics:
                    columns = LEGACY_EXPERIMENT_LOG_COLUMNS
                elif header != EXPERIMENT_LOG_COLUMNS:
                    raise RuntimeError(
                        f"{target} header does not match EXPERIMENT_LOG_COLUMNS "
                        f"({len(header)} vs {len(EXPERIMENT_LOG_COLUMNS)} columns). Move the old log "
                        "aside (it stays readable) and start a new one; never append across schemas."
                    )
            fh.seek(0, 2)
            writer = csv.DictWriter(fh, fieldnames=columns)
            if is_empty:
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    return row


def read_experiment_log(csv_path: Optional[Union[str, Path]] = None) -> List[Dict[str, str]]:
    """Read all rows from the shared experiment CSV log."""
    target = Path(csv_path) if csv_path is not None else DEFAULT_LOG_CSV
    if not target.exists():
        return []
    with target.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
