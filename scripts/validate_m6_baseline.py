"""Validate the canonical M6 Phase 0 ledger rows without external dependencies."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


PRIMARY = "aefd3794eff84fd691876be91e36a90e"
PILOT = "98ceb830e4ae41b7945b8237c17be0dd"


def validate(path: Path) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)

    if len(fields) != 64:
        raise ValueError(f"expected 64 shared-log columns, found {len(fields)}")
    run_ids = [row["run_id"] for row in rows]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("duplicate run_id detected")
    if PRIMARY not in run_ids:
        raise ValueError("10K primary baseline is missing")
    if PILOT not in run_ids:
        raise ValueError("100-frame historical pilot is missing")

    primary = next(row for row in rows if row["run_id"] == PRIMARY)
    checks = {
        "number_of_frames": "10000",
        "gpu_name": "Tesla T4",
        "precision": "float16",
        "attention_backend": "eager",
        "vision_tokens": "512.0",
        "status": "complete",
    }
    for field, expected in checks.items():
        if primary[field] != expected:
            raise ValueError(f"10K {field}: expected {expected!r}, found {primary[field]!r}")
    for field in ("ms_per_frame", "t_vit_ms", "t_prefill_ms", "t_decode_ms",
                  "total_gpu_latency_ms", "reference_waypoint_ade_m",
                  "reference_waypoint_fde_m"):
        if not primary[field]:
            raise ValueError(f"10K {field} is empty")

    print(f"validated {len(rows)} runs, {len(fields)} columns")
    print(f"primary={PRIMARY} pilot={PILOT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path, default=Path("results/experiment_log.csv"))
    args = parser.parse_args()
    validate(args.csv)


if __name__ == "__main__":
    main()
