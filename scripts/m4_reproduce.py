#!/usr/bin/env python3
"""Rebuild the M4 paper tables and figures from frozen experiment outputs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drivesplit.config import DEFAULT_CONFIG_PATH, load_config
from drivesplit.utils.git_info import get_git_commit
from scripts.m4_commitment_gap import generate_gap
from scripts.m4_final_table import generate_final
from scripts.m4_report import generate_report


def reproduce(run, out, config, *, grid=None, junction_suite=None, baseline_run=None, profiler=None):
    cfg = load_config(config)
    generate_report(run, cis_grid=grid, out=out)
    gap = None
    if junction_suite:
        generate_gap(junction_suite, out, cfg)
        gap = out / "commitment_gap.csv"
    generate_final(run, out, cfg, baseline_run=baseline_run, cis_grid=grid, gap_csv=gap, profiler=profiler)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    manifest = {"git_commit": summary.get("git_commit") or get_git_commit(),
                "report_git_commit": get_git_commit(), "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--junction-suite", type=Path)
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--profiler", type=Path)
    args = parser.parse_args(argv)
    reproduce(args.run, args.out, args.config, grid=args.grid, junction_suite=args.junction_suite,
              baseline_run=args.baseline_run, profiler=args.profiler)


if __name__ == "__main__":
    main()
