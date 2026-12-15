"""Phase-1 report: tables and figures for one run directory.

    python scripts/m5_phase1_report.py results/<run_id> [--out <dir>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drivesplit.causal.report import write_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <run_dir>/report")
    args = ap.parse_args()
    print(write_report(args.run_dir, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
