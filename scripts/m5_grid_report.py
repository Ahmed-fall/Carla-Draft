"""Phase-1 grid report: seed-aggregated table and figures for one grid directory.

    python scripts/m5_grid_report.py results/<grid_id> [--out <dir>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drivesplit.causal.grid_report import write_grid_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("grid_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <grid_dir>/report")
    args = ap.parse_args()
    print(write_grid_report(args.grid_dir, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
