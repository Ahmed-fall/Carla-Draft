#!/usr/bin/env python3
"""Extract SimLingo box files (boxes/*.json.gz) for the frames of a sample CSV (M3 hazard recall).

    python scripts/m3_extract_boxes.py --csv data/simlingo_index/phase0_sample_1000.csv \
        --archives /path/to/simlingo/shards --out data/m5_extracted

Archives are read-only; boxes land next to the rgb/ folders M5's scripts/m5_extract_frames.py wrote.
"""

from __future__ import annotations

import argparse
import json
import sys

from drivesplit.policy.hazards import extract_boxes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--archives", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = extract_boxes(args.csv, args.archives, args.out)
    print(json.dumps({k: v if k != "missing" else len(v) for k, v in res.items()}, indent=2))
    if res["missing"]:
        print(f"{len(res['missing'])} box files not found in the archives (first: {res['missing'][0]})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
