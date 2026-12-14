"""Extract only the phase-0 sample frames (rgb/, measurements/, commentary/) from the SimLingo shards.

The archives are read in streaming mode and never modified. Example:
    python scripts/m5_extract_frames.py \
        --csv "D:/workstation/Carla Research/datasets/simlingo_index/phase0_sample_1000.csv" \
        --archives "D:/workstation/Carla Research/datasets" \
        --out "D:/workstation/Carla Research/m5_extracted"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drivesplit.causal.data import extract_frames  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="Sample CSV with an rgb_path column")
    ap.add_argument("--archives", required=True, help="Folder with data_*/commentary_* .tar.gz shards (read-only)")
    ap.add_argument("--out", required=True, help="Output folder (must be outside --archives)")
    args = ap.parse_args()
    stats = extract_frames(args.csv, args.archives, args.out)
    print(json.dumps(stats, indent=2))
    return 0 if not stats["missing"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
