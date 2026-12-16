#!/usr/bin/env python3
"""Sample junction frames for the offline command-swap audit; exit 2 on bad usage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from drivesplit.calibration.junctions import sample_junction_frames  # noqa: E402
from drivesplit.config import load_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index-csv", type=Path, required=True, help="M6 frame_index.csv")
    ap.add_argument("--out", type=Path, default=None, help="default: calibration.audit.frames_csv")
    ap.add_argument("--seed", type=int, default=None, help="default: experiment.default_seed")
    ap.add_argument("--config", type=Path, default=REPO / "config.yaml")
    args = ap.parse_args(argv)

    if not args.index_csv.is_file():
        print(f"error: index CSV is not a file: {args.index_csv}", file=sys.stderr)
        return 2
    if not args.config.is_file():
        print(f"error: config is not a file: {args.config}", file=sys.stderr)
        return 2
    cfg = load_config(args.config)
    audit = cfg["calibration"]["audit"]
    seed = args.seed if args.seed is not None else int(cfg["experiment"]["default_seed"])
    out = REPO / (args.out if args.out is not None else Path(audit["frames_csv"]))  # absolute paths pass through

    try:
        frames, counts = sample_junction_frames(
            args.index_csv, audit["junction_bins_m"], int(audit["n_frames"]), seed
        )
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    frames.to_csv(out, index=False)
    print(counts.to_string(index=False))
    print(f"\nwrote {len(frames)} frames to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
