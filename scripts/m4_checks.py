#!/usr/bin/env python3
"""Print setup checks A-C for the SimLingo fork; exit 1 on any failure, 2 on bad usage."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from drivesplit.calibration.checks import run_checks  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hydra-config", type=Path, default=None,
                    help="checkpoint .hydra/config.yaml (default: derived from $SIMLINGO_CKPT_FILE)")
    args = ap.parse_args(argv)
    hydra = args.hydra_config
    if hydra is None:
        ckpt = os.environ.get("SIMLINGO_CKPT_FILE")
        if not ckpt:
            print("error: pass --hydra-config or set SIMLINGO_CKPT_FILE", file=sys.stderr)
            return 2
        parents = Path(ckpt).parents
        if len(parents) < 3:
            print(f"error: SIMLINGO_CKPT_FILE={ckpt!r} needs at least 3 parent directories; pass --hydra-config", file=sys.stderr)
            return 2
        hydra = parents[2] / ".hydra" / "config.yaml"
    if not Path(hydra).is_file():
        print(f"error: hydra config is not a file: {hydra}", file=sys.stderr)
        return 2
    try:
        results = run_checks(hydra)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for r in results:
        print(f"{r.name:<4} {'OK  ' if r.ok else 'FAIL'}  {r.detail}")
    failed = [r.name for r in results if not r.ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} OK" + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
