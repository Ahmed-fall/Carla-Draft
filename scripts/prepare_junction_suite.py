#!/usr/bin/env python3
"""Prepare Member 1's Scoped Junction Command-Switching Suite Manifest (<= 20x3x2 = 120 runs)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drivesplit.carla.junction_suite import (
    build_capped_junction_suite,
    save_junction_suite_manifest,
)
from drivesplit.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Member 1 junction command-switching suite manifest.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("configs/routes/junction_suite.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    jcfg = cfg.get("carla", {}).get("junction_suite", {})
    specs = build_capped_junction_suite(
        max_junctions=int(jcfg.get("max_junctions", 20)),
        distances_m=tuple(float(d) for d in jcfg.get("distances_m", [15.0, 30.0, 50.0])),
        exits_per_junction=int(jcfg.get("exits_per_junction", 2)),
    )
    out = save_junction_suite_manifest(specs, args.output)
    print(
        f"[junction-suite] Wrote {len(specs)} trials "
        f"({len({s.junction_id for s in specs})} junctions x "
        f"{len({s.distance_m for s in specs})} distances x "
        f"{int(jcfg.get('exits_per_junction', 2))} exits) -> {out}"
    )


if __name__ == "__main__":
    main()
