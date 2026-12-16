#!/usr/bin/env python3
"""Generate the M4 closed-loop commitment-gap table and figure."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np

from drivesplit.calibration.closed_loop_gap import closed_loop_gap, load_junction_suite
from drivesplit.config import load_config

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def generate_gap(suite, out, cfg):
    df, dropped = load_junction_suite(suite)
    options = cfg["calibration"]["final"]
    corridor = cfg["policy"]["corridor"]
    bins = options["closed_loop_distance_bins_m"]
    table = closed_loop_gap(df, bins, (0, 5, 10, np.inf), corridor["reaction_time_s"],
                            corridor["max_decel_mps2"], cfg["calibration"]["oracle"]["v_turn_mps"])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "commitment_gap.csv", index=False)
    (out / "commitment_gap_counts.json").write_text(json.dumps({"n_attempts": len(df), **dropped}, indent=2),
                                                    encoding="utf-8")
    fig, ax = plt.subplots()
    for speed, rows in table.groupby("speed_bin"):
        ax.scatter(rows["config"].astype(str), rows["gap_m"], label=f"{speed} m/s")
    if not table.empty:
        ax.legend()
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(ylabel="D50 − feasibility distance (m)", xlabel="Configuration")
    ax.tick_params(axis="x", labelrotation=25)
    fig.savefig(out / "commitment_gap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junction-suite", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    generate_gap(args.junction_suite, args.out, load_config(args.config))


if __name__ == "__main__":
    main()
