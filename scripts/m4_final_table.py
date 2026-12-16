#!/usr/bin/env python3
"""Join frozen offline comparisons with the closed-loop gap and add paired waypoint CIs."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from drivesplit.calibration.audit_metrics import BASELINES, choose_baseline, csi, csi_ci
from drivesplit.config import load_config
from drivesplit.profiling.bootstrap import paired_bootstrap_ci
from scripts.m4_report import read_cis, table_rows, write_table

FIELDS = ("method", "rho_target", "config", "speed_bin", "ade_p", "ade_p_mean", "ade_p_lo", "ade_p_hi",
          "fde_p_mean", "fde_p_lo", "fde_p_hi", "n_paired", "csi", "csi_lo", "csi_hi", "cis", "attn_cmd",
          "llm_tflops", "kv_cache_mb", "ms_per_frame", "ms_source", "gap_m")


def _method_frames(run, cells, method, rho):
    frames = []
    for cell in cells:
        if cell["method"] == method and float(cell["rho_target"]) == rho:
            df = pd.read_parquet(run / cell["cell_id"] / "frames.parquet")
            frames.append(df.assign(seed=cell.get("seed", 42)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _true_frame_scores(df):
    if df.empty:
        return pd.DataFrame(columns=["ade_p", "fde_p"])
    true = df["commentary_mode"].eq("regen") & df["run_command"].eq(df["command"])
    # Draw each frame once in the paired bootstrap, even if it was run under several seeds.
    return df.loc[true].groupby("frame_id", sort=True)[["ade_p", "fde_p"]].median()


def _paired(method, vanilla, cfg):
    paired = method.join(vanilla, how="inner", lsuffix="_method", rsuffix="_vanilla").dropna()
    result = {"n_paired": len(paired)}
    if len(paired):
        profiling = cfg["profiling"]
        for metric in ("ade_p", "fde_p"):
            ci = paired_bootstrap_ci(paired[f"{metric}_method"], paired[f"{metric}_vanilla"],
                                     num_resamples=profiling["bootstrap_resamples"],
                                     confidence_level=profiling["confidence_level"],
                                     seed=cfg["experiment"]["default_seed"])
            result.update({f"{metric}_mean": ci.mean_diff, f"{metric}_lo": ci.ci_low, f"{metric}_hi": ci.ci_high})
    return result


def generate_final(run, out, cfg, *, baseline_run=None, cis_grid=None, gap_csv=None, profiler=None):
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    cells = summary["cells"]
    offline = table_rows(cells, read_cis(cis_grid, run=run))
    baseline_run = baseline_run or run
    baseline_cells = json.loads((baseline_run / "summary.json").read_text(encoding="utf-8"))["cells"]
    final = cfg["calibration"]["final"]
    best = final["best_baseline"] or summary.get("best_baseline") or choose_baseline(baseline_cells)
    if best not in BASELINES:
        raise ValueError(f"Unknown baseline {best!r}")
    print(f"Best baseline: {best}", flush=True)
    methods = {best if m == "best_baseline" else m for m in final["methods"]}
    vanilla = _true_frame_scores(_method_frames(run, cells, "vanilla", 1.0))
    gaps = pd.read_csv(gap_csv, dtype={"config": str}).to_dict("records") if gap_csv else []
    profiler_rows = (pd.read_csv(profiler).set_index(["method", "rho_target"])["ms_per_frame"].to_dict()
                     if profiler else {})
    rows, used_configs = [], set()
    for row in offline:
        method, rho = row["method"], row["rho_target"]
        if method not in methods or (summary.get("phase") != "phase2"
                                     and method != "vanilla" and rho not in final["rhos"]):
            continue
        key = f"{method}@{rho:g}"
        config = final["junction_config_ids"].get(key, key)
        exact_gaps = [g for g in gaps if g["config"] == config]
        used_configs.add(config)
        df = _method_frames(run, cells, method, rho)
        row.update(config=config, ms_source="wall-clock", **_paired(_true_frame_scores(df), vanilla, cfg))
        if {"d_junction_m", "oracle_sep_m", "y_end"}.issubset(df):
            profiling = cfg["profiling"]
            bounds = csi_ci(df, profiling["bootstrap_resamples"], profiling["confidence_level"],
                            cfg["experiment"]["default_seed"])
            value = csi(df)["csi"]
            row.update(csi=value if np.isfinite(value) else None, csi_lo=bounds["low"], csi_hi=bounds["high"])
        profiled_ms = profiler_rows.get((method, rho))
        if profiled_ms is not None and np.isfinite(profiled_ms):
            row.update(ms_per_frame=profiled_ms, ms_source="CUDA profiler")
        rows.extend([{**row, "speed_bin": g["speed_bin"], "gap_m": g["gap_m"]} for g in exact_gaps] or [row])
    rows.extend({"config": g["config"], "speed_bin": g["speed_bin"], "gap_m": g["gap_m"]}
                for g in gaps if g["config"] not in used_configs)
    for row in rows:
        if pd.isna(row.get("gap_m")):
            row["gap_m"] = None
    out.mkdir(parents=True, exist_ok=True)
    write_table(rows, FIELDS, out / "master_table",
                f"Selected baseline: {best}. Waypoint confidence intervals are for paired mean drift on common "
                "frames. CSI intervals are frame-bootstrapped. Closed-loop gaps are reported per speed bin.")
    (out / "baseline_selection.json").write_text(json.dumps({"best_baseline": best}, indent=2), encoding="utf-8")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--cis-grid", type=Path)
    parser.add_argument("--gap-csv", type=Path)
    parser.add_argument("--profiler", type=Path, help="CSV with method, rho_target and ms_per_frame")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    generate_final(args.run, args.out or args.run / "report", load_config(args.config),
                   baseline_run=args.baseline_run, cis_grid=args.cis_grid, gap_csv=args.gap_csv,
                   profiler=args.profiler)


if __name__ == "__main__":
    main()
