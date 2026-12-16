"""Compute M4's speed-stratified commitment gap from M1 attempt records."""

import json

import numpy as np
import pandas as pd

from drivesplit.calibration.audit_metrics import commitment_gap_by_speed
from drivesplit.calibration.oracle import d_feas


def _bool_column(series):
    values = series.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if values.isna().any():
        raise ValueError(f"Invalid outcome in {series.name}: expected true or false")
    return values.astype(bool)


def load_junction_suite(path):
    """Read CSV or M1 JSON trials enriched with seed, config and measured start speed.

    Returns ``(attempts, counts)``. Raises on a missing column or value; nothing is dropped.
    """
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            df = pd.DataFrame(payload)
        else:
            df = pd.DataFrame(payload.get("results", payload.get("trials", [])))
            for field in ("config", "seed"):
                if field not in df and field in payload:
                    df[field] = payload[field]
    else:
        df = pd.read_csv(path)

    distance = "start_distance_m" if "start_distance_m" in df else "distance_m"
    # Every attempt needs these. A missing column or value raises: silently dropping rows would bias
    # D50 (e.g. no speed_mps column at all used to drop every attempt).
    required = ["config", "seed", "junction_id", "command", distance, "speed_mps"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Junction attempt records are missing columns {missing}; M1's junction-suite export "
                         "must include config, seed and the measured start speed_mps for every attempt")
    if "success" in df:
        success = _bool_column(df["success"])
    elif {"followed_command", "no_infractions"}.issubset(df):
        success = _bool_column(df["followed_command"]) & _bool_column(df["no_infractions"])
        if "route_completed" in df:
            success &= _bool_column(df["route_completed"])
    else:
        raise ValueError("Expected executed attempts with success or M1 trial outcome fields")
    df = df.assign(success=success).rename(columns={distance: "d_junction_m", "command": "run_command"})
    df["speed"] = pd.to_numeric(df["speed_mps"], errors="coerce")
    df["d_junction_m"] = pd.to_numeric(df["d_junction_m"], errors="coerce")
    bad = {
        "speed_mps": ~np.isfinite(df["speed"]) | df["speed"].lt(0),
        distance: ~np.isfinite(df["d_junction_m"]) | df["d_junction_m"].lt(0),
        **{c: df[c].isna() for c in ("config", "seed", "junction_id")},
    }
    problems = {c: df.loc[m, "junction_id"].astype(str).tolist() for c, m in bad.items() if m.any()}
    if problems:
        raise ValueError(f"Junction attempts with missing or invalid values (column -> junction ids): {problems}")
    columns = ["config", "seed", "junction_id", "run_command", "d_junction_m", "speed", "success"]
    return df[columns].copy(), {"n_attempts": len(df)}


def closed_loop_gap(df, distance_bins, speed_bins, reaction_s, max_decel, v_turn):
    attempts = df.assign(d_feas_m=[d_feas(v, reaction_s, max_decel, v_turn) for v in df["speed"]])
    tables = [commitment_gap_by_speed(group, distance_bins, speed_bins).assign(config=config)
              for config, group in attempts.groupby("config", sort=True)]
    columns = ["config", "speed_bin", "d50_m", "d_feas_median_m", "gap_m", "n_attempts"]
    return pd.concat(tables, ignore_index=True)[columns] if tables else pd.DataFrame(columns=columns)
