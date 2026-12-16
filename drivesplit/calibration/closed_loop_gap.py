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
    """Read CSV or M1 JSON trials enriched with seed, config and measured start speed."""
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
    required = {"config", "seed", "junction_id", "command", distance}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Junction attempt records are missing columns {sorted(missing)}")
    if "success" in df:
        success = _bool_column(df["success"])
    elif {"followed_command", "no_infractions"}.issubset(df):
        success = _bool_column(df["followed_command"]) & _bool_column(df["no_infractions"])
        if "route_completed" in df:
            success &= _bool_column(df["route_completed"])
    else:
        raise ValueError("Expected executed attempts with success or M1 trial outcome fields")
    df = df.assign(success=success).rename(columns={distance: "d_junction_m", "command": "run_command"})
    df["speed"] = pd.to_numeric(df.get("speed_mps", pd.Series(index=df.index, dtype=float)), errors="coerce")
    df["d_junction_m"] = pd.to_numeric(df["d_junction_m"], errors="coerce")
    bad_speed = ~np.isfinite(df["speed"]) | df["speed"].lt(0)
    bad_distance = ~np.isfinite(df["d_junction_m"]) | df["d_junction_m"].lt(0)
    stats = {"dropped_missing_speed": int(bad_speed.sum()), "dropped_missing_distance": int(bad_distance.sum())}
    columns = ["config", "seed", "junction_id", "run_command", "d_junction_m", "speed", "success"]
    return df.loc[~(bad_speed | bad_distance), columns].copy(), stats


def closed_loop_gap(df, distance_bins, speed_bins, reaction_s, max_decel, v_turn):
    attempts = df.assign(d_feas_m=[d_feas(v, reaction_s, max_decel, v_turn) for v in df["speed"]])
    tables = [commitment_gap_by_speed(group, distance_bins, speed_bins).assign(config=config)
              for config, group in attempts.groupby("config", sort=True)]
    columns = ["config", "speed_bin", "d50_m", "d_feas_median_m", "gap_m", "n_attempts"]
    return pd.concat(tables, ignore_index=True)[columns] if tables else pd.DataFrame(columns=columns)
