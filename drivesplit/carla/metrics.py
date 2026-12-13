"""Closed-Loop CARLA / Bench2Drive Metrics & Comfortness Calculator (Member 1).

Computes all Member 1 metrics from Bench2Drive evaluation JSONs + latency telemetry:
  - Driving Score (DS)
  - Success Rate (SR ± std across seeds)
  - Route Completion (RC)
  - Infraction Score (IS)
  - Comfortness (RMS/p95 longitudinal jerk and acceleration)
  - Stopping distance on emergency-braking routes
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from drivesplit.carla.latency_wrapper import StepTimingRecord


@dataclass
class ClosedLoopSummary:
    """Aggregated closed-loop driving metrics over one evaluation run."""

    num_routes: int
    ds: float
    sr: float
    rc: float
    is_score: float
    route_ds: List[float]
    route_sr: List[float]
    route_rc: List[float]
    route_is: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComfortMetrics:
    """Kinematic comfortness metrics derived from 20 Hz step telemetry."""

    rms_accel_mps2: float
    max_accel_mps2: float
    rms_jerk_mps3: float
    p95_jerk_mps3: float
    max_jerk_mps3: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _is_route_success(record: Dict[str, Any]) -> bool:
    """Bench2Drive route success criterion: RC >= 99.9% and zero infractions (IS >= 0.9999)."""
    status = str(record.get("status", ""))
    scores = record.get("scores", {})
    rc = float(scores.get("score_route", 0.0))
    inf_score = float(scores.get("score_penalty", 0.0))
    if "Completed" in status and rc >= 99.9 and inf_score >= 0.9999:
        return True
    return rc >= 99.9 and inf_score >= 0.9999


def parse_bench2drive_results(results_json: Union[str, Path]) -> ClosedLoopSummary:
    """Parse a CARLA Leaderboard / Bench2Drive results JSON file into DS, SR, RC, IS."""
    path = Path(results_json)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    records = data.get("_checkpoint", {}).get("records", [])
    if not records:
        raise ValueError(f"No route records found in {path}")

    route_ds: List[float] = []
    route_sr: List[float] = []
    route_rc: List[float] = []
    route_is: List[float] = []

    for rec in records:
        scores = rec.get("scores", {})
        route_ds.append(float(scores.get("score_composed", 0.0)))
        route_rc.append(float(scores.get("score_route", 0.0)))
        route_is.append(float(scores.get("score_penalty", 0.0)))
        route_sr.append(100.0 if _is_route_success(rec) else 0.0)

    n = len(records)
    return ClosedLoopSummary(
        num_routes=n,
        ds=sum(route_ds) / n,
        sr=sum(route_sr) / n,
        rc=sum(route_rc) / n,
        is_score=sum(route_is) / n,
        route_ds=route_ds,
        route_sr=route_sr,
        route_rc=route_rc,
        route_is=route_is,
    )


def compute_comfort_metrics(
    speeds_mps: Sequence[float],
    dt_s: float = 0.05,
) -> ComfortMetrics:
    """Compute longitudinal acceleration and jerk comfortness metrics from speed trace."""
    if dt_s <= 0:
        raise ValueError(f"dt_s must be > 0, got {dt_s}")
    if len(speeds_mps) < 3:
        return ComfortMetrics(0.0, 0.0, 0.0, 0.0, 0.0)

    accels = [(speeds_mps[i] - speeds_mps[i - 1]) / dt_s for i in range(1, len(speeds_mps))]
    jerks = [(accels[i] - accels[i - 1]) / dt_s for i in range(1, len(accels))]

    abs_accels = [abs(a) for a in accels]
    abs_jerks = sorted(abs(j) for j in jerks)
    rms_accel = math.sqrt(sum(a * a for a in accels) / len(accels))
    rms_jerk = math.sqrt(sum(j * j for j in jerks) / len(jerks))
    p95_idx = min(len(abs_jerks) - 1, int(round(0.95 * (len(abs_jerks) - 1))))

    return ComfortMetrics(
        rms_accel_mps2=rms_accel,
        max_accel_mps2=max(abs_accels),
        rms_jerk_mps3=rms_jerk,
        p95_jerk_mps3=abs_jerks[p95_idx],
        max_jerk_mps3=abs_jerks[-1],
    )


def compute_stopping_distance(
    telemetry: Sequence[StepTimingRecord],
    *,
    dt_s: float = 0.05,
    stop_speed_threshold_mps: float = 0.1,
) -> Optional[float]:
    """Compute stopping distance (m) from first `hazard_active=True` tick until vehicle stops.

    Uses Euclidean XY displacement when `ego_pos_x`/`ego_pos_y` are recorded,
    falling back to trapezoidal integration of `ego_speed_mps`.
    """
    hazard_idx: Optional[int] = None
    for idx, rec in enumerate(telemetry):
        if rec.hazard_active:
            hazard_idx = idx
            break
    if hazard_idx is None:
        return None

    stop_idx: Optional[int] = None
    for idx in range(hazard_idx, len(telemetry)):
        spd = telemetry[idx].ego_speed_mps
        if spd is not None and spd <= stop_speed_threshold_mps:
            stop_idx = idx
            break
    if stop_idx is None:
        stop_idx = len(telemetry) - 1

    start = telemetry[hazard_idx]
    end = telemetry[stop_idx]
    if (
        start.ego_pos_x is not None
        and start.ego_pos_y is not None
        and end.ego_pos_x is not None
        and end.ego_pos_y is not None
    ):
        return math.hypot(end.ego_pos_x - start.ego_pos_x, end.ego_pos_y - start.ego_pos_y)

    # Fallback: integrate speed trace
    dist = 0.0
    for i in range(hazard_idx + 1, stop_idx + 1):
        v0 = telemetry[i - 1].ego_speed_mps or 0.0
        v1 = telemetry[i].ego_speed_mps or 0.0
        dist += 0.5 * (v0 + v1) * dt_s
    return dist


def aggregate_multi_seed_results(
    summaries: Sequence[ClosedLoopSummary],
) -> Dict[str, float]:
    """Aggregate DS, SR (± std), RC, IS across fixed seeds (42, 43, 44)."""
    if not summaries:
        raise ValueError("summaries cannot be empty")

    def _mean_std(vals: List[float]) -> tuple[float, float]:
        mean_val = sum(vals) / len(vals)
        std_val = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return mean_val, std_val

    ds_mean, ds_std = _mean_std([s.ds for s in summaries])
    sr_mean, sr_std = _mean_std([s.sr for s in summaries])
    rc_mean, rc_std = _mean_std([s.rc for s in summaries])
    is_mean, is_std = _mean_std([s.is_score for s in summaries])

    return {
        "num_seeds": float(len(summaries)),
        "ds_mean": ds_mean,
        "ds_std": ds_std,
        "sr_mean": sr_mean,
        "sr_std": sr_std,
        "rc_mean": rc_mean,
        "rc_std": rc_std,
        "is_mean": is_mean,
        "is_std": is_std,
    }
