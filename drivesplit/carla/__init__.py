"""Member 1: CARLA 0.9.15 + Bench2Drive simulation, splits, junction suite, metrics, and latency wrapper.

Note: All modules here are pure-Python/CARLA-free at import time so laptops can
develop, generate splits/manifests, and run all unit tests without CARLA installed.
Actual closed-loop rollouts execute on the shared GPU workstation.
"""

from drivesplit.carla.junction_suite import (
    JunctionSuiteSummary,
    JunctionTrialResult,
    JunctionTrialSpec,
    build_capped_junction_suite,
    estimate_d50_distance,
    evaluate_junction_suite,
    save_junction_suite_manifest,
)
from drivesplit.carla.latency_wrapper import (
    ControlCommand,
    FIFOLatencyBuffer,
    LatencyInjectedAgent,
    StepTimingRecord,
    compute_delay_ticks,
)
from drivesplit.carla.metrics import (
    ClosedLoopSummary,
    ComfortMetrics,
    aggregate_multi_seed_results,
    compute_comfort_metrics,
    compute_stopping_distance,
    parse_bench2drive_results,
)
from drivesplit.carla.route_splits import (
    BENCH2DRIVE_44_SCENARIOS,
    EMERGENCY_BRAKE_SCENARIOS,
    create_dev10_split,
    create_stratified44_split,
)

__all__ = [
    "BENCH2DRIVE_44_SCENARIOS",
    "ClosedLoopSummary",
    "ComfortMetrics",
    "ControlCommand",
    "EMERGENCY_BRAKE_SCENARIOS",
    "FIFOLatencyBuffer",
    "JunctionSuiteSummary",
    "JunctionTrialResult",
    "JunctionTrialSpec",
    "LatencyInjectedAgent",
    "StepTimingRecord",
    "aggregate_multi_seed_results",
    "build_capped_junction_suite",
    "compute_comfort_metrics",
    "compute_delay_ticks",
    "compute_stopping_distance",
    "create_dev10_split",
    "create_stratified44_split",
    "estimate_d50_distance",
    "evaluate_junction_suite",
    "parse_bench2drive_results",
    "save_junction_suite_manifest",
]
