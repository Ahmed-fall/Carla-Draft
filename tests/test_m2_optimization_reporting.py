from __future__ import annotations

import json

from scripts.analyze_m2_optimization_results import analyze
from scripts.export_m2_selection_overlays import export


def _record(sample_id: str, total: float, route_offset: float = 0.0) -> dict:
    return {
        "sample_id": sample_id,
        "metrics": {"total_ms": total, "wall_ms": total + 1.0, "output_tokens": 4},
        "prediction": {
            "route": [[[0.0 + route_offset, 0.0], [1.0 + route_offset, 0.0]]],
            "speed_waypoints": [[[0.0 + route_offset, 0.0], [2.0 + route_offset, 0.0]]],
        },
        "vision_stats": {
            "selection_records": [{
                "patch_size": [14, 28],
                "row": [0, 2],
                "col": [0, 2],
                "height": [1, 2],
                "width": [1, 2],
            }],
        },
    }


def test_statistics_include_percentiles_bootstrap_and_paired_delta() -> None:
    vanilla = [_record("a", 10.0), _record("b", 20.0)]
    adaptive = [_record("a", 12.0, 0.1), _record("b", 22.0, 0.2)]
    result = analyze(
        {"records": {"vanilla:1.0": vanilla, "adaptive:0.5": adaptive}},
        {"a": [[0.0, 0.0], [2.0, 0.0]], "b": [[0.0, 0.0], [2.0, 0.0]]},
    )
    summary = result["summaries"]["adaptive:0.5"]
    assert summary["total_ms"]["p50"] == 17.0
    assert summary["total_ms"]["p95"] == 21.5
    assert summary["paired_delta_vs_vanilla"]["total_ms"]["mean"] == 2.0
    assert summary["ground_truth_speed_ADE"]["n"] == 2


def test_selection_overlay_uses_recorded_coordinates(tmp_path) -> None:
    comparison = {"records": {"adaptive:0.5": [_record("a", 10.0)]}}
    count = export(comparison, tmp_path)
    assert count == 1
    output = next(tmp_path.glob("*.svg"))
    text = output.read_text(encoding="utf-8")
    assert "patch14" in text
    assert "patch28" in text
